"""Variants: your own version of a model, made from a model file on your disk plus your knowledge packs, and kept as
a recipe you can rebuild when a newer base model comes out.

    from periscope.packs import variant
    info = variant.inspect_model("~/models/qwen3.5-4b-q8_0.gguf")    # what it is, and can Periscope train it?
    p = variant.plan("~/models/qwen3.5-4b-q8_0.gguf", ["godot-4", "godot-camera"], name="qwen3.5-godot")
    print(p["summary"])                                             # what will happen, and what is missing
    for s in p["steps"]:
        print(s["id"], s["can_run_now"], s["command"])
    res = variant.build(None, p, "qwen3.5-godot")                   # loads the file, compiles, scores, promotes
    # ...months later, a newer base model:
    variant.rebuild(None, "qwen3.5-godot", "~/models/qwen3.6-4b-q8_0.gguf")

From a terminal, the same thing: `python -m periscope.packs.variant plan MODEL.gguf PACK...` (then `build`,
`rebuild`, `list`, `show`, `explain`, `inspect`, `record-eval`; `--help` on each). Every command a plan prints runs
as printed: it names the pack folder (--packs) and data folder (--data) when they aren't the defaults, and the
teacher (--teacher-url) when the plan was checked against one you chose. The exception is a step that needs
something only you know (your Spark's address, the job id a cloud provider gives you, the report a `lora eval`
saved): its command holds a CAPITALISED placeholder, and the step says so ("template": true, "fill_in": what each
placeholder is).

How a variant is made depends on the model file, and `inspect_model` says which, with the reason (its "methods"
lists every one that applies; a plan picks the first, or the one you name with `method`):

- **compile**, for a model Periscope holds in memory whole (Qwen 3.5, Gemma 3 and Granite MoE, when they fit). Every pack is trained in
  TOGETHER, as one strand fitted from the untouched base: packs compiled one after another would stack deltas that were
  each fitted without the others, and nothing would ever have tested the stack.
  Then the base and the compiled model are scored on the packs' tests (closed-book and with the facts in front of
  them), and the result is merged into the weights and exported as a new GGUF only if the scorecard's verdict says it
  helped (or you force it). A Modelfile and a llama-server command are written next to the recipe.
- **local-lora**, for every other model that Periscope opens. It runs piece by piece from the file (periscope/big,
  periscope/graph): any architecture llama.cpp knows that writes text, one file or split, larger than this computer's
  memory or not. The packs
  are trained in together here, as for compile, but the result is an adapter: a small LoRA file that llama-server loads
  next to the model file you already have, so no second copy of a model of up to 180 GB is written, unless you ask for
  one with the adapter built in (`full_copy`, --full-copy). Base and trained
  are scored on the packs' held-out questions, and on a few Godot tasks when a pack is about Godot and Godot 4 is
  installed: KEEP or DON'T KEEP. Every step goes through all of the model's weights, which takes from seconds to
  minutes, so the plan says how long and how much disk before anything starts ("local": `local_estimate`), and which
  way is recommended on this computer, with the numbers ("recommended").
- **retrieval**, for any model (all there is for safetensors-only downloads and the few models Periscope can't open). Vision puts the packs' confirmed facts in front of the model in every chat; Periscope scores
  closed-book against retrieval so you can see what that buys. The build records the recipe and writes a short
  how-to-use note; nothing is trained.
- **external-lora**, for Qwen4 35B-A3B ('qwen4exp') and GLM-5.3-Flash ('glm5-next'), the two models there are recipes
  for, when you'd rather train on another machine (pass
  method="external-lora", or --method external-lora; retrieval stays on as it is): faster than a laptop, and a 16-bit
  LoRA instead of one on the quantized file. The build writes a LoRA recipe folder (packs/lora_recipe.make_recipe: the
  packs' training data, train_lora.py, convert_and_serve.sh, a README) and records it in the variant; the training
  happens on that machine, with outside trainers, and the
  plan's steps (and the build's "next_steps") say where, with the commands:
  - Qwen4 ('qwen4exp'): train on your Spark with Unsloth on the GGUF you serve (the route a variant asks
    lora_recipe for by default), or rent GPUs for a 16-bit LoRA (`lora cloud plan/submit`; the recipe's fallback):
    Qwen4 35B-A3B is ~56B parameters counting its per-layer n-gram embedding table, ~112 GB in bf16, so a 16-bit
    LoRA needs ~130 GB, more than one Spark. convert_and_serve.sh converts the adapter, fuses it into the GGUF's
    fused attention tensors (`lora fuse`) and starts llama-server with --lora; `lora eval --toggle-lora` switches the
    adapter off and on in that one server and says whether to keep it.
  - GLM-5.3-Flash ('glm5-next'): train on rented GPUs (`lora cloud` with an 8x H200/B200-class box over ssh, or
    Hugging Face Jobs when one of its flavors is big enough); `lora merge` puts the adapter into the weights on your
    Spark, shard by shard; `lora exl3-command` (or scripts/variant.sh convert in gnubyte/glm-5.3-flash-1210-dgx-spark)
    requantizes it to EXL3; `variant.sh use` serves it. One Spark serves one checkpoint, so `lora eval
    --save-base-report` scores the stock model first and `--against-report` scores the variant against that report.
  Then `record_eval(slug, report)` (`record-eval SLUG latest|REPORT.json`) records the eval's verdict in the variant's
  outputs (a report made for another LoRA recipe is refused): keep it only if the verdict says so. Nothing of this
  has run on Qwen4, GLM-5.3-Flash, a Spark or a real cloud service: the commands follow the modules they name, which
  were tested on tiny models and stand-in servers.

The recipe, format `model-variant/1`, lives in `<first pack root>/variants/<slug>/variant.json` (PackStore.list
ignores that folder: it has no pack.json; in the odd case that a pack is itself called "variants", recipes go to
`_variants/` instead). The slug is the name made filename-safe ("Qwen 3.5 Godot" -> qwen-3-5-godot); a name that
would lose letters that way ("Годот", "ゴドー変種") or be cut at 60 characters gets a short hash of the full name
added, so two names never share a folder, and a build refuses a folder that holds a variant of another name unless
you say `replace`:

    {"format": "model-variant/1", "name": "qwen3.5-godot", "slug": "qwen3-5-godot", "created", "updated",
     "base": {"path", "fingerprint": "qwen35:3f9c0a1b2d4e", "arch", "name", "title", "quant", "size_label",
              "signature": {the fingerprint fields lineage() compares}},
     "packs": [{"key": "godot-4", "id": "a1b2c3d4e5", "version": 12, "name", "license"}],
     "method": "compile" | "local-lora" | "retrieval" | "external-lora", "cfg": {training settings, e.g. "steps", "lr"},
     "judge": {"questions", "godot_tasks"} (local-lora: how much is asked to decide KEEP),
     "full_copy": whether a local-lora build also writes the whole model with the adapter built in,
     "register": whether builds go into Ollama, "target": {"url", "model"} where a retrieval model is served,
     "private": true when a pack was built from personal copies of books,
     "lora": {"slug", "path", "model": "qwen4" | "glm", "route", "fallback_route", "train_where", "serve_where",
              "base_gguf", "base_gguf_shown" ("~/..." when you gave it so: the Spark's commands keep that form),
              "base_hf" (as you gave it, or None), "base_hf_used", "made"}   (external-lora builds only),
     "history": [{"at", "what", ...}],
     "outputs": [{"at", "method", "gguf" (compile, or a full copy), "adapter" (local-lora: the LoRA file), "ollama", "modelfile", "llama_server",
                  "note", "scorecard_id", "verdict", "promoted", "reused", "trained", "base_fingerprint",
                  "base_path", "pack_versions", "error"?, "godot"? (local-lora: tasks passed before and after),
                  "lora"? (the recipe folder an external-lora build wrote), "next_steps"?,
                  "kept"?, "verified"? and "eval"? (a `lora eval` verdict recorded by record_eval), ...}]}

Builds of the same variant may overlap (two jobs, the app and the command line): each one merges what it adds into
the recipe as it is on disk at the end, under a lock (per folder in this process, plus an advisory file lock across
processes where the OS has one), so no build's output or history is lost.

Next to it: `combined/` (the packs merged into one pack folder, which is what gets compiled and scored: its facts,
behaviours, training text, tests and held-out controls are the union of the packs'; ids that clash are renamed and
recorded), the `Modelfile`, `llama-server.sh` and, for retrieval variants, `HOW-TO-USE.md`.

What a compile or local-lora build does to the engine. It loads the base file if another model is loaded. Weight edits active on
it (Weights-screen edits, strands merged earlier) are set aside first, so the variant is fitted on the pristine base,
and put back afterwards (a copy is kept in the variant folder until then); the merge that produced a compiled variant's
GGUF is taken out again, so the loaded model is the base it was before. The original model file is never changed.

Privacy. A pack built from personal copies of books (pack.json "license": "personal-copy") makes the variant
private: the recipe, the Modelfile and the note say so. The plan warns, on the plan and on the step itself, when a
step would send such a pack's facts off your machines: build-tests to a hosted teacher (the teacher its printed
command really uses), or scoring to a hosted model server (the retrieval condition puts the facts in the prompt).
`explain(plan, teacher)` sends the plan (file paths, pack names, book titles) to the teacher, so for a private plan it
refuses a teacher outside your machines unless `allow_hosted`: judged as books judges a reader of book pages
(books._privacy), so a route of Vision's local API server counts as yours only when Vision says it is private. Book
titles and names never reach llama-server.sh (it points at variant.json), and the Modelfile's comment lines are made
single-line first. An external-lora variant's training data stays in its recipe folder on your machine: training on
your Spark is your own machine to your own machine, and a cloud step's `lora cloud submit` asks for consent that
names the provider, plus a second opt-in (--allow-private-data, never printed for you) when the data holds text
from your books.

Over HTTP (for server.py to mount): `http_plan(body)`, `start_build(E, body)`, `start_rebuild(E, slug, body)` and
`http_record_eval(slug, body)` run the same functions, the build and rebuild as jobs (packs/jobs.py) the app polls
at GET /jobs/{id}. The plan's steps name those routes as POST /variants/plan, POST /variants/build, POST
/variants/{slug}/rebuild and POST /variants/{slug}/eval (record_eval).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import ipaddress
import json
import math
import os
import re
import shlex
import shutil
import sys
import threading
import time
import urllib.parse
from pathlib import Path

from ..gguf_io import ollama_program
from ..projects import folder as project_folder
from ..projects import slug as engine_slug
from .pack import FORMAT as PACK_FORMAT
from .pack import Pack, PackStore, _atomic_write, now_iso, slugify

FORMAT = "model-variant/1"
PLAN_FORMAT = "model-variant-plan/1"
VARIANTS_DIR = "variants"          # <first pack root>/variants/<slug>/variant.json
FALLBACK_DIR = "_variants"         # used only if a pack folder is itself called "variants"
RECIPE_FILE = "variant.json"
COMBINED_DIR = "combined"
NOTE_FILE = "HOW-TO-USE.md"
MODELFILE = "Modelfile"
SERVE_FILE = "llama-server.sh"
BACKUP_FILE = "edits-set-aside.json"
LOCK_FILE = ".variant.lock"       # the advisory lock builds of one variant take while they merge into the recipe
SLUG_MAX = 60                     # pack.slugify's limit; longer names get a hash of the full name instead of a cut
NAME_MAX = 200
OLLAMA_PART_MAX = 80              # Ollama's limit on a model name's model, namespace and tag parts
PERSONAL_COPY = "personal-copy"
PROG = "python -m periscope.packs"
VARIANT_PROG = "python -m periscope.packs.variant"
DEFAULT_TARGET_URL = "http://127.0.0.1:8080/v1"     # llama-server's default port
SERVE_PORT = 8080
SERVE_CONTEXT = 8192             # llama-server -c when the model's own context length is longer or unknown
CHECK_TIMEOUT = 3.0              # seconds to wait for a teacher or model server to answer the "are you there?" check
LOAD_TIMEOUT = 3600.0            # seconds a model may take to load
CFG_FLAGS = {"steps": "--steps", "rank": "--rank", "alpha": "--alpha", "lr": "--lr", "beta": "--beta",
             "max_len": "--max-len", "layers": "--layers", "probe": "--probe"}
METHODS = ("compile", "local-lora", "retrieval", "external-lora")
LOCAL = "local-lora"              # an adapter trained here on a model that runs piece by piece from its file
EXTERNAL = "external-lora"        # a LoRA trained outside Periscope (packs/lora_recipe.py), next to retrieval
TRAINED_HERE = ("compile", LOCAL)
LORA_SLUG_PREFIX = "variant-"     # an external-lora variant's LoRA recipe is called variant-<variant slug>
SPARK_HOST = "spark"              # the ssh name the LoRA recipe's README copies to (lora_recipe's target_host default)
REMOTE_LORA = "~/_lora"           # ... and where it puts the recipe folder there (the README's ~/_lora/<slug>)
GLM_REPO_DIR = "~/glm-5.3-flash-1210-dgx-spark"     # gnubyte/glm-5.3-flash-1210-dgx-spark, as lora_recipe defaults it
# `lora eval` flags (adapter_eval.from_request's fields save_base_report, against_report and recipe_dir): with the
# recipe folder the report is saved beside recipe.json (eval-<time>.json; a base report base-<time>.json) and the
# recipe's data/heldout.json decides which probes are held out.
EVAL_RECIPE_DIR = "--recipe-dir"
EVAL_SAVE_BASE = "--save-base-report"   # GLM: score the stock model alone and save it, before the Spark switches
EVAL_AGAINST = "--against-report"       # ... then the variant against that saved report ("latest" in the recipe folder)

# The families with a name and a server of their own here, by llama.cpp architecture: what they are
# called, and how the file is served. (Every other: its description by the engine, and `SERVED`.) `flagship`: from this many parameters it is the model the name is about; a smaller
# one of the same architecture gets the general name.
BIG = {
    "qwen4exp": {
        "family": "Qwen4",
        "serve": ("llama.cpp's llama-server (a build with qwen4exp support) or Spark Swapper; a LoRA adapter loads "
                  "with llama-server --lora"),
    },
    "glm5-next": {
        "family": "GLM-5.3-Flash", "family_other": "GLM (glm5-next architecture)", "flagship": 200e9,
        "serve": ("llama.cpp's llama-server (a build with glm5-next support); a LoRA adapter loads with llama-server "
                  "--lora. An EXL3 copy on a Spark (gnubyte/glm-5.3-flash-1210-dgx-spark) takes no adapter file"),
    },
}
SERVED = "llama.cpp's llama-server (a LoRA adapter loads with --lora) or another program built on llama.cpp, such as Ollama"
SERVE = "llama-server -m {path} --jinja --host 127.0.0.1 --port {port}"

# The families a LoRA can be trained for on another machine (packs/lora_recipe.py's two models), by its name for
# them, with where that happens. {memory} is filled in from the model's own parameter count.
EXTERNAL_LORA = {
    "qwen4": {
        "train_where": ("on your DGX Spark with Unsloth on the GGUF you serve (about 8 GB by Unsloth's Qwen4 guide; "
                        "never run yet), or a 16-bit LoRA on rented GPUs (lora cloud): it needs ~130 GB, since "
                        "Qwen4 35B-A3B is ~56B parameters counting its per-layer n-gram embedding table, more than "
                        "a Spark's 128 GB"),
        "serve_where": ("llama-server loads it with --lora on your Spark, after `lora fuse` (convert_and_serve.sh "
                        "qwen4)"),
        "eval": "`lora eval --toggle-lora` switches the adapter off and on in that one server and scores both",
    },
    "glm": {
        "train_where": ("on rented GPUs: a 16-bit LoRA needs the bf16 weights (~640 GB), so an 8x H200/B200-class box "
                        "over ssh, or Hugging Face Jobs when one of its flavors is big enough (lora cloud)"),
        "train_where_other": ("on rented GPUs with room for a 16-bit LoRA of it (about {memory} of bf16 weights, plus "
                              "working room): `lora cloud plan` sizes the box"),
        "serve_where": ("`lora merge` puts it into the weights on your Spark (shard by shard), it is requantized to "
                        "EXL3, and gnubyte/glm-5.3-flash-1210-dgx-spark serves it (scripts/variant.sh use)"),
        "eval": ("one Spark serves one checkpoint, so `lora eval --save-base-report` scores the stock model first and "
                 "`--against-report` scores the variant against that report"),
    },
}


# What training Qwen4 takes, with where each figure comes from (the README of the recipe labels them the same way).
QWEN4_GGUF_MEMORY = ("about 8 GB of GPU memory by Unsloth's Qwen4 guide (a quantized base, the per-layer n-gram "
                     "embedding table read from disk; per search results), and never run yet: to check on the Spark")
QWEN4_16BIT_MEMORY = ("a 16-bit LoRA needs ~130 GB with everything on the GPU: Qwen4 35B-A3B is ~56B parameters "
                      "counting its per-layer n-gram embedding table (Hugging Face's Qwen4 post: ~35B main and "
                      "~20.5B in that table), ~112 GB in bf16, more than a Spark's 128 GB shared with the system "
                      "[estimate]. That means a rented H200 (141 GB) or two H100s; about 84 GB only with the table "
                      "kept off the GPU, which train_lora.py doesn't do (on one GPU it loads the whole model there)")


def lora_model(info: dict) -> str | None:
    """Which of packs/lora_recipe.py's models an inspected model is ('qwen4', 'glm' or None): llama.cpp's
    architecture for a GGUF (qwen4exp; glm5-next), config.json's model_type for a Hugging Face folder (qwen4...;
    glm5_next). The same rule as lora_recipe.model_for_arch and its config.json reading."""
    arch = str((info or {}).get("arch") or "").lower()
    if (info or {}).get("format") == "safetensors":
        return "qwen4" if arch.startswith("qwen4") else "glm" if arch == "glm5_next" else None
    return "qwen4" if arch.startswith("qwen4") else "glm" if arch == "glm5-next" else None


# Memory to hold a model the way Periscope does: a byte for each weight (8-bit numbers) plus a tenth for working room.
# The one formula behind every "about N GB" here, and the same as gguf_io.describe_file's mem_need (Engine.why_not).
MEM_PER_WEIGHT = 1.1
MEM_NOTE = "a byte for each weight, plus a tenth for working room"


def _memory_for(params) -> int | None:
    """Bytes of memory a model of `params` parameters needs held as 8-bit numbers (MEM_PER_WEIGHT), or None."""
    return int(float(params) * MEM_PER_WEIGHT) if params else None


def _family_name(arch, params) -> str | None:
    """What a model of a family in BIG is called: by the flagship's name only when it is that big."""
    known = BIG.get(arch)
    if known and params and params < known.get("flagship", 0):
        return known["family_other"]
    return known["family"] if known else None


class VariantError(RuntimeError):
    """A variant can't be planned or built as asked; the message says why and what to do."""


class ReportNotFound(VariantError, FileNotFoundError):
    """record_eval's "latest" found no `lora eval` report in the recipe folder: a VariantError that callers can also
    catch as not found (the CLI's exit 3, the route's 404)."""


# ====================================================================================================== small helpers


def _say(log, text: str):
    if log is not None:
        log(text)


def _sayer(log, job):
    """The progress function: `log`, else the job's `line` (a PackJob), else nothing."""
    if log is not None:
        return log
    line = getattr(job, "line", None)
    return line if callable(line) else (lambda s: None)


def _q(s) -> str:
    """A command-line argument, quoted only if it needs it."""
    return shlex.quote(str(s))


def _human(n) -> str:
    """1234567 -> '1.2M'; 35e9 -> '35B'."""
    if not n:
        return "?"
    n = float(n)
    for unit, size in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= size:
            v = n / size
            return f"{v:.0f}{unit}" if v >= 10 else f"{v:.1f}{unit}".replace(".0" + unit, unit)
    return str(int(n))


def _gb(n) -> str:
    return f"{(n or 0) / 1e9:.0f} GB" if (n or 0) >= 1e9 else f"{(n or 0) / 1e6:.1f} MB"


def license_of(pack: Pack) -> str:
    """The pack's licence (pack.json "license", or "licence"), e.g. "private" or "personal-copy"."""
    return str(pack.meta.get("license") or pack.meta.get("licence") or "private")


def holds_personal_copies(pack) -> bool:
    """Whether a pack (or its pack.json dict) holds material from personal copies of books: the rule of
    books.holds_personal_copies and PackStore.export (licence "personal-copy", or contains_personal_copies)."""
    try:
        from .books import holds_personal_copies as rule
    except Exception:  # noqa: BLE001 — books.py unavailable: the same rule, here
        rule = None
    if rule is not None:
        return bool(rule(pack))
    meta = pack.meta if isinstance(pack, Pack) else (pack or {})
    lic = str(meta.get("license") or meta.get("licence") or "").strip().lower()
    return lic == PERSONAL_COPY or bool(meta.get("contains_personal_copies"))


def _books(pack: Pack) -> list[str]:
    """The titles of the personal copies a pack was built from (pack.json "personal_copies"), in order."""
    out = []
    for c in pack.meta.get("personal_copies") or []:
        t = (c.get("title") or c.get("doc")) if isinstance(c, dict) else None
        if t and t not in out:
            out.append(str(t))
    return out


def is_local_url(url: str) -> bool:
    """Whether `url` points at this machine or the local network (books.is_local_url: loopback, private and
    link-local addresses, your tailnet, .local/.lan names, a bare machine name such as "spark"): somewhere a book's
    facts don't leave your quarters."""
    try:
        from .books import is_local_url as rule
    except Exception:  # noqa: BLE001 — books.py unavailable: a simpler version of the same rule
        rule = None
    if rule is not None:
        return bool(rule(url))
    try:
        host = (urllib.parse.urlsplit(str(url or "")).hostname or "").lower()
    except ValueError:
        return False
    if not host:
        return False
    if host == "localhost" or host.endswith((".local", ".lan", ".home.arpa", ".internal", ".localhost")):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return "." not in host
    return ip.is_loopback or ip.is_private or ip.is_link_local


_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")


def _one_line(text) -> str:
    """`text` as one line of plain text: line breaks and other control characters become spaces, runs of spaces one.
    Anything written into a comment of a Modelfile goes through this first: a book's title can hold a newline (a
    PDF's /Title often does), which would end the comment and make the rest of the title a directive."""
    return " ".join(_CONTROL.sub(" ", str(text)).split())


def _check_name(name) -> str:
    """A variant's name, stripped; VariantError if it isn't one line of text (it ends up as an Ollama name, a llama-
    server alias and a file name) or is longer than NAME_MAX characters."""
    if not isinstance(name, str):
        raise VariantError(f"A variant's name must be text (got {type(name).__name__}).")
    name = name.strip()
    if _CONTROL.search(name):
        raise VariantError("A variant's name must be one line of text: it holds a line break or another control "
                           "character.")
    if len(name) > NAME_MAX:
        raise VariantError(f"A variant's name may be at most {NAME_MAX} characters (this one has {len(name)}).")
    return name


def variant_slug(name: str) -> str:
    """The folder name for a variant called `name`: pack.slugify(name) ("Qwen 3.5 Godot" -> "qwen-3-5-godot") when
    that keeps all of it, else the part slugify keeps (at most 51 characters) plus "-" and 8 hex characters of the
    full name's SHA-1. slugify keeps only a-z and 0-9 and cuts at 60 characters, so without the hash every name in
    another script ("Годот", "ゴドー変種": slugify gives "pack") and names that differ only after 60 characters
    would share one folder and one recipe."""
    name = str(name).strip()
    base = slugify(name)
    full = re.sub(r"[^A-Za-z0-9]+", "-", name.lower()).strip("-")
    lossy = full != base or any(ch.isalnum() and not ch.isascii() for ch in name)
    if not lossy:
        return base
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
    stem = full[:SLUG_MAX - 9].strip("-")
    return f"{stem}-{digest}" if stem else f"variant-{digest}"


_OLLAMA_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


def ollama_name_problem(name: str) -> str | None:
    """Why Ollama would refuse `name` as a model name, or None if it accepts it. Ollama's rule (types/model/name.go):
    [host/][namespace/]model[:tag]; each part starts with a letter, digit or "_" and holds only letters, digits, "_",
    "-" and "." (no "." in the namespace; the host may also hold ":"), at most 80 characters (host 350). Checked
    before a build trains anything, so a name like "Tiny Godot (my books)" fails in a second, not after the export."""
    n = str(name or "").strip()
    if n.startswith("ollama:"):
        n = n[len("ollama:"):]
    hint = re.sub(r"[^A-Za-z0-9_.-]+", "-", n).strip("-.")[:OLLAMA_PART_MAX] or "my-variant"
    bad = (f"{name!r} isn't a name Ollama accepts: use letters, digits, '_', '-' and '.', starting with a letter, "
           f"digit or '_', at most {OLLAMA_PART_MAX} characters (e.g. {hint!r}); or build with --no-register "
           f"(register=False) to write just the GGUF.")
    if not n:
        return bad
    slash, colon = n.rfind("/"), n.rfind(":")
    tag = None
    if colon > slash:
        n, tag = n[:colon], n[colon + 1:]
    parts = n.split("/")
    if len(parts) > 3:
        return bad
    checks = [(parts[-1], OLLAMA_PART_MAX, "")]
    if len(parts) >= 2:
        checks.append((parts[-2], OLLAMA_PART_MAX, "."))          # namespace: no dots
    if len(parts) == 3:
        checks.append((parts[0], 350, ":"))                      # host: may hold a port
    if tag is not None:
        checks.append((tag, OLLAMA_PART_MAX, ""))
    for part, most, extra in checks:
        if not 1 <= len(part) <= most:
            return bad
        if extra == ":":
            if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.:-]*", part):
                return bad
        elif not _OLLAMA_PART.fullmatch(part) or (extra == "." and "." in part):
            return bad
    return None


def _privacy(url, model: str = "") -> dict:
    """Whether what is sent to the endpoint `url` serving `model` stays on your machines: books.reader_privacy
    ({"local", "warning", "host", "url", "model"}): a non-local URL is not local; a local gateway (e.g. Vision's
    server) serving a hosted model name (claude…, gpt-5…) is not local either; Vision's server with another route is
    local, with a warning to check where that route goes."""
    try:
        from .books import reader_privacy
    except Exception:  # noqa: BLE001 — books.py unavailable: judge by the URL alone
        reader_privacy = None
    if reader_privacy is not None:
        return reader_privacy({"base_url": str(url or ""), "model": str(model or "")})
    local = is_local_url(url)
    host = urllib.parse.urlsplit(str(url or "")).hostname or str(url or "")
    return {"local": local, "host": host, "url": url, "model": model,
            "warning": None if local else f"{url} is not on this computer or your local network."}


def _teacher_privacy(teacher) -> dict:
    """Whether what is sent to `teacher` (a Teacher, or a {"base_url", "model"} dict) stays on your machines, judged
    as books judges a reader of book pages (books._privacy): `_privacy`'s URL and model-name rule, then for a route
    of Vision's local API server Vision's own verdict (GET /v1/models): private is local with no warning; hosted, or
    a route Vision can't vouch for, is not local ("vision_route" holds Vision's answer)."""
    try:
        from .books import _privacy as judged
    except Exception:  # noqa: BLE001 — books.py unavailable: the URL and model name alone
        judged = None
    if judged is not None:
        return judged(teacher)
    if isinstance(teacher, dict):
        return _privacy(teacher.get("base_url"), teacher.get("model") or "")
    return _privacy(getattr(teacher, "base_url", ""), getattr(teacher, "model", ""))


def _off_machine(pv: dict) -> str:
    """Why an endpoint judged not local (`_privacy`) is outside your machines, in a few words."""
    url = pv.get("url") or ""
    if is_local_url(url):
        try:
            from .books import url_location
            where = url_location(url) or "on your own machines"
        except Exception:  # noqa: BLE001 — books.py unavailable
            where = "on your own machines"
        return (f"{url} is {where}, but {pv.get('model')!r} looks like a hosted model, which that server forwards "
                f"to its provider")
    return f"{pv.get('host') or url} is not on this computer or your local network"


_CFG_INT = ("steps", "rank", "max_len", "probe")
_CFG_POSITIVE = ("alpha", "lr")


def _check_cfg(cfg) -> dict:
    """Training settings checked and tidied: None values dropped; steps, rank, max_len and probe whole numbers of at
    least 1 (150.0 becomes 150); alpha and lr numbers above 0; beta a number of at least 0; layers text ("auto") or a
    whole number. Other keys pass through (they reach compile_lora via --cfg). ValueError, saying which setting is
    wrong and why, for anything else."""
    if cfg is None:
        return {}
    if not isinstance(cfg, dict):
        raise ValueError(f'Training settings ("cfg") must be an object such as {{"steps": 150, "lr": 0.0003}} '
                         f'(got {type(cfg).__name__}: {cfg!r}).')
    out = {}
    for k, v in cfg.items():
        if not isinstance(k, str):
            raise ValueError(f"Training setting names must be text (got {k!r}).")
        if v is None:
            continue
        number = isinstance(v, (int, float)) and not isinstance(v, bool)
        if k in _CFG_INT:
            if number and isinstance(v, float) and math.isfinite(v) and v.is_integer():
                v = int(v)
            if not (number and isinstance(v, int) and v >= 1):
                raise ValueError(f'Training setting "{k}" must be a whole number of at least 1 (got {v!r}).')
        elif k in _CFG_POSITIVE or k == "beta":
            if not (number and math.isfinite(v) and (v > 0 if k != "beta" else v >= 0)):
                raise ValueError(f'Training setting "{k}" must be a number {"above" if k != "beta" else "of at least"}'
                                 f' 0 (got {v!r}).')
        elif k == "layers":
            if not ((isinstance(v, str) and v.strip()) or (number and isinstance(v, int) and v >= 1)):
                raise ValueError(f'Training setting "layers" must be "auto", a layer list as text, or a whole number '
                                 f'(got {v!r}).')
        else:
            try:
                json.dumps(v)
            except (TypeError, ValueError):
                raise ValueError(f'Training setting "{k}" must be plain JSON data (got {type(v).__name__}).') from None
        out[k] = v
    return out


def _cfg_flags(cfg: dict) -> str:
    """Training settings as command-line flags ("--steps 150 --lr 0.005"); unknown keys go in --cfg JSON."""
    parts, extra = [], {}
    for k, v in (cfg or {}).items():
        if k in CFG_FLAGS and v is not None:
            parts.append(f"{CFG_FLAGS[k]} {format(v, 'g') if isinstance(v, float) else _q(v)}")
        elif v is not None:
            extra[k] = v
    if extra:
        parts.append(f"--cfg {_q(json.dumps(extra, sort_keys=True))}")
    return " ".join(parts)


def _exports(data_dir, info: dict) -> Path:
    """Where Periscope's engine puts what it makes of the model of `info` (inspect_model), as Engine.proj_dir does."""
    return project_folder(data_dir, info["name"], info["path"]) / "exports"


def _where(store: PackStore, data_dir) -> dict:
    """What a printed command needs to find this plan's packs and data folder when they aren't the ones the command
    line uses by default ($KNOWLEDGE_PACKS or ~/KnowledgePacks; $PERISCOPE_DATA or ~/.periscope):
    {"packs": "--packs DIR[:DIR...]" or "", "data": "--data DIR" or "", "data_differs": bool}, quoted."""
    from . import jobs
    from .pack import default_roots

    def real(paths):
        return [os.path.realpath(os.path.expanduser(str(x))) for x in paths]
    packs = "" if real(store.roots) == real(default_roots()) else \
        f"--packs {_q(os.pathsep.join(str(r) for r in store.roots))}"
    differs = real([data_dir]) != real([jobs.data_dir()])
    return {"packs": packs, "data": f"--data {_q(data_dir)}" if differs else "", "data_differs": differs}


def _cmd(prog: str, where: dict, *parts) -> str:
    """A command line: `prog [--packs DIR] part part ...` (empty parts skipped). Both command lines take --packs
    before the command name."""
    return " ".join(str(x) for x in (prog, where.get("packs") or "", *parts) if x)


# ====================================================================================================== inspect


def _device() -> str:
    """The kind of processor Periscope runs a model on here."""
    from ..qwen35 import pick_device
    return str(pick_device()).split(":")[0]


# What a pass through a big model takes besides memory.plan()'s figures: multiplying the tokens, in floating-point
# operations a second, attention and everything else a token needs included. An M1's GPU (GitHub's, shared) took 0.4 to
# 1.1 trillion a second in such passes (tests/big_speed.py); the chips of a MacBook Pro are sold as 1 to 7 times that one.
# Nobody has measured "cuda" and "cpu".
OPS = {"mps": (0.4e12, 6e12), "cuda": (10e12, 60e12), "cpu": (0.03e12, 0.3e12)}


def _memory_plan(path, memory: int | None) -> dict | None:
    """memory.plan() for the model at `path` (any part) on this computer, or one with `memory` bytes, plus what a
    training needs to know: "pass_seconds" (low, high: going once through all of its weights, as every training step
    and every batch of questions does, reading what doesn't fit in memory from the drive), "ops" (low, high: seconds
    for each token in it), "width" and "layers". All estimates. None for a file that holds no layers to run."""
    from ..big import memory as bm
    from ..gguf_io import GGUFSet, HeaderOnly
    kind = _device()

    def planned(gf):
        if not any(n.startswith("blk.") and len(t.shape) > 1 for n, t in gf.tensors.items()):
            return None
        mp, arch = bm.plan(gf, memory, kind), gf.meta.get("general.architecture")
        mp["width"] = int(gf.meta.get(f"{arch}.embedding_length") or 0)
        mp["layers"] = int(gf.meta.get(f"{arch}.block_count") or 0) - int(gf.meta.get(f"{arch}.nextn_predict_layers") or 0)
        table = gf.tensors.get("per_layer_token_embd.weight")
        mp["table"] = int(table.n) if table else 0          # weights read by the row: Qwen4's n-gram table, Gemma 4's
        return mp
    try:
        mp = planned(HeaderOnly(GGUFSet.shard_paths(Path(path))))
    except (OSError, ValueError):                           # opening it takes longer, and says what is wrong with the file
        with GGUFSet.open(path) as gf:
            mp = planned(gf)
    if mp is None:
        return None
    mp["needed"] = mp["sizes"]["resident"] + bm.WORKING + bm.FLOOR
    mp["kept"] = min(mp["sizes"]["streamed"], mp["budget"] - bm.ahead(mp["budget"]))      # weights that stay in memory
    if mp["refused"]:
        return mp
    z = mp["sizes"]
    weights = z["weights_always"] + (z["weights_active"] * z["experts"] / z["active"] if z["active"] else 0)
    work = [weights / w for w in (bm.CPU_WEIGHTS if kind == "cpu" else bm.gpu(mp["total_memory"], kind)["expanded"])]
    fast, slow = (0, 0) if mp["fits"] else mp["prompt_seconds"]        # what a pass reads: the weights that don't stay
    mp["pass_seconds"] = (max(work[1], fast), work[0] + slow)
    active = 2 * (z["weights_always"] + z["weights_active"])
    mp["ops"] = (active / OPS[kind][1], active / OPS[kind][0])
    mp["weights"] = int(weights)
    return mp


# quantization_config.quant_method values of a checkpoint a LoRA can be trained on and merged into: none (16-bit
# weights) or "fp8" (block FP8, how the official GLM-5.3-Flash release ships; train_lora.py --dequantize-fp8 and
# lora merge read it). A requantized copy (exl3, gptq, awq, bitsandbytes...) is for serving, not for training on.
TRAINABLE_QUANTS = (None, "fp8")


def _hf_quant(folder: Path) -> tuple[str | None, float | None]:
    """(quant_method, bits) from a Hugging Face folder's config.json quantization_config (or text_config's), else
    (None, None)."""
    try:
        c = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    if not isinstance(c, dict):
        return None, None
    text_config = c.get("text_config") if isinstance(c.get("text_config"), dict) else {}
    q = c.get("quantization_config") or text_config.get("quantization_config")
    if not isinstance(q, dict):
        return None, None
    method = str(q.get("quant_method") or "").strip().lower() or None
    bits = q.get("bits") if isinstance(q.get("bits"), (int, float)) and not isinstance(q.get("bits"), bool) else None
    return method, bits


def _safetensors_params(path: Path) -> int | None:
    """Parameters in one .safetensors file, from its header (None if it can't be read)."""
    try:
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if not 0 < n < 200_000_000:
                return None
            header = json.loads(f.read(n))
        total = 0
        for k, v in header.items():
            if k != "__metadata__" and isinstance(v, dict):
                c = 1
                for d in v.get("shape") or []:
                    c *= int(d)
                total += c
        return total
    except (OSError, ValueError, TypeError):
        return None


def _inspect_safetensors(p: Path, mem: int) -> dict:
    from ..engine import Engine
    folder = p if p.is_dir() else p.parent
    files = sorted(folder.glob("*.safetensors")) if p.is_dir() else [p]
    if p.is_dir() and not files:
        ggufs = sorted(folder.glob("*.gguf"))
        if ggufs:
            names = ", ".join(g.name for g in ggufs)
            raise VariantError(f"{p} is a folder of {len(ggufs)} GGUF file(s): pick one of them ({names}).")
        raise VariantError(f"No model files in {p} (.gguf, or .safetensors with a config.json).")
    counts = [_safetensors_params(f) for f in files]
    params = sum(c for c in counts if c) or None
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        config = {}
    arch = config.get("model_type") if isinstance(config, dict) else None
    reason = Engine.why_not({"format": "safetensors", "path": str(folder)}, mem)
    qmethod, qbits = _hf_quant(folder)
    quant = (f"{qmethod} {qbits:g} bpw" if qmethod and qbits else qmethod)
    params_note = None
    if qmethod not in TRAINABLE_QUANTS:
        # A packed format (EXL3, GPTQ, AWQ...): the tensors' element count isn't the parameter count.
        size = sum(f.stat().st_size for f in files)
        params = int(size * 8 / qbits) if qbits else None
        params_note = (f"estimated from the files' size at {qbits:g} bits a weight" if qbits else "unknown") + \
            f": {qmethod} packs its tensors, so their element count isn't the parameter count"
    return _with_methods({
            "path": str(p), "name": folder.name, "title": None, "arch": arch, "family": None, "format": "safetensors",
            "size_label": None, "quant": quant, "quant_method": qmethod, "file_type": None, "params": params,
            "active_params": None, "params_note": params_note,
            "layers": None, "context_length": None, "chat_template": None,
            "files": [{"path": str(f), "size": f.stat().st_size} for f in files], "missing_parts": None,
            "size": sum(f.stat().st_size for f in files), "fingerprint": None, "signature": None,
            "fingerprint_notes": [], "fingerprint_error": "Periscope fingerprints GGUF files only",
            "big": False, "memory_plan": None, "plan_text": None,
            "memory_needed": _memory_for(params), "memory": mem,
            "supported": {"compile": False, "how": None, "reason": reason, "reasons": [reason]}, "retrieval": True,
            "serve": "the server you run it with now (vLLM, transformers, a GGUF conversion in llama.cpp)",
            "serve_command": None})


def inspect_model(path, memory: int | None = None, cache_dir=None) -> dict:
    """What the model at `path` is and how Periscope can train packs into it, without loading it.

    `path`: a .gguf file (any part of a split model), a .safetensors file or a Hugging Face folder of them.
    `memory`: the memory to judge by (default: this machine's). `cache_dir`: keep the fingerprint in Periscope's
    on-disk cache there (default: memory only).

    Returns {path (for a split model whose parts are all here: its FIRST part, the one llama.cpp must be given),
    name (what Periscope calls it), title (general.name), arch, family, format, size_label, quant
    and file_type (the quantization; for a Hugging Face folder, config.json's quantization_config, with
    quant_method on its own: "exl3" for the EXL3 checkpoint a Spark serves), params (counted from the shapes of the
    file's own tensors, all parts; params_note says when they aren't), active_params (mixture of experts: the weights
    one token uses, also from the shapes), params_note, layers, context_length,
    chat_template (whether the GGUF carries one), files ([{path, size}], every part), missing_parts, size,
    fingerprint (its id), signature (the fields lineage() compares), fingerprint_notes, fingerprint_error,
    big (whether it runs piece by piece from the file: all but the families held in memory whole), memory_plan (then: memory.plan()'s
    figures for this computer with "pass_seconds"; else None), plan_text (its sentence for people),
    memory_needed (what must be in memory: for a model held whole MEM_PER_WEIGHT, 1.1 bytes per weight; for a big one
    the least it runs in), memory,
    supported: {compile: whether Periscope can train packs into it here, how: "compile" | "local-lora" | None,
    reason: the main reason it can't (None if it can), reasons: all of them},
    retrieval: True (any model that writes text can be given a pack's facts in its prompt; False for the others, such as
    speech and embedding models), serve, serve_command,
    methods (["compile"] or ["local-lora"] when it can be trained here, "retrieval", and "external-lora" for the two
    families LoRA recipes are written for; [] for a model that doesn't write text: no variant can be made of it),
    external_lora ({model: "qwen4" | "glm", train_where, serve_where, eval}, else None)}.

    What can be trained here is what Engine.load would open (Engine.why_not). A model is never refused for its size
    when it runs piece by piece: only when even the least it needs in memory isn't there."""
    from ..engine import FAMILY, Engine, runs_on
    from ..gguf_io import GGUFSet, describe_file, quick_meta, total_memory
    from .fingerprint import fingerprint, signature_fields
    p = Path(os.path.abspath(os.path.expanduser(str(path))))   # no resolve(): a Hugging Face file is a symlink to a blob
    if not p.exists():
        raise FileNotFoundError(f"No such model file: {p}")
    mem = total_memory() if memory is None else int(memory)
    if p.is_dir() or p.suffix.lower() == ".safetensors":
        return _inspect_safetensors(p, mem)
    with open(p, "rb") as f:
        if f.read(4) != b"GGUF":
            raise VariantError(f"{p.name} isn't a GGUF file (nor .safetensors): Periscope can't read it.")
    missing = None
    try:
        paths = GGUFSet.shard_paths(p)
    except FileNotFoundError as e:
        paths, missing = [p], str(e)
    if missing is None and paths:
        # llama.cpp loads a split model only from its first part ("model must be loaded with the first split"), and
        # the fingerprint is the same from any part: the first part is the model's path for serving and the recipe.
        p = Path(paths[0])
    d = describe_file(str(paths[0]), "Opened before")     # a split model's metadata is in its first part
    if d.get("error"):
        raise VariantError(f"{p.name}: {d['error']}")
    arch = d.get("arch")
    fp, fp_error = None, None
    if missing is None:
        try:
            fp = fingerprint(paths[0], cache_dir=cache_dir)
        except Exception as e:  # noqa: BLE001 — a model we can't fingerprint can still get retrieval
            fp_error = f"{e.__class__.__name__}: {e}"
    else:
        fp_error = f"not every part of the split model is here ({missing})"
    try:
        meta = quick_meta(str(paths[0]))
    except Exception:  # noqa: BLE001
        meta = {}
    label = d.get("parameter_size")
    params, params_note = d.get("n_params"), None
    if d.get("n_params_from") in ("label", "estimate"):
        params_note = ("from the size in its name" if d["n_params_from"] == "label" else "estimated") + \
            ": not every part is here to count"
    types = (fp or {}).get("tensor_types") or {}
    quant = d.get("quantization") or (max(types, key=lambda k: (k != "F32", types[k])) if types else None)
    mem_need = int(d.get("mem_need") or 0)
    size = sum(q.stat().st_size for q in paths if q.exists())

    big, mp, active, whole = runs_on(arch, mem_need, mem) != "memory", None, None, mem_need
    if big and missing is None:
        mp = _memory_plan(paths[0], mem)
    if mp:
        z = mp["sizes"]
        active = int(z["weights_always"] + z["weights_active"]) if z["experts"] else None
        mem_need = int(mp["needed"])
        if mp["table"] and params and not params_note:
            params_note = (f"counted from the file: {_human(params - mp['table'])} main weights and "
                           f"{_human(mp['table'])} in its per-layer n-gram table, of which a token reads a few rows")
    reasons: list[str] = []
    if missing:
        reasons.append(f"The model is split into parts and some are missing: {missing}.")
    # What Engine.load would refuse with (the missing parts were named already).
    why = Engine.why_not({**d, "missing_parts": None, "mem_need": whole, "plan": mp}, mem)
    if why:
        reasons.append(why)
    elif big and not mp and not missing:
        reasons.append(f"The file says it is a {_family_name(arch, params) or arch} model ('{arch}') but holds none of its layers.")
    how = None if reasons else LOCAL if big else "compile"
    ctx = meta.get(f"{arch}.context_length")
    return _with_methods({
            "path": str(p), "name": d.get("name"), "title": d.get("title"), "arch": arch,  # p: the first part
            "family": _family_name(arch, params) or (FAMILY.get(arch) or {}).get("name") or _described(paths, missing),
            "format": "gguf",
            "size_label": label, "quant": quant, "file_type": quant, "params": params, "active_params": active,
            "params_note": params_note, "layers": d.get("layers"),
            "context_length": int(ctx) if isinstance(ctx, (int, float)) else None,
            "chat_template": bool(meta.get("tokenizer.chat_template")),
            "files": [{"path": str(q), "size": q.stat().st_size} for q in paths if q.exists()],
            "missing_parts": missing, "size": size,
            "fingerprint": (fp or {}).get("id"), "signature": signature_fields(fp) if fp else None,
            "fingerprint_notes": list((fp or {}).get("notes") or []), "fingerprint_error": fp_error,
            "big": big, "memory_plan": mp, "plan_text": (mp or {}).get("text"),
            "memory_needed": mem_need, "memory": mem,
            "supported": {"compile": not reasons, "how": how, "reason": reasons[0] if reasons else None,
                          "reasons": reasons},
            "retrieval": not d.get("silent"),
            "serve": (BIG.get(arch) or {}).get("serve") or (SERVED if big else "llama.cpp's llama-server (or Ollama)"),
            "serve_command": SERVE.format(path=_q(p), port=SERVE_PORT)})


def _described(paths, missing) -> str | None:
    """What kind of model this is, from its headers (as the model picker says it), or None."""
    from ..gguf_io import HeaderOnly
    from ..graph.anatomy import describe
    try:
        head = HeaderOnly(paths)
        return None if missing else describe(head.meta, list(head.tensors)).get("name")
    except Exception:  # noqa: BLE001 - only a name
        return None


def _with_methods(info: dict) -> dict:
    """`info` with "methods" (every way a variant of it can be made, the default first: "compile" or "local-lora" when
    Periscope can train it here, "retrieval" for every model that writes text, "external-lora" for the families
    packs/lora_recipe.py writes recipes for) and "external_lora" ({model, train_where, serve_where, eval}, or None)."""
    lm = lora_model(info)
    methods = ([info["supported"]["how"]] if info["supported"]["compile"] else []) + \
        (["retrieval"] if info["retrieval"] else []) + ([EXTERNAL] if lm else [])
    ext = None
    if lm:
        known = EXTERNAL_LORA[lm]
        small_glm = lm == "glm" and not (info.get("params") and info["params"] >= BIG["glm5-next"]["flagship"])
        where = known["train_where_other"] if small_glm else known["train_where"]
        if "{memory}" in where:
            where = where.format(memory=_gb(2 * info["params"]) if info.get("params") else "2 bytes a weight")
        ext = {"model": lm, "train_where": where, "serve_where": known["serve_where"], "eval": known["eval"]}
    return {**info, "methods": methods, "external_lora": ext}


# ====================================================================================================== local-lora: what it costs

# How much is asked to decide KEEP or DON'T KEEP on a model read from its file, where answers take minutes to hours: at most this many
# held-out questions (each asked four ways: base and trained, without and with the facts in front of it), and this many
# Godot tasks (base and trained, one try each). `--questions`, `--godot-tasks`; 0 questions means all of them.
JUDGE = {"questions": 24, "godot_tasks": 4}
GODOT_FIRST = ("move3d_camera_relative", "mouselook_clamp", "platformer2d", "coyote_time_2d", "move2d_topdown",
               "face_movement_3d", "springarm_no_clip", "signal_up_call_down")     # what models get wrong most, first
GODOT_TOKENS = 1500               # the longest script a Godot task may be answered with here
# Guesses for the estimate, (low, high): the tokens of an answer to a held-out question and of a Godot script, on average
# and in the longest one; and how many answers are written side by side (compile_lora.SideBySide: what memory has room for).
ANSWER_TOKENS, SCRIPT_TOKENS, BESIDE = ((30, 80), (120, 350)), ((250, 400), (700, 1200)), 16
OVERNIGHT, TOO_LONG = 14 * 3600, 24 * 3600      # the middle of the estimate: a night; more than a day


def _check_judge(judge) -> dict:
    """{"questions", "godot_tasks"}: whole numbers of at least 0, JUDGE's where not given. ValueError otherwise."""
    if judge is not None and not isinstance(judge, dict):
        raise ValueError(f'"judge" must be an object such as {{"questions": 24, "godot_tasks": 4}} (got {judge!r}).')
    out = dict(JUDGE)
    for k, v in (judge or {}).items():
        if k not in JUDGE:
            raise ValueError(f'"judge" has no setting {k!r}: it takes "questions" and "godot_tasks".')
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f'"{k}" must be a whole number of at least 0 (got {v!r}).')
        out[k] = v
    return out


def _duration(seconds) -> str:
    """45 -> '45 seconds', 5400 -> '1.5 hours', 200000 -> '2.3 days'."""
    if seconds < 1:
        return "1 second"
    for size, unit in ((86400, "day"), (3600, "hour"), (60, "minute"), (1, "second")):
        v = seconds / size
        if v >= (1.5 if size > 60 else 1) or size == 1:
            n = f"{v:.0f}" if v >= 10 or size == 1 else f"{v:.1f}".removesuffix(".0")
            return f"{n} {unit}" + ("" if n == "1" else "s")


def _between(span) -> str:
    """(1200, 9000) -> '20 minutes to 2.5 hours'; the unit once when both have the same."""
    lo, hi = (_duration(x) for x in span)
    if lo == hi:
        return lo
    return f"{lo.split()[0]} to {hi}" if lo.split()[1].rstrip("s") == hi.split()[1].rstrip("s") else f"{lo} to {hi}"


def _free_disk(folder) -> int | None:
    """Bytes free where `folder` is, or will be."""
    p = Path(folder).expanduser()
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return shutil.disk_usage(p).free
    except OSError:
        return None


def _training(cfg: dict | None, examples: int) -> dict:
    """The settings a big model is trained with on `examples` examples (strands.settings: its steps, batch, rank ...) before
    it is open; with little memory left, strands may put fewer examples in a step once it is."""
    from types import SimpleNamespace
    from .. import strands as st
    model, cfg = SimpleNamespace(big=True), cfg or {}
    n = max(1, round(examples * (1 - st.defaults(model, examples)["hold_out"])))
    return {**st.settings(model, [(0, 0)] * n, {"batch": min(st.BATCH, n), **cfg}), "examples": n}


def local_estimate(info: dict, *, examples: int = 100, tokens: int = 150, probes: int = 24, godot: bool = False,
                   cfg: dict | None = None, judge: dict | None = None, folder=None, engine=None) -> dict:
    """What making an adapter for a model read from its file takes on this computer, before anything starts: an ESTIMATE, from the
    memory plan of `info` (inspect_model) or, once the model is open, from the speed `engine` measured on it
    (Engine.estimate). `engine`: a Periscope Engine with this very model open, else None.

    `examples` of `tokens` tokens on average are trained on (steps as strands.settings chooses them, or cfg's), `probes`
    held-out questions there are (at most judge["questions"] are asked, four ways), `godot`: whether the Godot tasks
    run. `folder`: where the adapter goes.

    Returns {"seconds": [low, high], "text", "measured", "parts": {"training": {"steps" (at most), "batch", "seconds"}, "questions":
    {"asked", "answers", "seconds"}, "godot": {"tasks", "seconds"}}, "pass_seconds", "tokens_per_second",
    "disk": {"adapter" (at most), "full" (a whole new model file instead), "free"}} (sizes in bytes)."""
    from ..strand_jobs import soonest
    mp, judge = info["memory_plan"], _check_judge(judge)
    c = _training(cfg, examples)
    steps, batch, measured = c["steps"], c["batch"], bool(getattr(engine, "speed", None))
    fewest = soonest(c, c["examples"])                              # it ends by itself when it has learned
    # A step goes through the weights three times: there, and on the way back every layer once more and its gradients. The
    # gradient probe, the recording of the accepted answers and the looks at held-out examples are about ten more.
    count, words, z = (fewest + 10, steps + 10), tokens * batch, mp["sizes"]

    def one(n):
        """Seconds one pass over n tokens takes: every matrix, and each expert that one of the tokens goes to."""
        if measured:
            return [max(s, 0.1) / 300 for s in engine.estimate("train", tokens=n, steps=100)["seconds"]]  # rounded to 0.1
        used = z["active"] / z["experts"] if z["experts"] else 1
        share = (z["weights_always"] + z["weights_active"] / used * (1 - (1 - used) ** n)) / mp["weights"]
        return [p * share + n * o for p, o in zip(mp["pass_seconds"], mp["ops"])]
    train = [3 * n * s for n, s in zip(count, one(words))]

    def ask(n, lengths):
        """n answers from the base and n from the trained model, side by side: the questions, then a pass for every word."""
        if not n:
            return [0.0, 0.0]
        beside = min(BESIDE, n)
        return [2 * (math.ceil(n / beside) * whole + max(longest, n * mean / beside) * word)
                for (mean, longest), whole, word in zip(lengths, one(beside * tokens), one(beside))]
    asked = min(probes, judge["questions"] or probes)
    answers = 4 * asked
    questions = ask(2 * asked, ANSWER_TOKENS)
    tasks = min(judge["godot_tasks"], 21) if godot else 0
    scripts = ask(tasks, SCRIPT_TOKENS)
    pass_s = one(1000)
    tps = [1 / s for s in reversed(one(1))] if measured else list(mp["tokens_per_second"])
    total = [a + b + c for a, b, c in zip(train, questions, scripts)]
    adapter = 4 * mp["layers"] * 4 * mp["width"] * int(c["rank"]) * 4      # four matrices a layer, both halves, float32
    text = (f"About {_between(total)} on this computer ({'from its measured speed' if measured else 'an estimate'}): "
            f"{'at most ' if c['enough'] else ''}{steps} training steps of {batch} example{'s' if batch > 1 else ''} ({_between(train)}), "
            + (f"{asked} held-out question{'s' if asked != 1 else ''} asked four ways ({_between(questions)})" if asked else
               "no questions after it (the packs have none)")
            + (f", {tasks} Godot task{'s' if tasks != 1 else ''} before and after ({_between(scripts)})" if tasks else "")
            + f". One pass through the model's {_gb(mp['sizes']['streamed'])} of weights takes about {_between(pass_s)}.")
    return {"seconds": total, "text": text, "measured": measured,
            "parts": {"training": {"steps": steps, "batch": batch, "seconds": train},
                      "questions": {"asked": asked, "answers": answers, "seconds": questions},
                      "godot": {"tasks": tasks, "seconds": scripts}},
            "pass_seconds": pass_s, "tokens_per_second": tps,
            "disk": {"adapter": adapter, "full": info["size"], "free": _free_disk(folder) if folder else None}}


def recommend(info: dict, est: dict | None = None) -> dict:
    """Which way to a variant is recommended for this model on this computer, why (with the numbers) and when another
    one is better: {"method", "why", "numbers" (local-lora), "others": [{"method", "when"}]}. `est`: local_estimate's
    for the packs at hand (default: for a small pack)."""
    first, ext = info["methods"][0], info.get("external_lora") or {}
    others = []
    if first == "compile":
        why = ("Periscope holds this model in memory, so training the packs in takes minutes, and the result is an "
               "ordinary model file.")
        return {"method": first, "why": why, "numbers": None, "others": [
            {"method": "retrieval", "when": "For facts that must be exact or change often, and right away: Vision puts them in "
                                            "front of the model in every chat, next to a compiled variant too."}]}
    if ext:
        lead = ("When this computer is needed meanwhile, or the time above is too long: train" if first == LOCAL else
                "To change its weights: train a LoRA")
        others.append({"method": EXTERNAL, "when": f"{lead} {ext['train_where']}."})
    if first != LOCAL:
        return {"method": "retrieval", "why": f"Nothing can be trained here: {info['supported']['reason']}",
                "numbers": None, "others": others}
    est = est or local_estimate(info)
    mp, (low, high) = info["memory_plan"], est["seconds"]
    memory = f"{mp['total_memory'] / (1 << 30):.0f} GB of memory"
    room = (f"all {_gb(mp['sizes']['streamed'])} of weights it works with fit in {memory}" if mp["fits"] else
            f"of its {_gb(mp['sizes']['streamed'])} of weights about {_gb(mp['kept'])} fit in {memory}, and the rest is read "
            f"from the drive on every pass")
    numbers = {"memory": mp["total_memory"], "weights": mp["sizes"]["streamed"], "fits": mp["fits"],
               "kept": mp["kept"], "pass_seconds": est["pass_seconds"], "tokens_per_second": est["tokens_per_second"],
               "seconds": est["seconds"]}
    middle = math.sqrt(low * high)
    if middle <= TOO_LONG:
        long = "" if high <= OVERNIGHT else (
            f" Leave the computer plugged in and awake: {'a night is likely enough' if middle <= OVERNIGHT else 'one night may not be enough'}"
            f", and it can be stopped.")
        why = (f"Train it here: {room}, a pass takes about {_between(est['pass_seconds'])}, and the whole job about "
               f"{_between(est['seconds'])}.{long} Nothing leaves this computer.")
        others.insert(0, {"method": "retrieval", "when": (
            "Now, and next to the adapter afterwards: an adapter is good at style and habits, and the packs' facts stay "
            "exact when Vision puts them in front of the model.")})
        return {"method": LOCAL, "why": why, "numbers": numbers, "others": others}
    why = (f"Start with retrieval, which works today: training here is possible, but {room}, a pass takes about "
           f"{_between(est['pass_seconds'])}, and the whole job {_between(est['seconds'])}.")
    others.insert(0, {"method": LOCAL, "when": "With fewer training steps (--steps), fewer questions (--questions), a smaller "
                                               "quantization of the model, or days to spare."})
    return {"method": "retrieval", "why": why, "numbers": numbers, "others": others}


def _base_of(info: dict) -> dict:
    """The recipe's record of a base model."""
    return {"path": info["path"], "fingerprint": info.get("fingerprint"), "arch": info.get("arch"),
            "name": info.get("name"), "title": info.get("title"), "quant": info.get("quant"),
            "size_label": info.get("size_label"), "signature": info.get("signature")}


def _known_as(base: dict) -> set[str]:
    """The ids this very file goes by: its own, and the one Periscope up to 0.2.0 wrote down for a file made by
    llama-quantize (fingerprint.py, `padded`)."""
    old = ((base.get("signature") or {}).get("padded") or {}).get("id")
    return {i for i in (base.get("fingerprint"), old) if i}


def _lineage(old: dict, new: dict) -> dict:
    """How a recipe's base relates to another base (fingerprint.explain_lineage), or "different" with the reason when
    either has no fingerprint."""
    from .fingerprint import explain_lineage
    a = old.get("signature") or old.get("fingerprint")
    b = new.get("signature") or new.get("fingerprint")
    if not a or not b:
        return {"lineage": "different", "reason": "a fingerprint is missing (a model Periscope can't fingerprint, "
                                                  "e.g. safetensors), so the two can't be compared", "checks": {}}
    return explain_lineage(a, b)


# ====================================================================================================== packs


def _store(store):
    if store is not None:
        return store
    from . import jobs
    return jobs.pack_store()


def _resolve_packs(store: PackStore, packs) -> list[Pack]:
    """Pack objects for a list of packs, pack keys (slug, id or folder name), or recipe/plan entries."""
    from .jobs import NotFound
    if isinstance(packs, (str, Pack, dict)):
        packs = [packs]
    out, seen = [], set()
    for item in packs or []:
        if isinstance(item, Pack):
            pack = item
        else:
            keys = [item.get("key"), item.get("id")] if isinstance(item, dict) else [str(item)]
            pack = None
            for k in [k for k in keys if k]:
                try:
                    pack = store.get(k)
                    break
                except KeyError:
                    continue
            if pack is None:
                names = ", ".join(p.slug for p in store.list()) or "none yet"
                raise NotFound(f"No knowledge pack {keys[0] or keys[-1]!r} under "
                               f"{', '.join(map(str, store.roots))} (packs: {names}).")
        if pack.id not in seen:
            seen.add(pack.id)
            out.append(pack)
    if not out:
        raise VariantError("Name at least one knowledge pack for the variant.")
    return out


def _pack_entry(pack: Pack) -> dict:
    """What a plan and a recipe record about one pack: identity, version, licence and counts."""
    from . import compile_lora as cl
    allf = pack.all_facts()
    examples, counts = cl.examples_from_pack(pack)
    return {"key": pack.slug, "id": pack.id, "name": pack.name, "version": pack.version, "path": str(pack.path),
            "license": license_of(pack), "personal_copy": holds_personal_copies(pack), "books": _books(pack),
            "counts": {"facts": len(pack.facts()), "proposed_facts": sum(1 for f in allf if f.get("status") == "proposed"),
                       "behaviours": len(pack.behaviours()), "probes": len(pack.probes()),
                       "controls": int(counts.get("controls_held_out", 0)), "usage": len(pack.usage()),
                       "examples": len(examples),
                       "tokens": sum(min(384, len(json.dumps(x, ensure_ascii=False)) // 4) for x in examples)}}


# ====================================================================================================== where variants live


def variants_root(store: PackStore | None = None) -> Path:
    """The folder holding every variant: <first pack root>/variants (or _variants if a pack is called "variants")."""
    store = _store(store)
    root = store.home / VARIANTS_DIR
    if (root / "pack.json").exists():
        root = store.home / FALLBACK_DIR
    return root


def _load_recipe(folder: Path) -> dict | None:
    p = folder / RECIPE_FILE
    if not p.exists():
        return None
    rec = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(rec, dict) or rec.get("format") != FORMAT:
        raise VariantError(f"{p} isn't a {FORMAT} recipe (format {rec.get('format') if isinstance(rec, dict) else '?'!r})")
    return rec


def _save_recipe(folder: Path, recipe: dict):
    recipe["updated"] = now_iso()
    _atomic_write(folder / RECIPE_FILE, json.dumps(recipe, indent=1, ensure_ascii=False, default=str) + "\n")


def _peek_recipe(folder: Path) -> dict | None:
    """The recipe in `folder`, or None if there is none or it can't be read (for name lookups, never fatal)."""
    try:
        return _load_recipe(folder)
    except Exception:  # noqa: BLE001
        return None


def _slug_for(root: Path, name: str) -> str:
    """The folder of the variant called `name`: the folder of an existing recipe of exactly that name (a variant made
    before names were hashed keeps its folder), else variant_slug(name)."""
    for cand in dict.fromkeys((variant_slug(name), slugify(name))):
        rec = _peek_recipe(root / cand)
        if rec is not None and rec.get("name") == name:
            return cand
    return variant_slug(name)


_RECIPE_LOCKS: dict[str, threading.Lock] = {}
_RECIPE_LOCKS_GUARD = threading.Lock()


@contextlib.contextmanager
def _recipe_lock(folder: Path):
    """Held while a build reads, merges and writes a variant's recipe: one thread at a time in this process (a lock
    per variant folder) and, where the OS has advisory file locks (fcntl: Linux, macOS), one process at a time (a lock
    on <folder>/.variant.lock), so the app and the command line can't overwrite each other's builds either."""
    key = os.path.realpath(folder)
    with _RECIPE_LOCKS_GUARD:
        lock = _RECIPE_LOCKS.setdefault(key, threading.Lock())
    with lock:
        folder.mkdir(parents=True, exist_ok=True)
        try:
            import fcntl
        except ImportError:  # Windows: the in-process lock only
            fcntl = None
        fh = open(folder / LOCK_FILE, "a+") if fcntl is not None else None
        try:
            if fh is not None:
                fcntl.flock(fh, fcntl.LOCK_EX)
            yield
        finally:
            if fh is not None:
                try:
                    fcntl.flock(fh, fcntl.LOCK_UN)
                finally:
                    fh.close()


_RECIPE_FIELDS = ("name", "slug", "base", "method", "cfg", "register", "target", "private", "books", "packs", "lora", "judge")


def _commit(folder: Path, recipe: dict, start_history: int, start_outputs: int) -> dict:
    """Write a build's `recipe` back, merged with whatever another build of the same variant wrote since this one
    read it: this build's fields win; its new history entries (from index `start_history`) and outputs (from
    `start_outputs`) are added after those already on disk; and an earlier output whose GGUF this build overwrote is
    marked "superseded". Returns the recipe as written."""
    new_history = list(recipe.get("history") or [])[start_history:]
    new_outputs = list(recipe.get("outputs") or [])[start_outputs:]
    with _recipe_lock(folder):
        cur = _peek_recipe(folder)
        if cur is None:          # first build (or the file went away meanwhile): what this build read at its start
            cur = {k: v for k, v in recipe.items() if k not in ("history", "outputs")}
            cur["history"] = list(recipe.get("history") or [])[:start_history]
            cur["outputs"] = list(recipe.get("outputs") or [])[:start_outputs]
        elif cur.get("history"):
            new_history = [h for h in new_history if h.get("what") != "created"]
        for o in new_outputs:
            if not o.get("gguf"):
                continue
            for old in cur.get("outputs") or []:
                if (old.get("gguf") and not old.get("superseded")
                        and os.path.realpath(old["gguf"]) == os.path.realpath(o["gguf"])):
                    old["superseded"] = o["at"]
        cur.update({k: recipe[k] for k in _RECIPE_FIELDS if k in recipe})
        cur["history"] = list(cur.get("history") or []) + new_history
        cur["outputs"] = list(cur.get("outputs") or []) + new_outputs
        _save_recipe(folder, cur)
    return cur


def get_variant(store: PackStore | None, slug: str) -> dict:
    """A variant's recipe (variant.json) by slug (its folder name) or exact name, with "path": its folder. NotFound
    if there is none. A name is matched to its own recipe, never to another variant's that happens to share a slug."""
    from .jobs import NotFound
    root = variants_root(store)
    key = str(slug or "").strip()
    if key and key not in (".", "..") and Path(key).name == key and (root / key / RECIPE_FILE).exists():
        return {**_load_recipe(root / key), "path": str(root / key)}
    if key:
        natural = variant_slug(key) == slugify(key)          # nothing lost: "Qwen Godot" finds qwen-godot
        for cand in dict.fromkeys((variant_slug(key), slugify(key))):
            rec = _peek_recipe(root / cand)
            if rec is not None and (rec.get("name") == key or (natural and cand == slugify(key))):
                return {**rec, "path": str(root / cand)}
        for v in list_variants(store):
            if v.get("name") == key and not v.get("error"):
                return {**_load_recipe(Path(v["path"])), "path": v["path"]}
    have = ", ".join(v["slug"] for v in list_variants(store) if v.get("slug")) or "none yet"
    raise NotFound(f"No variant {slug!r} under {root} (variants: {have}).")


def _current_eval(outputs: list) -> dict | None:
    """The newest recorded `lora eval` (record_eval) that is about the adapter the variant has now: one recorded
    after the variant's newest build, when that build was an external-lora one, for the same LoRA recipe and the same
    base (fingerprint and file). None when there is none: a rebuild (onto another base or model, with other packs,
    or as another method) remakes or drops the recipe the earlier verdicts were about."""
    outputs = [o for o in outputs or [] if isinstance(o, dict)]
    last = max((i for i, o in enumerate(outputs) if o.get("what") != "lora eval"), default=None)
    if last is None:
        return None
    b = outputs[last]
    if b.get("method") != EXTERNAL or not isinstance(b.get("lora"), dict):
        return None
    for o in reversed(outputs[last + 1:]):
        if (o.get("what") == "lora eval" and o.get("lora") == b["lora"].get("slug")
                and o.get("base_fingerprint") == b.get("base_fingerprint")
                and os.path.realpath(o.get("base_path") or "") == os.path.realpath(b.get("base_path") or "")):
            return o
    return None


def list_variants(store: PackStore | None = None) -> list[dict]:
    """Every variant, newest first: slug, name, path, base (name, arch, path, fingerprint), packs, method, private,
    builds (how many builds; recorded evals aren't builds), last (the newest build's output), evals (how many `lora
    eval` verdicts were recorded), updated, lora (an external-lora variant's LoRA recipe: slug, path, model, route;
    else None), kept (the verdict of the newest recorded `lora eval` about the adapter the variant has now, see
    `_current_eval`: True, False, or None when there is none) and kept_from ({at, report, verified} of that eval, or
    None). A folder whose variant.json can't be read is listed with "error" instead of being skipped silently."""
    root = variants_root(store)
    out = []
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        if not (d / RECIPE_FILE).exists():
            continue
        try:
            r = _load_recipe(d)
        except Exception as e:  # noqa: BLE001 — reported, not fatal
            out.append({"slug": d.name, "path": str(d), "error": f"{e.__class__.__name__}: {e}"})
            continue
        base = r.get("base") or {}
        outputs = r.get("outputs") or []
        lora = r.get("lora") if isinstance(r.get("lora"), dict) else None
        builds = [o for o in outputs if isinstance(o, dict) and o.get("what") != "lora eval"]
        evals = [o for o in outputs if isinstance(o, dict) and o.get("what") == "lora eval"]
        current = _current_eval(outputs)
        out.append({"slug": r.get("slug") or d.name, "name": r.get("name"), "path": str(d),
                    "base": {k: base.get(k) for k in ("name", "arch", "path", "fingerprint")},
                    "packs": [{k: p.get(k) for k in ("key", "id", "version")} for p in r.get("packs") or []],
                    "method": r.get("method"), "private": bool(r.get("private")), "builds": len(builds),
                    "last": builds[-1] if builds else None, "evals": len(evals), "updated": r.get("updated"),
                    "lora": {k: lora.get(k) for k in ("slug", "path", "model", "route")} if lora else None,
                    "kept": current.get("kept") if current else None,
                    "kept_from": ({"at": current.get("at"), "report": (current.get("eval") or {}).get("report"),
                                   "verified": current.get("verified")} if current else None)})
    return sorted(out, key=lambda v: str(v.get("updated") or ""), reverse=True)


# ====================================================================================================== plan


def _step(sid, what, why, command, route, needs, can, blocked_by=(), then=None) -> dict:
    s = {"id": sid, "what": what, "why": why, "command": command, "route": route,
         "needs": {"teacher": False, "model_loaded": False, "tests": False, "you": False, "server": False, **needs},
         "can_run_now": bool(can), "blocked_by": [b for b in blocked_by if b]}
    if then:
        s["then"] = then
    return s


def _teacher_override(teacher) -> dict | None:
    """The teacher fields a caller chose (a Teacher, or a dict of its fields) as they go into a command line
    (--teacher-url, --teacher-model, --teacher-key-env) and a route body ("teacher"): never an API key itself."""
    from .teacher import Teacher
    if isinstance(teacher, Teacher):
        fields = {"base_url": teacher.base_url, "model": teacher.model, "api_key_env": teacher.api_key_env}
    elif isinstance(teacher, dict):
        fields = {k: teacher.get(k) for k in ("base_url", "model", "api_key_env")}
    else:
        return None
    out = {k: v.strip() for k, v in fields.items() if isinstance(v, str) and v.strip()}
    return out or None


def _teacher_flags(override: dict | None) -> str:
    """--teacher-url/--teacher-model/--teacher-key-env for a printed command ("" when nothing was chosen)."""
    return " ".join(f"{flag} {_q(override[k])}" for k, flag in (("base_url", "--teacher-url"),
                                                                ("model", "--teacher-model"),
                                                                ("api_key_env", "--teacher-key-env"))
                    if (override or {}).get(k))


def _teacher_check(pack_objs, needing, teacher, check: bool, settings: dict, explicit: bool, cache: dict) -> dict:
    """For each pack in `needing` (packs whose tests a teacher must write): the teacher the build-tests step's
    command and route will really use (the `teacher` you chose, over the pack's, over Periscope's setting, over
    Vision's server: jobs.resolve_teacher), whether it answers (asked only when `check`), and whether the pack's facts
    would stay on your machines (`_privacy`). "override" is what the command and route name: the teacher you chose,
    or, when `explicit` (the data folder isn't the command line's default, whose Teacher setting may differ), the one
    resolved here. `teacher=False` resolves without contacting anything."""
    from . import jobs
    from .evaluate import public_url
    chosen = _teacher_override(teacher) if teacher is not False else None
    out = {}
    for pack in pack_objs:
        if pack.slug not in needing:
            continue
        t = jobs.resolve_teacher(pack, chosen, settings=settings)
        printed = chosen if chosen is not None else (_teacher_override(t) if explicit else None)
        pv = _privacy(t.base_url, t.model)
        entry = {"url": public_url(t.base_url), "model": t.model, "reachable": None, "checked": False,
                 "error": "the teacher wasn't checked", "local": bool(pv["local"]),
                 "vision": jobs.is_vision_url(t.base_url),
                 "warning": _off_machine(pv) if not pv["local"] else pv.get("warning"), "override": printed}
        if check and teacher is not False:
            if t.base_url not in cache:
                cache[t.base_url] = jobs.why_unreachable(t.base_url, timeout=CHECK_TIMEOUT)
            why = cache[t.base_url]
            entry.update(reachable=why is None, checked=True,
                         error=jobs.unreachable_message(t.base_url, why) if why else None)
        out[pack.slug] = entry
    return out


def _private_teacher_warning(e: dict, t: dict) -> str | None:
    """The warning for a personal-copy pack whose facts build-tests would send to teacher `t` (a _teacher_check
    entry), or None when that teacher is on your machines."""
    who = f"{t.get('model') or 'the default model'} at {t.get('url')}"
    if not t.get("local"):
        return (f"{e['name']} comes from your personal copies, and build-tests would send its facts to {who}, "
                f"outside your machines ({t.get('warning')}). Choose a local teacher (--teacher-url: Ollama, "
                f"llama.cpp or your Spark) to keep them home.")
    if t.get("warning"):
        return (f"{e['name']} comes from your personal copies; build-tests sends its facts to the teacher. Vision's "
                f"local server passes them to whichever route {t.get('model') or 'its main model'!r} names: make "
                f"that a local model.")
    return None


def default_name(info: dict, packs: list[Pack]) -> str:
    """A name for a variant nobody named: '<model>-<pack>-<pack>'."""
    return slugify(f"{info.get('name') or 'model'}-{'-'.join(p.slug for p in packs)}")


def _opt_text(value, what: str) -> str | None:
    """An optional text argument, stripped (None when empty); ValueError if it isn't text."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{what} must be text (got {type(value).__name__}: {value!r}).")
    return value.strip() or None


def _check_method_name(method) -> str | None:
    """`method` as text, one of METHODS (ValueError otherwise); None when not given."""
    m = _opt_text(method, "The method")
    if m is None:
        return None
    if m.lower() not in METHODS:
        raise ValueError(f'"method" must be one of {", ".join(METHODS)} (got {method!r}).')
    return m.lower()


def _check_method(method, info: dict) -> str | None:
    """`method` checked against what the model allows (inspect_model's "methods"); None when not given. ValueError
    for a name that isn't a method, VariantError (with the reason) for one this model can't take. "compile" for a model
    that is read from its file means "local-lora"."""
    m = _check_method_name(method)
    if m is None:
        return None
    if m == "compile" and LOCAL in info["methods"]:
        return LOCAL                # "train it here", which for a model read from its file means an adapter
    if m in info["methods"]:
        return m
    if m in TRAINED_HERE:
        raise VariantError(f"{info['name']} " + (
            f"can't be trained here: {info['supported']['reason']}" if not info["supported"]["compile"] else
            f"fits in memory, so Periscope trains the packs into its weights and writes a new model file: use compile "
            f"({LOCAL} makes an adapter for a model that runs piece by piece from its file)."))
    others = " or ".join(x for x in info["methods"])
    raise VariantError(f"{info['name']} ({info.get('arch') or info.get('format')}) has no external-lora path: "
                       f"Periscope writes LoRA recipes for another machine (packs/lora_recipe.py) for Qwen4 ('qwen4exp') and "
                       f"GLM-5.3-Flash ('glm5-next') only. Use {others}.")


def _lora_slug(slug: str) -> str:
    """The LoRA recipe's name for the variant `slug`: variant-<slug>, kept within SLUG_MAX characters (a long slug
    is cut and given a hash of the whole, so two variants never share a recipe folder)."""
    s = LORA_SLUG_PREFIX + slug
    if len(s) <= SLUG_MAX:
        return s
    digest = hashlib.sha1(slug.encode("utf-8")).hexdigest()[:8]
    return f"{LORA_SLUG_PREFIX}{slug[:SLUG_MAX - len(LORA_SLUG_PREFIX) - 9].rstrip('-')}-{digest}"


def _lora_home(store: PackStore, pack: Pack) -> Path:
    """<the pack root holding `pack`>/_lora: where packs/lora_recipe.py puts a recipe by default, so `lora list`
    and `lora cloud` find it."""
    from .lora_recipe import RECIPES_DIR
    pp = Path(pack.path).resolve()
    for r in store.roots:
        try:
            pp.relative_to(Path(r).resolve())
            return Path(r) / RECIPES_DIR
        except ValueError:
            continue
    return Path(pack.path).parent / RECIPES_DIR


def _without_credentials(url: str | None) -> str | None:
    """`url` without user:password@, ?query and #fragment (evaluate.public_url), when it has any; else as it is.
    What a plan writes down (the recipe, its notes, the LoRA recipe, printed commands) never holds a credential."""
    if not url:
        return url
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return url
    if "@" not in parts.netloc and not parts.query and not parts.fragment:
        return url
    from .evaluate import public_url
    return public_url(url).rstrip("/") or None


def _shown_path(given, path: str) -> str:
    """`path` (inspect_model's, absolute here) as written in a command that runs on another machine: "~/..." when
    you gave the model as "~/..." (it expands to that machine's home there, the way lora_recipe keeps such a path for
    the Spark), else `path` as it is."""
    if not str(given or "").startswith("~/"):
        return path
    try:
        return "~/" + Path(path).relative_to(os.path.expanduser("~")).as_posix()
    except ValueError:
        return path


def _external_section(info: dict, pack_objs: list, store: PackStore, slug: str, name: str, held: dict | None,
                      target: dict, base_hf: str | None, lora_route: str | None, model_path=None) -> dict:
    """The plan's "external_lora": which LoRA recipe a build would write, where it goes, the route (lora_recipe's
    choose_route: ValueError for a route that doesn't fit the model) and where training, serving and the eval
    happen. A variant that already has a LoRA recipe keeps its folder, and when that recipe is written (same model
    and route) "written" is True and "commands" are its own. `model_path`: the model as you gave it ("~/..." is kept
    so in what runs on the Spark). "warnings": what the plan must say about the checkpoint."""
    from . import lora_recipe as lr
    lm = info["external_lora"]["model"]
    gguf = info["path"] if info.get("format") == "gguf" else None
    warnings = []
    hf_given = base_hf
    folder_hf = info["path"] if info.get("format") == "safetensors" else None
    qm = info.get("quant_method")
    if folder_hf and qm not in TRAINABLE_QUANTS:
        # e.g. the EXL3 folder a Spark serves: a copy requantized for serving, not weights to train on and merge into.
        if not base_hf:
            warnings.append(
                f"{folder_hf} is quantized for serving ({info.get('quant') or qm}: config.json quantization_config "
                f"quant_method {qm!r}). A LoRA is trained on and merged into the 16-bit weights (or the official "
                f"block-FP8 release), so this folder isn't used as the training checkpoint: "
                + (f"the recipe uses {lr.GLM_HF_DEFAULT} (the official release) unless you give --base-hf."
                   if lm == "glm" else "give --base-hf, the Hugging Face checkpoint's id or folder."))
        folder_hf = None
    elif base_hf and lr._looks_local(base_hf):
        bqm, _ = _hf_quant(Path(base_hf).expanduser())
        if bqm not in TRAINABLE_QUANTS:
            warnings.append(f"--base-hf {base_hf} is quantized for serving ({bqm}: config.json quantization_config "
                            f"quant_method {bqm!r}), but a LoRA is trained on and merged into the 16-bit weights (or "
                            f"the official block-FP8 release): give that checkpoint instead.")
    hf = base_hf or folder_hf
    # Qwen4 with its GGUF: "gguf" (Unsloth on the file you serve, the route that fits one Spark), "lora16" the fallback.
    request = lora_route or "auto"
    route, fallback, route_why = lr.choose_route(lm, request, {"arch": info.get("arch")} if gguf else None)
    rec_lora = (held or {}).get("lora") if held is not None and held.get("name") == name else None
    lslug = (rec_lora or {}).get("slug") or _lora_slug(slug)
    ldir = Path(rec_lora["path"]) if (rec_lora or {}).get("path") else _lora_home(store, pack_objs[0]) / lslug
    written, commands = False, None
    if rec_lora and (ldir / "recipe.json").is_file():
        try:
            on_disk = json.loads((ldir / "recipe.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            on_disk = None
        if isinstance(on_disk, dict) and on_disk.get("model") == lm and on_disk.get("route") == route:
            written = True
            commands = on_disk.get("commands") if isinstance(on_disk.get("commands"), dict) else None
    url_default, model_default = lr.SERVER_DEFAULTS[lm]
    family = "Qwen4" if lm == "qwen4" else (info.get("family") or "GLM-5.3-Flash")
    return {"model": lm, "family": family, "route": route, "fallback_route": fallback, "route_why": route_why,
            "route_title": lr.ROUTE_TITLES.get(route), "route_asked": lora_route, "route_request": request,
            "base_gguf": gguf, "base_gguf_shown": _shown_path(model_path, gguf) if gguf else None,
            "base_hf": hf, "base_hf_given": hf_given,
            "base_hf_default": lr.GLM_HF_DEFAULT if lm == "glm" and not hf else None, "params": info.get("params"),
            "lora_slug": lslug, "lora_dir": str(ldir), "recorded": bool(rec_lora), "written": written,
            "commands": commands,
            "train_where": info["external_lora"]["train_where"], "serve_where": info["external_lora"]["serve_where"],
            "eval": info["external_lora"]["eval"],
            "eval_url": target.get("url") or url_default, "eval_model": target.get("model") or model_default,
            "eval_url_placeholder": not target.get("url"), "warnings": warnings,
            "verified": (f"Nothing of this path has run on {family}, a DGX Spark or a real cloud service yet (the "
                         f"modules behind each step were tested on tiny models and stand-in servers).")}


def _glm_names(lslug: str) -> tuple[str, str]:
    """(NAME for the Spark repo's `variant.sh use DIR NAME`, the model name it then serves): cloud_train's rule."""
    from .cloud_train import glm_served_name, glm_variant_name
    return glm_variant_name(lslug), glm_served_name(lslug)


def _hf_placeholder(command: str | None) -> dict:
    """{"template", "fill_in"} for a recipe command that holds lora_recipe's BASE_HF_DIR placeholder (no --base-hf
    was given), else {}."""
    if not command or "BASE_HF_DIR" not in command:
        return {}
    return {"template": True, "fill_in": {"BASE_HF_DIR": "the folder of the model's Hugging Face checkpoint on the "
                                                         "Spark (or rebuild the variant with --base-hf)"}}


def _spark_train(command: str | None, ext: dict) -> tuple[str | None, dict]:
    """A recipe's training command as printed for the machine that runs it, plus {"template", "fill_in"}: lora_recipe's
    BASE_HF_DIR placeholder (`_hf_placeholder`), and SERVED_GGUF in place of this machine's absolute path of the GGUF
    (--gguf). That path is only right on the Spark when you planned on the Spark; a model given as "~/..." stays so
    (`_shown_path`) and needs nothing filled in."""
    if not command:
        return None, {}
    extra = _hf_placeholder(command)
    shown = ext.get("base_gguf_shown")
    token = f"--gguf {_q(shown)}" if shown and not shown.startswith("~/") else None
    if token and token in command:
        command = command.replace(token, "--gguf SERVED_GGUF")
        extra = {"template": True, "fill_in": {
            **(extra.get("fill_in") or {}),
            "SERVED_GGUF": (f"the GGUF's path on the Spark: {shown} is where this machine has it, which is right only "
                            f"if you planned on the Spark (plan with the model given as ~/..., and the command keeps "
                            f"that form, which the Spark reads as its own home)")}}
    return command, extra


def _external_steps(ext: dict, entries: list, where: dict, folder: Path, slug: str, name: str, path: str,
                    target: dict, clash: str | None, reach: str | None, check: bool, commands: dict | None = None,
                    written: bool = False) -> tuple[list, list]:
    """(steps, warnings) of the external-lora path, in order (see the module docstring). `commands`: the recipe's
    own (recipe.json "commands", once a build wrote it): the training step then runs the recipe's exact command.
    `written`: the recipe folder exists (a build's next steps, or a plan made after one), so copying it, the cloud
    steps and the stock model's base report can run now."""
    from .evaluate import public_url
    from .lora_recipe import GLM_HF_DEFAULT, HOME_ONLY as home_only, RENTED_KEEP_HOME as rented_home, _looks_local
    lm, ldir, lslug = ext["model"], ext["lora_dir"], ext["lora_slug"]
    remote = f"{REMOTE_LORA}/{lslug}"
    slugs = [e["key"] for e in entries]
    packs_arg = ",".join(slugs)
    # Always explicit: `lora eval` runs the Godot suite unless told --no-godot, and the route body says the same.
    godot_on = any("godot" in s for s in slugs)
    godot_flag = "--godot" if godot_on else "--no-godot"
    personal = [e for e in entries if e["personal_copy"]]
    empty = [e["key"] for e in entries if not (e["counts"]["facts"] or e["counts"]["behaviours"])]
    examples = sum(e["counts"]["examples"] for e in entries)
    no_tests = [e["key"] for e in entries if not e["counts"]["probes"]]
    # `lora eval` scores the packs that have tests and leaves the others out, saying so (a pack of Godot-verified
    # behaviours only is judged through the Godot tasks): only nothing at all to score blocks its steps.
    tests_block = ("no pack has tests yet (build-tests)" if no_tests and len(no_tests) == len(entries) and not godot_on
                   else "")
    one = len(no_tests) == 1
    tests_note = (f"{', '.join(no_tests)} {'has' if one else 'have'} no tests yet: `lora eval` leaves "
                  f"{'it' if one else 'them'} out of the packs' scores (build-tests first to score "
                  f"{'it' if one else 'them'})" if no_tests and not tests_block else None)
    route, fallback = ext["route"], ext["fallback_route"]
    steps, warnings = [], []
    not_yet = [] if written else ["write the LoRA recipe first (step lora-recipe)"]

    def step(sid, what, why, command, route_, needs, can, blocked=(), **extra):
        s = _step(sid, what, why, command, route_, needs, can, blocked, then=extra.pop("then", None))
        s["method"] = EXTERNAL
        s.update({k: v for k, v in extra.items() if v is not None})
        return s

    def eval_privacy(url, model) -> tuple[str | None, str | None]:
        """(warning, what blocks the step) for a `lora eval` step that sends the packs' test questions (and, with
        retrieval, their facts) to `model` at `url`: judged as the retrieval score steps are (`_privacy`)."""
        if not personal:
            return None, None
        pv = _privacy(url, model)
        names = ", ".join(e["name"] for e in personal)
        if not pv["local"]:
            return (f"`lora eval` sends the packs' test questions, and with retrieval their facts, to {model} at "
                    f"{public_url(url)}, outside your machines ({_off_machine(pv)}). {names} "
                    f"{'comes' if len(personal) == 1 else 'come'} from your personal copies: serve the model on your "
                    f"own machines (your Spark) and score it there. `lora eval` refuses this without --allow-hosted, "
                    f"which is left out of the command on purpose.",
                    "it would send text from your books off your machines: `lora eval` needs --allow-hosted for that")
        if pv.get("warning"):
            return (f"`lora eval` sends the packs' test questions and facts to Vision's local server, which passes "
                    f"them to whichever route {model!r} names: make that a local model.", None)
        return None, None

    nothing = [f"{', '.join(empty)}: nothing to train" if empty else "",
               "no training examples in any pack" if not examples and not empty else ""]
    books = sorted({b for e in personal for b in e["books"]})
    private_note = (f" The data holds text from your books ({', '.join(books) or 'personal copies'}) and stays in "
                    f"that folder on this machine." if personal else "")

    out = folder / "training-export"
    steps.append(step(
        "lora-export", "Read the training data first: the packs as chat conversations",
        "What the LoRA is trained on, as train_export writes it: confirmed facts as questions and answers, behaviours "
        "as conversations, corrected answers as preference pairs. The recipe step writes the same export into its own "
        "data/ folder, so this is only to look at it beforehand." + private_note,
        _cmd(PROG, where, "export-training", _q(packs_arg), "--out", _q(out)),
        {"method": "POST", "path": "/packs/training-export", "body": {"packs": slugs, "out": str(out)}},
        {}, not any(nothing), nothing, optional=True))

    parts = ["build", "--model", _q(path), "--name", _q(name), *[_q(s) for s in slugs], "--method", EXTERNAL]
    body = {"model": path, "name": name, "packs": slugs, "method": EXTERNAL}
    gguf_shown = ext.get("base_gguf_shown") or ext["base_gguf"]
    direct = ["lora", "recipe", "--model", lm, "--packs", _q(packs_arg), "--out", _q(ldir)]
    if ext["base_gguf"]:
        direct += ["--base-gguf", gguf_shown if gguf_shown.startswith("~/") else _q(gguf_shown)]
    if ext["base_hf_given"] or ext["base_hf"]:
        direct += ["--base-hf", _q(ext["base_hf"])]
        if ext["base_hf_given"]:
            parts += ["--base-hf", _q(ext["base_hf_given"])]
            body["base_hf"] = ext["base_hf_given"]
    if ext["route_asked"]:
        parts += ["--lora-route", _q(route)]
        direct += ["--route", route]
        body["lora_route"] = route
    for k, flag in (("url", "--target-url"), ("model", "--target-model")):
        if target.get(k):
            parts += [flag, _q(target[k])]
            body[f"target_{k}"] = target[k]
    parts.append(where["data"])
    blocked = list(nothing) + [clash or ""]
    if route == "gguf" and not ext["base_gguf"]:
        blocked.append("route gguf trains on the GGUF you serve, and this model is a Hugging Face folder: use route "
                       "lora16")
    hf_hint = ""
    if lm == "qwen4" and not ext["base_hf"]:
        hf_hint = (" Give --base-hf, the Hugging Face checkpoint's id or folder (the 16-bit route trains on it; "
                   "Unsloth's GGUF route and llama.cpp's LoRA converter read its config and tokenizer), or fill in "
                   "BASE_HF_DIR in the recipe's recipe.env later.")
    elif ext.get("base_hf_default"):
        hf_hint = f" The checkpoint defaults to {ext['base_hf_default']} (the official release, block FP8)."
    steps.append(step(
        "lora-recipe", f"Write the LoRA recipe for {ext['family']} and record the variant (nothing is trained here)",
        f"Writes {ldir}: the packs' training data (data/), train_lora.py, convert_and_serve.sh and a README with every "
        f"step for your setup (packs/lora_recipe.py; route {route}: {ext['route_title']}"
        + (f"; {fallback} recorded as the fallback" if fallback else "") + f"), and records it in the variant "
        f"{name}. The same as `{_cmd(PROG, where, *direct)}`, plus the variant's record. Nothing is uploaded."
        + hf_hint + "".join(f" {w}" for w in ext.get("warnings") or []) + private_note,
        _cmd(VARIANT_PROG, where, *parts), {"method": "POST", "path": "/variants/build", "body": body},
        {}, not any(blocked), blocked))

    cloud_plan = ["lora", "cloud", "plan", _q(ldir)]
    cloud_submit = ["lora", "cloud", "submit", _q(ldir)]
    try:
        from .cloud_providers.ssh import LOCAL_DATA_FILES
        ssh_home = [f for f in LOCAL_DATA_FILES if f not in home_only]
    except Exception:  # noqa: BLE001 — the ssh provider unavailable: the files every provider keeps home
        ssh_home = []
    consent = ("`lora cloud submit` uploads only after you agree to the consent text, which names the provider and "
               f"every file that leaves this machine ({', '.join(home_only)} never do"
               + (f"; over ssh, {', '.join(ssh_home)} stay home too" if ssh_home else "") + ").")
    cloud_warning = None
    if personal:
        consent += (" The data holds text from your books, so submit refuses it unless you also add "
                    "--allow-private-data, a second opt-in left out of the command on purpose: read the consent text "
                    "first.")
        cloud_warning = (f"Training {name}'s LoRA on rented GPUs would upload the packs' training data, which holds "
                         f"text from your books ({', '.join(books) or 'personal copies'}): `lora cloud submit` asks "
                         f"for consent naming the provider, plus --allow-private-data. "
                         + ("Training on your own Spark keeps it home." if lm == "qwen4" else
                            "To keep it home, let Periscope train the adapter on this computer (--method local-lora): "
                            "nothing is uploaded."))
        warnings.append(cloud_warning)

    if lm == "qwen4":
        spark_route = route == "gguf"
        host = SPARK_HOST if spark_route else "GPU_BOX"
        copy_warning = (f"Copying {name}'s recipe to a GPU machine that isn't yours sends the packs' training data, "
                        f"which holds text from your books ({', '.join(books) or 'personal copies'}): train on your "
                        f"Spark (route gguf) to keep it home." if personal else None)
        if copy_warning and not spark_route:
            warnings.append(copy_warning)
        steps.append(step(
            "lora-copy", "Copy the recipe folder to your Spark" if spark_route else
                         "Copy the recipe folder to the GPU machine that trains it",
            (f"Training runs there. {SPARK_HOST} is your Spark's ssh name, as the recipe's README writes it; the "
             f"folder goes from your machine to your own machine. " if spark_route else
             f"Route {route} trains a 16-bit LoRA, which doesn't fit one Spark ({QWEN4_16BIT_MEMORY}). GPU_BOX is that "
             f"machine (or let lora-train-cloud copy it for you); the files that stay home ({', '.join(rented_home)}: "
             f"pack names, book titles, the held-out tests, your folders and the Spark-side script) are left out. ")
            + ("The paths in its recipe.env (SERVED_GGUF, BASE_HF_DIR) are as this machine sees them: set them to "
               "where that machine keeps those files." if spark_route else
               "Steps 4-5 run on your Spark from its own copy of the whole folder.") + private_note,
            "rsync -a " + ("" if spark_route else "".join(f"--exclude /{f} " for f in rented_home))
            + f"{_q(ldir)}/ {host}:{remote}/", None, {"you": True}, written, not_yet,
            **({} if spark_route else {"template": True, "fill_in": {"GPU_BOX": "the GPU machine's ssh name"},
                                       "warning": copy_warning})))
        on_spark = []          # what the steps that run on the Spark wait for, besides their own inputs
        if not spark_route:
            # The 16-bit LoRA trains on GPU_BOX, but the adapter is converted, served and scored on the Spark (and
            # the GGUF fallback trains there): the folder goes there too, as the recipe's README says for this route.
            steps.append(step(
                "lora-copy-spark", "Copy the recipe folder to your Spark as well: the adapter is converted, served and "
                                   "scored there",
                f"lora-serve and lora-eval run on the Spark, in {remote}"
                + (", and so does the fallback (Unsloth on the GGUF you serve)" if fallback == "gguf" else "")
                + f". {SPARK_HOST} is your Spark's ssh name, as the recipe's README writes it; the whole folder goes "
                f"from your machine to your own machine. When the adapter is trained on GPU_BOX, the second command, "
                f"run on the Spark, copies its adapter/ back into that folder (the README's step for this route); an "
                f"adapter trained with lora-train-cloud comes home with `lora cloud fetch JOB` and goes into adapter/ "
                f"there the same way.",
                f"rsync -a {_q(ldir)}/ {SPARK_HOST}:{remote}/", None, {"you": True}, written, not_yet,
                then=f"cd {remote} && rsync -a GPU_BOX:{remote}/adapter/ adapter/", template=True,
                fill_in={"GPU_BOX": "the GPU machine's ssh name (as in lora-copy)"}))
            on_spark = ["copy the recipe folder to your Spark first (lora-copy-spark)"]
        train = (commands or {}).get("train")
        exact = ("The command is the recipe's own (recipe.json commands.train; README step 3)." if train else
                 "The exact command is written into the recipe (README.md, and recipe.json commands.train) by the "
                 "recipe step.")
        where_ = ["runs on your Spark, once the recipe folder is there (lora-copy)" if spark_route else
                  "runs on the GPU machine, once the recipe folder is there (lora-copy)"] if written else not_yet
        train_cmd, extra = _spark_train(train, ext)
        steps.append(step(
            "lora-train", ("Train the adapter on your Spark: Unsloth on the GGUF you serve" if spark_route else
                           f"Train the 16-bit LoRA on a GPU with room for it: {ext['route_title']}"),
            f"Memory: {QWEN4_GGUF_MEMORY if spark_route else QWEN4_16BIT_MEMORY}. {exact} train_lora.py pushes "
            f"nothing and runs no trackers." + (" Stop the served model first: the Spark's memory is shared."
                                                if spark_route else ""),
            f"cd {remote} && {train_cmd}" if train_cmd else None, None, {"you": True}, False, where_, **extra))
        if fallback:
            fb = (commands or {}).get("train_fallback")
            fb_spark = fallback == "gguf"
            if not written:
                where_fb = not_yet
            elif fb_spark:
                where_fb = [f"runs on your Spark, once the recipe folder is there "
                            f"({'lora-copy' if spark_route else 'lora-copy-spark'})"]
            else:
                where_fb = ["runs on a GPU machine with room for it, once the recipe folder is there (copy it as "
                            "lora-copy does for route lora16, without the files that stay home; or let "
                            "lora-train-cloud do it)"]
            fb_cmd, fb_extra = _spark_train(fb, ext)
            steps.append(step(
                "lora-train-fallback",
                ("Or on your Spark instead: Unsloth on the GGUF you serve" if fb_spark else
                 "Or a 16-bit LoRA instead, on a GPU with room for it (not one Spark)"),
                (f"The recipe's fallback route (recipe.json commands.train_fallback). Memory: "
                 f"{QWEN4_GGUF_MEMORY if fb_spark else QWEN4_16BIT_MEMORY}. The 16-bit route is the one Periscope ran "
                 f"end to end, on a tiny model. Its adapter is converted, fused and served the same way."),
                f"cd {remote} && {fb_cmd}" if fb_cmd else None, None, {"you": True}, False, where_fb,
                alternative_to="lora-train", **fb_extra))
        steps.append(step(
            "lora-train-cloud", "Or rent the GPUs for a 16-bit LoRA (Hugging Face Jobs, or any box over ssh)",
            "Hugging Face Jobs runs the recipe's 16-bit command (its fallback when the main one trains on your local "
            "GGUF) on the smallest flavor with enough GPU memory, and says what it costs; `--provider ssh --host HOST "
            "--user USER` uses a box you rent yourself. " + consent + " `lora cloud fetch JOB` brings the adapter "
            "back into the recipe's cloud/results/ and prints the steps to convert, fuse and serve it.",
            _cmd(PROG, where, *cloud_plan, "--provider", "hf-jobs"), None, {"you": True}, written, not_yet,
            then=_cmd(PROG, where, *cloud_submit, "--provider", "hf-jobs", "--i-understand-this-uploads-my-data"),
            alternative_to="lora-train", warning=cloud_warning))
        script = "qwen4-merge" if route == "merge" else "qwen4"
        what = ("Merge the adapter into the weights, convert and quantize the GGUF, and serve it beside the base"
                if route == "merge" else
                "Convert the adapter to a GGUF LoRA, fuse it into the GGUF's attention tensors, and start "
                "llama-server --lora")
        steps.append(step(
            "lora-serve", what,
            ("convert_and_serve.sh runs llama.cpp's convert_lora_to_gguf.py, then `python -m periscope.packs lora "
             "fuse ADAPTER.gguf --base BASE.gguf --out FUSED.gguf` (Qwen4's GGUF stores q, k, v and the gate fused "
             "as attn_qkv_gate, and llama-server refuses the split adapter otherwise), then llama-server -m <your "
             "GGUF> --lora <fused> with your own flags (SERVER_ARGS in recipe.env). " if route != "merge" else
             "convert_and_serve.sh runs `lora merge`, llama.cpp's convert_hf_to_gguf.py and llama-quantize, then "
             "llama-server on the merged GGUF (on its own port; the base keeps its own). ")
            + "It runs on the Spark: an adapter trained elsewhere goes into its adapter/ folder there first (`lora "
              "cloud fetch JOB` brings one trained with lora cloud home). Periscope must be installed on the Spark for "
              "the lora steps (PERISCOPE in recipe.env). DRY_RUN=1 prints every command first.",
            f"cd {remote} && DRY_RUN=1 ./convert_and_serve.sh {script}", None, {"you": True, "server": True}, False,
            on_spark + ["train the adapter first"], then=f"cd {remote} && ./convert_and_serve.sh {script}"))
        if route == "merge":
            ev = ["lora", "eval", "--url", _q(ext["eval_url"]), "--model", _q(ext["eval_model"]), "--adapter-url",
                  "http://SPARK:8081/v1", "--adapter-model", _q(f"{ext['eval_model']}-merged"), "--kind",
                  "llama-server"]
            ev_route = {"url": ext["eval_url"], "model": ext["eval_model"], "adapter_url": "http://SPARK:8081/v1",
                        "adapter_model": f"{ext['eval_model']}-merged", "kind": "llama-server"}
        else:
            ev = ["lora", "eval", "--url", _q(ext["eval_url"]), "--model", _q(ext["eval_model"]), "--toggle-lora"]
            ev_route = {"url": ext["eval_url"], "model": ext["eval_model"], "toggle_lora": True}
        ev += ["--packs", _q(packs_arg), "--n", "3", godot_flag, EVAL_RECIPE_DIR, _q(ldir)]
        ev_route["recipe_dir"] = ldir
        fill = {}
        if ext["eval_url_placeholder"] or route == "merge":
            fill["SPARK"] = "your Spark's address (plan with --target-url, where it serves the model, to fill it in)"
        if ext["eval_url_placeholder"]:
            fill["PORT"] = "the port llama-server listens on"
        ev_warning, ev_block = eval_privacy(ext["eval_url"], ext["eval_model"])
        if ev_warning:
            warnings.append(ev_warning)
        blocked = ["train and serve the adapter first", tests_block, ev_block or ""]
        steps.append(step(
            "lora-eval", "Is it worth keeping? Base against base + adapter on the packs' held-out tests"
                         + (" and the Godot tasks" if godot_on else ""),
            ("One llama-server holds both: `lora eval --toggle-lora` sets the adapter to 0 for the base side and 1 "
             "for the adapter side (POST /lora-adapters), scores both, and puts it back. " if route != "merge" else
             "The base and the merged model, each on its own port, scored on the same held-out tests. ")
            + "The verdict reuses the compile thresholds: it must help and break nothing it wasn't trained on. "
              "With the recipe folder, the recipe's data/heldout.json says which tests were held out of training, "
              "and the report is saved there (eval-<time>.json)."
            + ("" if godot_on else " No pack is about Godot, so --no-godot leaves the Godot suite out."),
            _cmd(PROG, where, *ev), {"method": "POST", "path": "/lora/eval",
                                     "body": {**ev_route, "packs": slugs, "godot": godot_on, "n": 3}},
            {"server": True, "tests": True}, False, blocked, template=bool(fill) or None, fill_in=fill or None,
            warning="; ".join(w for w in (ev_warning, tests_note) if w) or None))
        keep_no = "serve the GGUF without --lora again (your usual llama-server or Spark Swapper card)"
    else:
        variant_name, served = _glm_names(lslug)
        steps.append(step(
            "lora-train-cloud", "Train the LoRA on rented GPUs: Hugging Face Jobs, if one of its flavors is big enough",
            "A 16-bit LoRA of GLM-5.3-Flash needs its bf16 weights (~640 GB) plus working room: 8x H200 (141 GB each) "
            "or 8x B200 class. Hugging Face Jobs picks the smallest flavor with enough GPU memory (h200x8 is 8x H200) "
            "or says none is big enough, with the price. " + consent,
            _cmd(PROG, where, *cloud_plan, "--provider", "hf-jobs"), None, {"you": True}, written, not_yet,
            then=_cmd(PROG, where, *cloud_submit, "--provider", "hf-jobs", "--i-understand-this-uploads-my-data"),
            warning=cloud_warning))
        steps.append(step(
            "lora-train-box", "Or on an 8x H200/B200-class box you rent yourself, over ssh",
            "Any machine you can reach over ssh (RunPod, Lambda, Vast.ai, CoreWeave...): your ssh key is the "
            "credential, and the recipe folder is copied over and trained in the background. " + consent,
            _cmd(PROG, where, *cloud_plan, "--provider", "ssh", "--host", "GPU_BOX", "--user", "USER"), None,
            {"you": True}, False, not_yet + ["fill in GPU_BOX and USER"],
            then=_cmd(PROG, where, *cloud_submit, "--provider", "ssh", "--host", "GPU_BOX", "--user", "USER",
                      "--i-understand-this-uploads-my-data"),
            alternative_to="lora-train-cloud", template=True,
            fill_in={"GPU_BOX": "the rented box's address", "USER": "your login on it"},
            warning=cloud_warning))
        steps.append(step(
            "lora-fetch", "Bring the adapter home when the job is done",
            f"`lora cloud status JOB` shows how far it got; `lora cloud fetch JOB` downloads the adapter into "
            f"{ldir}/cloud/results/<provider>-<job id>/ and prints the exact next steps for it. Then `lora cloud "
            f"forget JOB` deletes what was uploaded, where the provider allows it.",
            _cmd(PROG, where, "lora", "cloud", "status", "JOB"), None, {"you": True}, False,
            ["the training job runs first"], then=_cmd(PROG, where, "lora", "cloud", "fetch", "JOB"),
            template=True, fill_in={"JOB": "the job id `lora cloud submit` printed (or the job record's path)"}))
        base_id = ext["base_hf"] or ext.get("base_hf_default")
        official = base_id == GLM_HF_DEFAULT
        if official:          # the official release's own figures (your GLM repo's scripts/config.sh)
            disk = (f"the base ({base_id}: about 306 GiB in block FP8) and the merged copy (about 306-323 GiB with "
                    f"the recipe's attention-only targets: untouched tensors stay FP8, the touched ones are written "
                    f"in bf16; towards ~640 GB if the adapter touches the routed experts)")
        else:
            merged = f"about {_gb(2 * ext['params'])}" if ext.get("params") else "2 bytes a weight"
            disk = f"the base ({base_id}) and the merged bf16 copy ({merged})"
        if _looks_local(base_id):
            base_fill = (f"the folder on the Spark holding the checkpoint this machine has at {base_id} (copy it "
                         f"there: the 16-bit or block-FP8 weights, not a requantized copy)")
        else:
            base_fill = f"a folder on the Spark holding {base_id} (hf download {base_id} --local-dir BASE_HF_DIR)"
        steps.append(step(
            "lora-merge", "Merge the adapter into the weights on your Spark, shard by shard",
            f"lora merge streams the base one shard at a time (low memory), dequantizing what the adapter touches; "
            f"it needs disk for {disk}. Copy the fetched adapter folder to the Spark first. Run on the Spark, with "
            f"Periscope installed.",
            f"{PROG} lora merge --base-hf BASE_HF_DIR --adapter ADAPTER_DIR --out {remote}/merged --dtype bf16",
            None, {"you": True}, False, ["train on rented GPUs and fetch the adapter first"], template=True,
            fill_in={"BASE_HF_DIR": base_fill,
                     "ADAPTER_DIR": f"the adapter folder `lora cloud fetch` brought back under {ldir}/cloud/results/, "
                                    f"copied to the Spark"}))
        steps.append(step(
            "lora-exl3", "Requantize the merged model to EXL3 for one Spark",
            f"The Spark repo's convert runs exllamav3's convert.py after the stock 2.5 bpw checkpoint's recipe "
            f"(needs a CUDA GPU: the Spark's, or the rented box's with EXL3_DEVICES=0,...,7, bringing only the ~95 "
            f"GiB EXL3 folder back). Or print the exllamav3 command yourself: `{PROG} lora exl3-command --merged "
            f"{remote}/merged --out {remote}/exl3 --bits 2.5 --head-bits 6`.",
            f"cd {GLM_REPO_DIR} && ./scripts/variant.sh convert {remote}/merged {remote}/exl3", None,
            {"you": True}, False, ["merge first"]))
        base_ev = ["lora", "eval", "--url", _q(ext["eval_url"]), "--model", _q(ext["eval_model"]), "--kind",
                   "tensorfold", "--packs", _q(packs_arg), "--n", "3", godot_flag, EVAL_RECIPE_DIR, _q(ldir),
                   EVAL_SAVE_BASE]
        fill = ({"SPARK": "your Spark's address (plan with --target-url, where it serves GLM, to fill it in)"}
                if ext["eval_url_placeholder"] else None)
        base_warning, base_block = eval_privacy(ext["eval_url"], ext["eval_model"])
        blocked = [tests_block]
        if fill:
            blocked.append("fill in SPARK")
        elif not check:
            blocked.append(f"whether anything answers at {ext['eval_url']} wasn't checked")
        elif reach:
            blocked.append(f"nothing answers at {ext['eval_url']} ({reach}): start the stock model first")
        # --recipe-dir names the recipe folder, which the recipe step writes: until then `lora eval` refuses it.
        blocked += not_yet + [base_block or ""]
        steps.append(step(
            "lora-eval-base", "Score the stock model now, while the Spark still serves it, and keep its report",
            "One Spark serves one GLM at a time, so the stock model is scored alone before the switch and saved as "
            "a base report in the recipe folder (base-<time>.json); the variant is compared against it afterwards. "
            "A base report is only good for the pack versions it was made from. Mind what the stock checkpoint is: "
            "Mia-AiLab's EXL3, while "
            "yours is requantized by you, so the difference measures the adapter and the two quantizations unless "
            "you also requantize the unmerged bf16 weights with the same settings (adapter_eval's docstring)."
            + ("" if godot_on else " No pack is about Godot, so --no-godot leaves the Godot suite out (the later "
                                   "comparison takes that from the report)."),
            _cmd(PROG, where, *base_ev),
            {"method": "POST", "path": "/lora/eval",
             "body": {"url": ext["eval_url"], "model": ext["eval_model"], "kind": "tensorfold", "packs": slugs,
                      "godot": godot_on, "n": 3, "recipe_dir": ldir, "save_base_report": True}},
            {"server": True, "tests": True}, not any(blocked), blocked, template=bool(fill) or None, fill_in=fill,
            warning="; ".join(w for w in (base_warning, tests_note) if w) or None))
        steps.append(step(
            "lora-use", f"Serve the variant on the Spark (it answers as {served})",
            "variant.sh checks the EXL3 folder (config.json, codebook, size, tokenizer) and writes MODEL_DIR and "
            "SERVED_NAME into scripts/local.sh; the restart loads it. `./scripts/variant.sh stock` and a restart go "
            "back to the published checkpoint.",
            f"cd {GLM_REPO_DIR} && ./scripts/variant.sh use {remote}/exl3 {_q(variant_name)} && ./start.sh restart",
            None, {"you": True, "server": True}, False,
            ["requantize to EXL3 first", "save the stock model's report first (lora-eval-base)"]))
        ev_warning, ev_block = eval_privacy(ext["eval_url"], served)
        for w in (base_warning, ev_warning):
            if w and w not in warnings:
                warnings.append(w)
        ev = ["lora", "eval", "--url", _q(ext["eval_url"]), "--model", _q(served), "--kind", "tensorfold",
              EVAL_RECIPE_DIR, _q(ldir), EVAL_AGAINST, "latest"]
        steps.append(step(
            "lora-eval", f"Is it worth keeping? {served} against the stock model's saved report",
            "The same held-out tests" + (" and Godot tasks" if godot_on else "") + " on the variant, compared with the "
            "stock report probe by probe (the packs and settings come from the report: it is refused if a pack "
            "changed since); the verdict reuses the compile thresholds: it must help and break nothing it wasn't "
            "trained on. The report is saved in the recipe folder (eval-<time>.json).",
            _cmd(PROG, where, *ev),
            {"method": "POST", "path": "/lora/eval",
             "body": {"url": ext["eval_url"], "model": served, "kind": "tensorfold", "recipe_dir": ldir,
                      "against_report": "latest"}},
            {"server": True, "tests": True}, False,
            ["serve the variant first (lora-use)"] + [b for b in blocked if b and "answers at" not in b
                                                      and b != base_block] + [ev_block or ""],
            template=bool(fill) or None, fill_in=fill, warning=ev_warning))
        keep_no = f"go back to the stock model: cd {GLM_REPO_DIR} && ./scripts/variant.sh stock && ./start.sh restart"

    steps.append(step(
        "lora-keep", "Keep it only if the verdict says so, and record the verdict in the variant",
        f"Keep: leave it served; Vision keeps putting the packs' facts in front of it too. Don't keep: {keep_no}. "
        f"record-eval adds the verdict and its reasons to the variant's outputs, so `variant show` and the Workshop "
        f"show which adapter was kept and why. `latest` is the newest eval-<time>.json in the recipe folder; give "
        f"the report's path instead if `lora eval` saved it elsewhere.",
        _cmd(VARIANT_PROG, where, "record-eval", _q(slug), "latest"), None, {"you": True}, False,
        ["run lora eval first"]))
    return steps, warnings


def _open_in(E, path: str):
    """Engine `E` if the model at `path` is the one it has open (its estimates are then measured), else None."""
    if E is None or getattr(E, "model", None) is None:
        return None
    return E if os.path.realpath((E.model_info or {}).get("path") or "") == os.path.realpath(path) else None


def _local_steps(info: dict, local: dict, entries: list, where: dict, name: str, path: str, tail: list, parts: list,
                 body: dict, clash: str | None, blocked: list, folder: Path, full_copy: bool = False) -> list[dict]:
    """The steps of a local-lora plan: the build (which writes a whole new model file too, for who wants one)."""
    judge, parts = local["judge"], [x for x in parts if full_copy or x != "--no-register"]
    for k, flag in (("questions", "--questions"), ("godot_tasks", "--godot-tasks")):
        if judge[k] != JUDGE[k]:
            parts += [flag, str(judge[k])]
    body = {k: v for k, v in body.items() if full_copy or k != "register"}
    if judge != JUDGE:
        body["judge"] = judge
    g = local["parts"]["godot"]["tasks"]
    step = _step(
        "build", f"Train {len(entries)} pack{'s' if len(entries) != 1 else ''} into an adapter for {info['name']} here, test "
        f"it against the base, and keep it only if it helped",
        "Periscope opens the file (all parts of a split one) and runs it piece by piece, so it needn't fit in memory. One "
        "small adapter is trained on every pack together; the model file itself is never changed"
        + (". " if full_copy else " or copied. ") + "Then the base "
        "and the trained model answer the same held-out questions, without and with the facts in front of them"
        + (f", and write {g} Godot scripts each, judged by a real Godot 4" if g else "")
        + ". KEEP or DON'T KEEP." + (f" On KEEP the whole model is also written once more with the adapter built in "
                                     f"({_gb(local['disk']['full'])})." if full_copy else "")
        + f" {local['text']} It can be stopped at any time.",
        _cmd(VARIANT_PROG, where, *parts, *tail), {"method": "POST", "path": "/variants/build", "body": body},
        {"model_loaded": True, "tests": True}, not any([*blocked, clash]), [*blocked, clash or ""])
    step["estimate"] = {"seconds": local["seconds"], "text": local["text"], "measured": local["measured"]}
    return [step]


def plan(model_path, packs, store: PackStore | None = None, *, name: str | None = None, cfg: dict | None = None,
         teacher=None, target_url: str | None = None, target_model: str | None = None, register: bool | None = None,
         data=None, memory: int | None = None, check: bool = True, method: str | None = None,
         base_hf: str | None = None, lora_route: str | None = None, judge: dict | None = None,
         engine=None, full_copy: bool | None = None) -> dict:
    """What it takes to make the variant "this model file + these packs", step by step. Nothing is changed.

    `packs`: pack keys (slug, id or folder name) or Pack objects. `name`: the variant's name, one line of text
    (default '<model>-<packs>'). `cfg`: training settings for a compile (steps, rank, alpha, lr, beta, layers,
    max_len; checked by type, ValueError if wrong). `teacher`: a Teacher (or dict of its fields) for steps that need
    one (writing tests); the build-tests command and route then name it, so running the step uses the teacher that
    was checked. None uses each pack's teacher (pack.json > Periscope's setting > Vision's local API server), exactly
    as the printed command will. False doesn't contact it. It is only contacted, for a quick "are you there?", when a
    pack needs tests. `target_url` / `target_model`: where the model is served, for the retrieval scoring steps
    (default llama-server's http://127.0.0.1:8080/v1 and the model's name) and, for external-lora, the `lora eval`
    steps and the LoRA recipe's server (default your Spark: http://SPARK:PORT/v1 for Qwen4, http://SPARK:8888/v1 for
    GLM, to fill in); a build keeps them in the recipe. A user:password@ (or ?query) in the URL is left out of the
    plan, with a warning: nothing written down holds a credential (a key goes in an environment variable when you
    run a step).
    `register`: whether the variant goes into Ollama (default: if Ollama is installed; True without Ollama, or with a
    name Ollama refuses, blocks the build step). `data`: Periscope's data folder (default $PERISCOPE_DATA or
    ~/.periscope), where exports land. `memory`: as for inspect_model. `check=False` contacts no server at all
    (teacher or model server); steps that need one say it wasn't checked.

    `method`: what a build of this plan does: "compile", "local-lora", "retrieval" or "external-lora" (one of the
    model's inspect_model "methods"; VariantError for another). Default: the first of them, which trains the packs in
    here whenever Periscope can ("compile", or "local-lora" for a model read from its file), else retrieval. `full_copy`
    (local-lora): also write the whole model as a new file with the adapter built in, for programs that can't load an adapter
    (then Ollama can have it too; it takes the model's size on the drive). `judge`
    (local-lora): {"questions": at most this many held-out questions (0: all), "godot_tasks": how many Godot tasks}
    (JUDGE). `engine`: a Periscope Engine; when it has this very file open, the estimate uses the speed it measured.
    A retrieval or external-lora plan for Qwen4 and GLM-5.3-Flash lists the external-lora steps either way (after the
    retrieval ones, each step marked with its "method"), so you can see that path before choosing it; external-lora
    keeps retrieval as it is and adds a LoRA trained outside Periscope (see the module docstring). `base_hf`: the Hugging
    Face id or folder of the 16-bit checkpoint the LoRA is trained on (lora_recipe's base_hf; GLM defaults to
    zai-org/GLM-5.3-Flash, Qwen4 needs it for the 16-bit route). `lora_route`: lora_recipe's route (auto, gguf,
    lora16, merge for Qwen4; cloud for GLM); ValueError for a route that doesn't fit the model.

    Privacy: when a pack comes from personal copies of books, a step that would send its facts off your machines
    (build-tests to a hosted teacher, scoring or `lora eval` against a hosted model server, a cloud training step)
    carries a "warning", repeated in `warnings`; a `lora eval` step that would is also blocked, since `lora eval`
    refuses it without --allow-hosted (never printed for you). Commands carry --packs and --data when those folders
    aren't the command line's defaults, so every command runs as printed, except a step marked "template" (see the
    module docstring).

    Returns {format, name, slug, folder, created, model (inspect_model), base, packs ([{key, id, name, version,
    license, personal_copy, counts}]), method ('compile' | 'local-lora' | 'retrieval' | 'external-lora'), methods (the
    model's), recommended (`recommend`: {method, why, numbers, others: [{method, when}]}), local (for a model read from its
    file: `local_estimate`'s time and disk, and "judge"; else None), why, cfg, full_copy, register, target ({url, model} as given),
    steps ([{id, what, why, command, route, needs, can_run_now,
    blocked_by, method, then?, warning?, optional?, alternative_to?, template?, fill_in?}] in order), missing ([{pack,
    what, fix, blocking}]), warnings, teacher (per pack that needs one: url, model, reachable, checked, error, local,
    vision, warning, override), outputs (what a build will write), ready, private, books, cli_flags ({packs, data}:
    the location flags the commands carry, "" when default), external_lora (for Qwen4 and GLM: {model, family,
    route, fallback_route, route_why, base_gguf, base_gguf_shown (as the Spark's commands carry it), base_hf,
    base_hf_default, lora_slug, lora_dir, recorded, written (its recipe folder is there, for this route), commands
    (that recipe's own), train_where, serve_where, eval, eval_url, eval_model, warnings, verified}; else None),
    summary (a few lines)}."""
    from . import jobs
    store = _store(store)
    cfg = _check_cfg(cfg)
    given_url = (_opt_text(target_url, "The target URL") or "").rstrip("/") or None
    clean_url = _without_credentials(given_url)
    target = {"url": clean_url, "model": _opt_text(target_model, "The target model")}
    info = inspect_model(model_path, memory=memory, cache_dir=data)
    if not info["methods"]:
        raise VariantError(f"There is no variant to make of {info['name']}: {info['supported']['reason']}")
    pack_objs = _resolve_packs(store, packs)
    entries = [_pack_entry(p) for p in pack_objs]
    auto = info["methods"][0]
    judge = _check_judge(judge)
    method = _check_method(method, info) or auto
    base_hf = _opt_text(base_hf, "The base checkpoint (base_hf)")
    lora_route = _opt_text(lora_route, "The LoRA route (lora_route)")
    name = (_check_name(name) if name is not None else "") or default_name(info, pack_objs)
    root = variants_root(store)
    slug = _slug_for(root, name)
    folder = root / slug
    held = _peek_recipe(folder)
    clash = (f"the folder {folder.name}/ already holds another variant, {held.get('name')!r}: choose another name, "
             f"or build with --replace (\"replace\": true) to take its folder over"
             if held is not None and held.get("name") != name else None)
    ollama = ollama_program() is not None
    register_asked, full_copy = bool(register), bool(full_copy) and method == LOCAL
    register = ollama if register is None else bool(register)
    data_dir = Path(data).expanduser() if data else jobs.data_dir()
    where = _where(store, data_dir)
    path, slugs = info["path"], [e["key"] for e in entries]
    steps, missing, warnings = [], [], []
    if clean_url != given_url:
        warnings.append(f"The target URL held a user name and password (user:password@) or a ?query: they were left "
                        f"out, so they never land in the recipe, its notes, a LoRA recipe folder you copy elsewhere or "
                        f"a printed command; every step uses {clean_url}. If that server needs a key, give it when you "
                        f"run a step, from an environment variable (score --target-key-env VAR, lora eval "
                        f"--api-key-env VAR), so it is never written down.")

    steps.append(_step("inspect", f"Check which exact model {Path(path).name} is (its fingerprint)",
                       "The recipe keeps the fingerprint, so a rebuild can tell whether a new file is the same "
                       "checkpoint, another quantization of it, or a different model.",
                       f"{PROG} fingerprint {_q(path)}", {"method": "GET", "path": "/fingerprint", "query": {"path": path}},
                       {}, True))

    # --- what each pack still needs
    needing_teacher = {e["key"] for e in entries if not e["counts"]["probes"]}
    teachers = _teacher_check(pack_objs, needing_teacher, teacher, check, jobs.engine_settings(data_dir),
                              where["data_differs"], {})
    for pack, e in zip(pack_objs, entries):
        c, key = e["counts"], e["key"]
        has_content = c["facts"] or c["behaviours"]
        if not has_content:
            if c["proposed_facts"]:
                ids = [f["id"] for f in pack.all_facts() if f.get("status") == "proposed"]
                steps.append(_step(f"confirm-{key}", f"Read the {c['proposed_facts']} facts proposed for {e['name']} and "
                                   f"confirm the right ones", "Only confirmed facts are trained, tested or served; a "
                                   "teacher's proposals wait for you.", _cmd(PROG, where, "facts", _q(key), "--status proposed"),
                                   {"method": "POST", "path": f"/packs/{key}/facts/confirm", "body": {"ids": ids}},
                                   {"you": True}, True, then=_cmd(PROG, where, "confirm", _q(key), "ID [ID ...]")))
                missing.append({"pack": key, "what": f"{e['name']} has no confirmed facts or behaviours yet "
                                f"({c['proposed_facts']} proposed facts wait for you)", "fix": f"confirm-{key}",
                                "blocking": True})
            else:
                example = _cmd(PROG, where, "add-fact", _q(key), '"<one fact, in a sentence>"')
                # No runnable command: only you know what the pack should teach (a placeholder run as printed would
                # add a junk fact). The route is a template for the app's form.
                steps.append(_step(f"add-{key}", f"Give {e['name']} something to teach",
                                   "An empty pack has nothing to train, test or serve. Add facts you know (e.g. "
                                   f"{example}), mark good answers in Vision (Teach This Answer), or read a book or "
                                   "PDF into it.", None,
                                   {"method": "POST", "path": f"/packs/{key}/facts", "body": {"statement": ""}},
                                   {"you": True}, True))
                missing.append({"pack": key, "what": f"{e['name']} is empty (no facts or behaviours)",
                                "fix": f"add-{key}", "blocking": True})
        elif c["proposed_facts"]:
            warnings.append(f"{e['name']} has {c['proposed_facts']} proposed facts that aren't used until you confirm "
                            f"them ({_cmd(PROG, where, 'facts', _q(key), '--status proposed')}).")
        if not c["probes"]:
            t = teachers.get(key) or {}
            blocked = []
            if not c["facts"]:
                blocked.append("no confirmed facts to write questions from (confirm some, or write "
                               "tests/probes.jsonl yourself)")
            if t.get("reachable") is False:
                blocked.append(t.get("error") or "the teacher isn't answering")
            elif t.get("reachable") is None:
                blocked.append("the teacher wasn't checked")
            override = t.get("override")
            step = _step(f"build-tests-{key}", f"Write held-out test questions for {e['name']}",
                         "A variant is only kept if a scorecard says it helped, and a scorecard needs questions "
                         "the model never trained on. The teacher writes them from the confirmed facts and holds "
                         "about a tenth of the facts out of training as controls.",
                         _cmd(PROG, where, "build-tests", _q(key), _teacher_flags(override)),
                         {"method": "POST", "path": f"/packs/{key}/tests",
                          "body": {"teacher": dict(override)} if override else {}},
                         {"teacher": True}, not blocked, blocked)
            warn = _private_teacher_warning(e, t) if e["personal_copy"] else None
            if warn:
                step["warning"] = warn
                warnings.append(warn)
            steps.append(step)
            missing.append({"pack": key, "what": f"{e['name']} has no tests yet", "fix": f"build-tests-{key}",
                            "blocking": method in TRAINED_HERE})
            if t.get("reachable") is False:
                missing.append({"pack": key, "what": f"no teacher answering for {e['name']}: {t.get('error')}",
                                "fix": None, "blocking": method in TRAINED_HERE})
    personal = [e for e in entries if e["personal_copy"]]
    if personal:
        books = [b for e in personal for b in e["books"]]
        warnings.insert(0, "Built from personal copies of books (packs: " + ", ".join(e["name"] for e in personal)
                        + (f"; books: {', '.join(books)}" if books else "") + "): keep this variant and its files "
                        "private; don't upload, share or publish them.")
    if clash:
        missing.append({"pack": None, "what": clash, "fix": None, "blocking": True})

    for s in steps:
        s.setdefault("method", None)        # what every method needs (the fingerprint, the packs' own fixes)
    ext = None
    if EXTERNAL in info["methods"]:
        ext = _external_section(info, pack_objs, store, slug, name, held, target, base_hf, lora_route,
                                model_path=model_path)
        warnings += [w for w in ext["warnings"] if w not in warnings]
    elif base_hf or lora_route:
        warnings.append(f"--base-hf and --lora-route are for a LoRA trained outside Periscope (Qwen4, GLM-5.3-Flash "
                        f"only): {info['name']} has no external-lora path, so they were ignored.")

    # --- the method's own steps and outputs
    q_name = _q(name)
    build_parts = ["build", "--model", _q(path), "--name", q_name, *[_q(s) for s in slugs]]
    if method == "retrieval" and auto != "retrieval":
        build_parts += ["--method", "retrieval"]        # the build would compile otherwise
    build_body = {"model": path, "name": name, "packs": slugs, "cfg": cfg, "register": register,
                  "method": method if method in TRAINED_HERE else "retrieval"}
    local = None
    if LOCAL in info["methods"]:
        about_godot = any("godot" in f"{e['key']} {e['name']}".lower() for e in entries)
        if about_godot and judge["godot_tasks"] and not _godot_there():
            about_godot = False
            if method == LOCAL:
                warnings.append(f"Godot 4 isn't installed here, so only the held-out questions decide whether the adapter is "
                                f"kept. To have it write Godot scripts that Godot itself judges, run `{PROG} godot install` "
                                f"first.")
        examples = sum(e["counts"]["examples"] for e in entries)
        local = local_estimate(info, examples=examples, probes=sum(e["counts"]["probes"] for e in entries),
                               tokens=sum(e["counts"]["tokens"] for e in entries) // max(1, examples), godot=about_godot,
                               cfg=cfg, judge=judge, folder=data_dir, engine=_open_in(engine, path))
        local["judge"] = judge
    tail = [_cfg_flags(cfg)]
    if target["url"]:
        tail += ["--target-url", _q(target["url"])]
        build_body["target_url"] = target["url"]
    if target["model"]:
        tail += ["--target-model", _q(target["model"])]
        build_body["target_model"] = target["model"]
    tail.append(where["data"])
    tests_missing = [e["key"] for e in entries if not e["counts"]["probes"]]
    empty = [e["key"] for e in entries if not (e["counts"]["facts"] or e["counts"]["behaviours"])]
    if method in TRAINED_HERE:
        blocked = [f"{', '.join(tests_missing)}: no tests yet" if tests_missing else "",
                   f"{', '.join(empty)}: nothing to train" if empty else ""]
        if sum(e["counts"]["examples"] for e in entries) == 0 and not empty:
            blocked.append("no training examples in any pack")
    if method == LOCAL:
        if full_copy:
            build_parts.append("--full-copy")
            build_body["full_copy"] = True
            if register:
                problem = ("Ollama isn't installed (or not on PATH), so the full copy can't be registered with it: install Ollama, or "
                           "plan and build with --no-register (register=False)" if not ollama else ollama_name_problem(name))
                if problem:
                    missing.append({"pack": None, "what": problem, "fix": None, "blocking": True})
                    blocked.append(problem)
            else:
                build_parts.append("--no-register")
        else:
            if register_asked:
                warnings.append("Ollama isn't used for this variant: it is an adapter next to the model file you have, and "
                                "llama-server loads the two together. (--full-copy also writes the whole model with the adapter "
                                "built in, which Ollama can run.)")
            register = False
        steps += _local_steps(info, local, entries, where, name, path, tail, build_parts, build_body, clash, blocked,
                              folder, full_copy)
        disk = local["disk"]
        need = 4 * disk["adapter"] + (1.05 * disk["full"] if full_copy else 0)
        if disk["free"] is not None and disk["free"] < need:
            text = (f"only {_gb(disk['free'])} are free where {data_dir} is; the adapter and its working copies"
                    + (" and the full copy of the model" if full_copy else "") + f" need about {_gb(need)}")
            missing.append({"pack": None, "what": text, "fix": None, "blocking": True})
        from ..big.adapter import slug as adapter_slug
        adapter = _exports(data_dir, info) / adapter_slug(name)
        gguf = str(adapter / f"{adapter.name}.gguf") if full_copy else None
        adapter = adapter / f"{adapter.name}.lora.gguf"
        serve = serve_command(gguf or path, name, info.get("context_length"), adapter=None if gguf else adapter)
        steps.append(_step("try", f"Try {name}", "Ask it the questions that went wrong before; the scorecard is in the "
                           "variant's combined pack. Keep “Use my knowledge packs in chats” on in Vision as well: the "
                           "adapter carries style and habits, the packs in front of the model carry exact facts.", serve,
                           None, {"server": True}, False, ["build the variant first"]))
        outputs = {"gguf": gguf, "adapter": str(adapter), "ollama": name if register else None,
                   "modelfile": str(folder / MODELFILE) if gguf else None, "llama_server": str(folder / SERVE_FILE), "llama_server_command": serve,
                   "note": None, "recipe": str(folder / RECIPE_FILE),
                   "exact_paths": "the build reports the exact path of the adapter (Periscope's engine picks the folder)"}
        for s in steps:
            s.setdefault("method", LOCAL)
    elif method == "compile":
        if register and not ollama:
            text = ("Ollama isn't installed (or not on PATH), so the variant can't be registered with it: install "
                    "Ollama, or plan and build with --no-register (register=False) to write just the GGUF")
            missing.append({"pack": None, "what": text, "fix": None, "blocking": True})
            blocked.append(text)
        problem = ollama_name_problem(name) if register else None
        if problem:
            missing.append({"pack": None, "what": problem, "fix": None, "blocking": True})
            blocked.append(problem)
        blocked.append(clash or "")
        if not register:
            build_parts.append("--no-register")
            if not ollama:
                warnings.append("Ollama isn't installed (or not on PATH), so the build writes the GGUF only; "
                                "llama-server can run it, and `ollama create` can import it later.")
        build_cmd = _cmd(VARIANT_PROG, where, *build_parts, *tail)
        steps.append(_step("build", f"Compile {len(entries)} pack{'s' if len(entries) != 1 else ''} into "
                           f"{info['name']} as one strand, score it against the base, and keep it only if it helped",
                           "One strand fitted from the untouched base on every pack together: packs compiled one "
                           "after another would stack deltas each fitted without the others, which nothing tested. "
                           "The scorecard (closed-book and with the facts in front of it, base against compiled) "
                           "decides whether it is merged and exported, not the training loss.",
                           build_cmd, {"method": "POST", "path": "/variants/build", "body": build_body},
                           {"model_loaded": True, "tests": True}, not any(blocked), blocked))
        gguf = _exports(data_dir, info) / f"{engine_slug(name)}.gguf"
        serve = serve_command(gguf, name, info.get("context_length"))
        steps.append(_step("try", f"Try {name}", "Ask it the questions that went wrong before; the scorecard is in "
                           "the variant's combined pack.", f"ollama run {q_name}" if register else serve,
                           None, {"server": not register}, False, ["build the variant first"]))
        outputs = {"gguf": str(gguf), "ollama": name if register else None, "modelfile": str(folder / MODELFILE),
                   "llama_server": str(folder / SERVE_FILE), "llama_server_command": serve, "note": None,
                   "recipe": str(folder / RECIPE_FILE),
                   "exact_paths": "the build reports the exact GGUF path (Periscope's engine picks the folder)"}
        for s in steps:
            s.setdefault("method", "compile")
    else:
        build_cmd = _cmd(VARIANT_PROG, where, *build_parts, *tail)
        url = target["url"] or DEFAULT_TARGET_URL
        served_as = target["model"] or info["name"]
        reach = jobs.why_unreachable(url, timeout=CHECK_TIMEOUT) if check else None
        steps.append(_step("serve", f"Serve {info['name']} as you do now: {info['serve']}",
                           "Retrieval works on the model as it is: nothing is trained, so it runs wherever it runs today.",
                           info.get("serve_command"), None, {"server": True, "you": True}, True))
        steps.append(_step("vision", "Keep “Use my knowledge packs in chats” on in Vision ▸ Settings ▸ General",
                           "Vision puts the confirmed facts that match each message in front of the model, for any "
                           "model, from the next message on.", None, None, {"you": True}, True))
        pv = _privacy(url, served_as)
        target_warning = None
        if personal and not pv["local"]:
            names = ", ".join(e["name"] for e in personal)
            target_warning = (f"Scoring sends the packs' facts (the retrieval condition puts them in the prompt) and "
                              f"their test questions to {served_as} at {url}, outside your machines ({_off_machine(pv)}"
                              f"). {names} {'comes' if len(personal) == 1 else 'come'} from your personal copies: "
                              f"serve the model on your own machines (llama-server here or on the Spark) and score it "
                              f"there.")
        elif personal and pv.get("warning"):
            target_warning = (f"Scoring sends the packs' facts and test questions to Vision's local server, which "
                              f"passes them to whichever route {served_as!r} names: make that a local model.")
        if target_warning:
            warnings.append(target_warning)
        for e in entries:
            key = e["key"]
            blocked = [] if e["counts"]["probes"] else ["no tests yet"]
            if not check:
                blocked.append(f"whether anything answers at {url} wasn't checked")
            elif reach:
                blocked.append(f"nothing answers at {url} ({reach}): start the model's server first")
            step = _step(f"score-{key}", f"Score {served_as} on {e['name']}, closed-book and with retrieval",
                         "The gap between the two is what the pack's facts buy this model; rerun it after you "
                         "add facts or change models.",
                         _cmd(PROG, where, "score", _q(key), "--target-url", _q(url), "--model", _q(served_as),
                              "--fingerprint", _q(path)),
                         {"method": "POST", "path": f"/packs/{key}/score",
                          "body": {"target": {"base_url": url, "model": served_as},
                                   "conditions": ["closed", "retrieval"], "fingerprint": path}},
                         {"tests": True, "server": True}, not blocked, blocked)
            if target_warning and e["personal_copy"]:
                step["warning"] = target_warning
            steps.append(step)
        steps.append(_step("record", f"Record the variant {name} (its recipe and a how-to-use note)"
                           + (" with nothing trained" if ext else ""),
                           "So you can see what it is made of, and rebuild it onto a model Periscope can train later.",
                           build_cmd, {"method": "POST", "path": "/variants/build", "body": build_body}, {},
                           not clash, [clash]))
        for s in steps:
            s.setdefault("method", "retrieval")
        outputs = {"gguf": None, "ollama": None, "modelfile": None, "llama_server": None,
                   "llama_server_command": info.get("serve_command"), "note": str(folder / NOTE_FILE),
                   "recipe": str(folder / RECIPE_FILE)}
        if ext:
            more, warned = _external_steps(ext, entries, where, folder, slug, name, path, target, clash,
                                           reach if ext["eval_url"] == url else None, check,
                                           commands=ext["commands"], written=ext["written"])
            steps += more
            warnings += [w for w in warned if w not in warnings]
            if method == EXTERNAL:
                outputs["lora_recipe"] = ext["lora_dir"]
                if not sum(e["counts"]["examples"] for e in entries) and not empty:
                    missing.append({"pack": None, "what": "no training examples in any pack: a LoRA has nothing to "
                                    "learn (confirm facts or add behaviours)", "fix": None, "blocking": True})

    p = {"format": PLAN_FORMAT, "name": name, "slug": slug, "folder": str(folder), "created": now_iso(),
         "model": info, "base": _base_of(info), "packs": entries, "method": method, "methods": list(info["methods"]),
         "recommended": recommend(info, local), "local": local,
         "why": None if method in TRAINED_HERE else (info["supported"]["reason"] or
                                                     f"you chose {method} (method '{method}'): Periscope could train "
                                                     f"this model here ({auto})"),
         "cfg": cfg, "judge": judge if method == LOCAL else None, "full_copy": full_copy, "register": register,
         "target": target, "steps": steps, "missing": missing, "warnings": warnings, "teacher": teachers,
         "outputs": outputs, "ready": not any(m["blocking"] for m in missing), "private": bool(personal),
         "books": [b for e in personal for b in e["books"]],
         "cli_flags": {"packs": where["packs"], "data": where["data"]}, "external_lora": ext}
    p["summary"] = _summary(p)
    return p


def _model_words(m: dict) -> str:
    bits = [m.get("family") or m.get("arch") or "unknown family"]
    if m.get("params"):
        bits.append(f"{_human(m['params'])} parameters" + (f", {_human(m['active_params'])} active"
                                                           if m.get("active_params") else ""))
    if m.get("params_note"):
        head, _, more = m["params_note"].partition(": ")
        bits.append(more if head == "counted from the file" else f"parameters {head}")
    if m.get("quant"):
        bits.append(str(m["quant"]))
    return ", ".join(bits)


def _summary(p: dict) -> str:
    """A plan in five to seven lines a person can read."""
    m = p["model"]
    packs = ", ".join(f"{e['name']} v{e['version']}" for e in p["packs"])
    lines = [f"Variant “{p['name']}”: {m['name']} ({_model_words(m)}) + {len(p['packs'])} "
             f"pack{'s' if len(p['packs']) != 1 else ''}: {packs}."]
    if p["method"] == "compile":
        lines.append("Method: compile. Periscope can open this model, so the packs are trained in together as one "
                     "strand from the untouched base, scored against the base, and kept only if the scorecard says it "
                     "helped.")
    elif p["method"] == LOCAL:
        g = p["local"]["parts"]["godot"]["tasks"]
        lines.append("Method: local-lora. Periscope opens the file and trains an adapter on the packs together, on this "
                     "computer; base and trained are tested on held-out questions" + (" and Godot tasks" if g else "")
                     + ", and the adapter is written for llama.cpp only if that says KEEP.")
        lines.append(p["local"]["text"])
        d = p["local"]["disk"]
        lines.append(f"Disk: at most {_gb(d['adapter'])} for the adapter; the {_gb(m['size'])} model file is used as it is"
                     + (" and written once more with the adapter built in" if p.get("full_copy") else "")
                     + (f" ({_gb(d['free'])} free)." if d["free"] is not None else "."))
        lines.append(f"Recommended: {p['recommended']['method']}. {p['recommended']['why']}")
        lines += [f"Or {x['method']}: {x['when'][0].lower()}{x['when'][1:]}" for x in p["recommended"]["others"]]
    else:
        why = (p.get("why") or "").split(". ")[0].rstrip(".")
        ext = p.get("external_lora")
        if p["method"] == EXTERNAL:
            lines.append(f"Method: external-lora ({why}), with retrieval as it is now: Vision serves the packs' facts "
                         f"in every chat, and a LoRA of your own is trained outside Periscope.")
        else:
            lines.append(f"Method: retrieval ({why}). Vision serves the packs' facts in every chat; Periscope scores "
                         f"closed-book against retrieval so you know the gap.")
        if ext:
            if LOCAL in p["methods"]:
                lines.append(f"Or train an adapter here (--method {LOCAL}). {p['local']['text']}")
            lead = ("Where it runs" if p["method"] == EXTERNAL else
                    "Or a LoRA trained on another machine (--method external-lora)")
            lines.append(f"{lead}: Periscope (here) exports the packs and writes the recipe; training runs "
                         f"{ext['train_where']}; then {ext['serve_where']}; {ext['eval']}. {ext['verified']}")
    blocking = [x["what"] for x in p["missing"] if x["blocking"]]
    lines.append(("Missing: " + "; ".join(blocking) + ".") if blocking else "Ready: nothing is missing.")
    # The first step that can run now: its command, or (a step only you can do, such as adding facts) what to do.
    # An optional or alternative step is never "next"; with method external-lora, the LoRA path comes first.
    ordered = p["steps"]
    if p["method"] == EXTERNAL:
        ordered = [s for s in p["steps"] if s.get("method") in (None, EXTERNAL)]
    ordered = [s for s in ordered if not s.get("optional") and not s.get("alternative_to")]
    nxt = next((s for s in ordered if s["id"] != "inspect" and s["can_run_now"]), None)
    if nxt:
        lines.append(f"Next: {nxt.get('command') or nxt['what']}"
                     + (" (it sends private facts off your machines: see the warnings)" if nxt.get("warning") else ""))
    else:
        stuck = next((s for s in ordered if s["id"] != "inspect" and not s["can_run_now"]), None)
        lines.append(f"Next: {stuck['what']} (blocked: {'; '.join(stuck['blocked_by'])})" if stuck else
                     "Next: nothing to do.")
    o = p["outputs"]
    if p["method"] == "compile":
        lines.append(f"You'll get: a new GGUF ({o['gguf']})" + (f", registered in Ollama as {o['ollama']}" if o["ollama"]
                                                               else "") +
                     f", plus a Modelfile and a llama-server command in {p['folder']}.")
    elif p["method"] == LOCAL:
        lines.append(f"You'll get: an adapter ({o['adapter']})" + (f", the whole model with it built in ({o['gguf']})" + (
                         f", registered in Ollama as {o['ollama']}," if o["ollama"] else "") if o["gguf"] else "")
                     + f" and a llama-server command in {p['folder']}; the model file stays as it is.")
    elif p["method"] == EXTERNAL:
        lines.append(f"You'll get: a recipe and a how-to-use note in {p['folder']}, and a LoRA recipe folder to train "
                     f"from ({o.get('lora_recipe')}); no new weights here.")
    else:
        lines.append(f"You'll get: a recipe and a how-to-use note in {p['folder']}; no new weights (nothing is trained).")
    if p.get("private"):
        lines.append("Private: built from personal copies of books, so keep this model and its files to yourself.")
    return "\n".join(lines)


# ====================================================================================================== the combined pack


def assemble(folder: Path, packs: list[Pack], name: str) -> tuple[Pack, dict]:
    """Merge `packs` into one pack folder at <folder>/combined/ (what a compile build trains and scores), and return it
    with a report of what went in, what was left out and why, and what was renamed.

    In: confirmed, current facts; confirmed behaviours; usage items about those facts; every probe and regression
    item; the controls each pack holds out of training. Fact, behaviour and probe ids that clash between packs are
    renamed "<id>~<pack slug>" (the pack's references to them follow), and listed. Out: proposed, rejected and
    superseded facts, unconfirmed behaviours, usage items about facts that aren't in, and the packs' source pages
    (the compile trains on facts, behaviours and training text only). Its pack.json keeps its id and strand across
    rebuilds; "license" is personal-copy if any pack is."""
    from . import compile_lora as cl
    from .tests_build import pack_controls
    cdir = folder / COMBINED_DIR
    cdir.mkdir(parents=True, exist_ok=True)
    try:
        old = json.loads((cdir / "pack.json").read_text(encoding="utf-8"))
        old = old if isinstance(old, dict) and str(old.get("format", "")).startswith("knowledge-pack/") else {}
    except (OSError, ValueError):
        old = {}
    facts, behaviours, usage, probes, regression, controls = [], [], [], [], [], set()
    fact_ids, beh_ids, probe_ids, reg_ids = set(), set(), set(), set()
    renamed = {"facts": [], "behaviours": [], "probes": []}
    dropped: list[dict] = []
    per_pack = []

    def drop(pack, what, why, n):
        if n:
            dropped.append({"pack": pack.slug, "what": what, "why": why, "count": n})

    for pack in packs:
        allf = pack.all_facts()
        current = pack.facts()
        current_ids = {f["id"] for f in current}
        fmap = {}
        for f in current:
            fid = f["id"]
            if fid in fact_ids:
                fmap[fid] = f"{fid}~{pack.slug}"
                renamed["facts"].append({"pack": pack.slug, "from": fid, "to": fmap[fid]})
            nf = {**f, "id": fmap.get(fid, fid), "supersedes": [fmap.get(s, s) for s in f.get("supersedes") or []],
                  "from_pack": pack.slug}
            fact_ids.add(nf["id"])
            facts.append(nf)
        drop(pack, "proposed facts", "not confirmed: only confirmed facts are trained or tested",
             sum(1 for f in allf if f.get("status") == "proposed"))
        drop(pack, "rejected facts", "rejected", sum(1 for f in allf if f.get("status") == "rejected"))
        drop(pack, "superseded or out-of-date facts", "confirmed, but superseded by a newer fact or outside its valid "
             "dates", sum(1 for f in allf if f.get("status") == "confirmed" and f.get("id") not in current_ids))
        allb = pack.all_behaviours()
        for b in pack.behaviours():
            bid = b.get("id")
            nb = dict(b)
            if bid in beh_ids:
                nb["id"] = f"{bid}~{pack.slug}"
                renamed["behaviours"].append({"pack": pack.slug, "from": bid, "to": nb["id"]})
            beh_ids.add(nb["id"])
            nb["from_pack"] = pack.slug
            behaviours.append(nb)
        drop(pack, "behaviours", "not confirmed", sum(1 for b in allb if b.get("status") != "confirmed"))
        pack_usage = pack.usage()
        kept_usage = [u for u in pack_usage if u.get("fact_id") in current_ids]
        usage += [{**u, "fact_id": fmap.get(u["fact_id"], u["fact_id"])} for u in kept_usage]
        drop(pack, "training items", "about no fact, or a fact that isn't confirmed and current",
             len(pack_usage) - len(kept_usage))
        for pr in pack.probes():
            np_ = dict(pr)
            if pr.get("fact_id") in fmap:
                np_["fact_id"] = fmap[pr["fact_id"]]
            if isinstance(pr.get("fact_ids"), list):
                np_["fact_ids"] = [fmap.get(x, x) for x in pr["fact_ids"]]
            pid = pr.get("id")
            if pid in probe_ids:
                np_["id"] = f"{pid}~{pack.slug}"
                renamed["probes"].append({"pack": pack.slug, "from": pid, "to": np_["id"]})
            probe_ids.add(np_.get("id"))
            np_["from_pack"] = pack.slug
            probes.append(np_)
        for r in pack.regression():
            if r.get("id") not in reg_ids:          # the built-in regression set is the same in every pack
                reg_ids.add(r.get("id"))
                regression.append(r)
        controls |= {fmap.get(c, c) for c in pack_controls(pack)}
        examples, counts = cl.examples_from_pack(pack)
        per_pack.append({"key": pack.slug, "id": pack.id, "version": pack.version, "facts": len(current),
                         "behaviours": len(pack.behaviours()), "usage": len(kept_usage), "probes": len(pack.probes()),
                         "controls": int(counts.get("controls_held_out", 0)), "examples": len(examples)})
        if pack.sources():
            drop(pack, "source documents", "not copied: the compile trains on facts, behaviours and training text "
                 "only, and the pages stay in the pack", len(pack.sources()))

    personal = [p for p in packs if holds_personal_copies(p)]
    copies = []
    for p in personal:
        copies += [c for c in p.meta.get("personal_copies") or [] if isinstance(c, dict) and c not in copies]
    content = {"facts": facts, "behaviours": behaviours, "usage": usage, "probes": probes,
               "controls": sorted(controls)}
    digest = hashlib.sha256(json.dumps(content, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    meta = {**{k: v for k, v in old.items() if k in ("id", "created", "version", "history", "strand_id")},
            "format": PACK_FORMAT, "slug": f"{slugify(name)}-combined", "name": f"{name} (combined packs)",
            "description": "The packs of the variant " + name + ", merged for compiling and scoring: " +
                           ", ".join(f"{p.slug} v{p.version}" for p in packs) + ". Rewritten on every build.",
            "languages": ["en"], "license": PERSONAL_COPY if personal else "private",
            "contains_personal_copies": bool(personal), "personal_copies": copies,
            "controls": {"fact_ids": sorted(controls), "from": "the source packs"},
            "variant": slugify(name), "source_packs": [{"key": p.slug, "id": p.id, "version": p.version} for p in packs],
            "content_digest": digest}
    meta.setdefault("id", "variant-" + hashlib.sha1(str(folder.resolve()).encode()).hexdigest()[:10])
    meta.setdefault("created", now_iso())
    meta.setdefault("version", 1)
    meta.setdefault("history", [])
    meta["updated"] = now_iso()
    _atomic_write(cdir / "pack.json", json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    combined = Pack(cdir)
    combined._write_jsonl("facts.jsonl", facts)
    combined._write_jsonl("behaviours.jsonl", behaviours)
    combined._write_jsonl("usage/train.jsonl", usage)
    combined._write_jsonl("tests/probes.jsonl", probes)
    combined._write_jsonl("tests/regression.jsonl", regression)
    combined.touch("variant", "assembled from " + ", ".join(f"{p.slug} v{p.version}" for p in packs))
    total, _ = cl.examples_from_pack(combined)
    report = {"path": str(cdir), "digest": digest, "packs": per_pack, "examples": len(total), "facts": len(facts),
              "behaviours": len(behaviours), "usage": len(usage), "probes": len(probes), "controls": len(controls),
              "renamed": renamed, "dropped": dropped, "notes": []}
    if len(total) != sum(x["examples"] for x in per_pack):
        report["notes"].append(f"the combined pack gives {len(total)} training examples where the packs on their own "
                               f"give {sum(x['examples'] for x in per_pack)} (a fact in one pack supersedes or shares "
                               f"an id with one in another)")
    return combined, report


# ====================================================================================================== the engine


def _ensure_loaded(E, path: str, say, timeout: float = LOAD_TIMEOUT) -> bool:
    """Make sure engine `E` has the model file at `path` loaded (loading it, and waiting, if not). True if it loaded."""
    want = os.path.realpath(path)

    def wait():
        t0 = time.time()
        while E.status.get("state") == "loading":
            if time.time() - t0 > timeout:
                raise TimeoutError(f"{Path(path).name} was still loading after {timeout:.0f}s")
            time.sleep(0.05)
    wait()
    if E.model is not None and os.path.realpath((E.model_info or {}).get("path") or "") == want:
        return False
    before = E.model_name
    say(f"loading {Path(path).name}" + (f" (in place of {before})" if before else ""))
    E.load(Path(path).stem, path, turn=True)
    wait()
    if E.status.get("state") != "ready":
        raise VariantError(f"Couldn't load {Path(path).name}: {E.status.get('msg')}")
    say(E.status.get("msg") or f"{Path(path).name} loaded")
    return True


def _set_aside(E, folder: Path, say) -> dict:
    """Take the weight edits and live strand off the loaded model, so a compile starts from the pristine base. The
    edits are copied to <folder>/edits-set-aside.json until `_put_back` restores them."""
    from .. import strands as st
    edits = [e for e in (E.project or {}).get("edits") or [] if isinstance(e, dict)]
    state = {"edits": edits, "live": getattr(E, "strand_live", None), "backup": None}
    if edits:
        backup = folder / BACKUP_FILE
        _atomic_write(backup, json.dumps({"model": E.model_name, "at": now_iso(), "edits": edits}, indent=1,
                                         default=str))
        state["backup"] = str(backup)
        say(f"set aside {len(edits)} weight edit(s) active on {E.model_name}, so the variant is fitted on the untouched "
            f"base (they are put back afterwards; a copy is in {backup.name})")
        E.project["edits"] = []
        E.reapply_edits({e["tensor"] for e in edits if e.get("tensor")})
    if E.model is not None and st.live(E.model):
        with E.gpu:
            st.detach(E.model)
    E.strand_live = None
    return state


def _put_back(E, state: dict, strand_id: str | None, say) -> dict:
    """Undo `_set_aside` and the build's own merge: the loaded model ends as it was before the build. Edits that merged
    this variant's own strand (left by an earlier build that stopped half-way) are dropped, not restored."""
    from .. import strands as st
    from ..strand_jobs import apply
    now = [e for e in (E.project or {}).get("edits") or [] if isinstance(e, dict)]
    keep = [e for e in state["edits"] if not (strand_id and e.get("op") == "strand" and e.get("strand") == strand_id)]
    out = {"restored_edits": len(keep), "dropped_own_merges": len(state["edits"]) - len(keep),
           "removed_build_merge": len(now), "live_strand": None}
    if E.model is not None and st.live(E.model):
        with E.gpu:
            st.detach(E.model)
    E.strand_live = None
    E.project["edits"] = keep
    names = {e["tensor"] for e in now + state["edits"] if e.get("tensor")}
    if names:
        E.reapply_edits(names)
        E.save_project()
    if out["dropped_own_merges"]:
        say(f"dropped {out['dropped_own_merges']} edit(s) merging this variant's own strand, left by an earlier build "
            f"that stopped half-way")
    if keep:
        say(f"put back the {len(keep)} weight edit(s) set aside before the build")
    live = state.get("live")
    if live and live.get("id") != strand_id:
        try:
            apply(E, live["id"], "live", float(live.get("k", 1.0)))
            out["live_strand"] = live["id"]
        except Exception as e:  # noqa: BLE001 — the build itself succeeded; say what couldn't be restored
            say(f"couldn't put strand {live.get('id')} back live: {e}")
    if state.get("backup"):
        Path(state["backup"]).unlink(missing_ok=True)
    return out


def serve_command(gguf, name: str, context_length: int | None = None, adapter=None) -> str:
    """The llama-server command line for a GGUF (its own chat template, via --jinja), with an `adapter` on if given."""
    ctx = min(int(context_length), SERVE_CONTEXT) if context_length else SERVE_CONTEXT
    lora = f" --lora {_q(adapter)}" if adapter else ""
    return (f"llama-server -m {_q(gguf)}{lora} --jinja --alias {_q(name)} -c {ctx} --host 127.0.0.1 --port {SERVE_PORT}")


def modelfile_text(gguf: str, base_info: dict | None, chat_template: bool, header: list[str]) -> str:
    """An Ollama Modelfile for the exported GGUF: FROM it, plus the base model's chat handling when it is known (the
    same lines gguf_io.ollama_create writes: RENDERER/PARSER, else TEMPLATE, then SYSTEM and PARAMETERs).

    Each `header` item becomes one comment line (`_one_line`: a newline in a book title can't start a directive).
    ValueError if `gguf` holds a line break (no Modelfile can name such a path)."""
    if _CONTROL.search(str(gguf)):
        raise ValueError(f"The GGUF path {str(gguf)!r} holds a line break or control character; a Modelfile can't "
                         f"name it. Move the file to a plain path.")
    info = base_info or {}
    lines = [f"# {_one_line(h)}" for h in header if _one_line(h)]
    renderer, parser, template = info.get("renderer"), info.get("parser"), info.get("template")
    if not renderer and not template:
        lines.append("# Chat template: the GGUF carries the base model's tokenizer.chat_template, which Ollama reads "
                     "when it imports the file." if chat_template else
                     "# No chat template is known for the base model: Ollama will use its default. If answers look "
                     "garbled, copy the TEMPLATE block from `ollama show <base model> --modelfile`.")
    lines.append(f"FROM {gguf}")
    if renderer:
        lines.append(f"RENDERER {renderer}")
    if parser:
        lines.append(f"PARSER {parser}")
    if template and not renderer and '"""' not in template:
        lines.append(f'TEMPLATE """{template}"""')
    system = info.get("system")
    if system and '"""' not in system:
        lines.append(f'SYSTEM """{system}"""')
    for ln in str(info.get("parameters") or "").splitlines():
        ln = ln.strip()
        if ln:
            k, _, v = ln.partition(" ")
            lines.append(f"PARAMETER {k} {v.strip()}")
    return "\n".join(lines) + "\n"


# ====================================================================================================== build


def _new_recipe(p: dict) -> dict:
    return {"format": FORMAT, "name": p["name"], "slug": p["slug"], "created": now_iso(), "updated": now_iso(),
            "base": p["base"], "packs": [], "method": p["method"], "cfg": p["cfg"], "register": p.get("register"),
            "target": p.get("target"), "private": p["private"],
            "history": [{"at": now_iso(), "what": "created", "base": _brief_base(p["base"]),
                         "packs": [f"{e['key']} v{e['version']}" for e in p["packs"]]}],
            "outputs": []}


def _brief_base(b: dict) -> dict:
    return {k: b.get(k) for k in ("path", "fingerprint", "arch", "name")}


def _source(src: dict, store: PackStore) -> tuple[str, list[Pack], str, dict]:
    """(base path, packs at their current versions, name, cfg) from a plan or a recipe."""
    fmt = (src or {}).get("format") if isinstance(src, dict) else None
    if fmt not in (FORMAT, PLAN_FORMAT):
        raise VariantError("build() takes a plan (variant.plan) or a recipe (variant.get_variant), not "
                           f"{fmt or type(src).__name__!r}.")
    base = src.get("base") or {}
    if not base.get("path"):
        raise VariantError("The plan or recipe names no base model file.")
    return base["path"], _resolve_packs(store, src.get("packs") or []), src.get("name"), dict(src.get("cfg") or {})


def build(engine, recipe_or_plan: dict, name: str | None = None, register: bool | None = None, force: bool = False,
          log=None, job=None, *, store: PackStore | None = None, cfg: dict | None = None, data=None,
          recompile: bool = False, target_url: str | None = None, target_model: str | None = None,
          replace: bool = False, method: str | None = None, base_hf: str | None = None,
          lora_route: str | None = None, judge: dict | None = None, full_copy: bool | None = None) -> dict:
    """Make (or remake) the variant a plan or recipe describes, with the packs at their CURRENT versions, and record
    it in the recipe. Returns what happened: {variant, name, path, method, trained, reused, promoted, verdict,
    scorecard, output, combined, notes, lineage?} (external-lora also: lora, next_steps, warnings).

    `method`: "compile", "local-lora", "retrieval" or "external-lora" (default: the plan's or recipe's; one the model
    can no longer take, e.g. compile after the file grew too big for this machine, falls back to the model's default,
    with a note). `base_hf` and `lora_route`: for external-lora; `judge` and `full_copy`: for local-lora, as in `plan`
    (default: the plan's or recipe's).

    Compile-capable models (`engine`: a Periscope Engine, or None to start one on the base file; `data` is then its
    data folder): loads the base file if it isn't loaded, merges the packs into <variant>/combined/ (see
    `assemble`), sets aside any weight edits so the strand is fitted on the pristine base, compiles all packs as ONE
    strand (jobs.compile_pack: compile_lora's training, then base vs compiled scored on the union of the packs' tests
    through the engine's own endpoint), and merges and exports it (jobs.promote; into Ollama when `register`) only
    when the scorecard's verdict says it helped, or `force`. Then the loaded model is put back as it was, and a
    Modelfile and llama-server.sh are written into the variant folder. If an earlier build of the same packs fits
    this base as it is (the same checkpoint, or another quantization of it) its strand is reused instead of training
    again, unless `recompile`; it is scored again when the packs have tests (else, as for a fresh compile, only
    `force` promotes it). Refuses before loading anything if a pack has no tests (unless `force`: then an unscored
    compile is promoted), if there is nothing to train, or if `register` and Ollama isn't installed or won't accept
    the name. If registering with Ollama fails after the export, the output (with the GGUF's path and the error) is
    still recorded, so the next build can reuse the strand, and VariantError says what to fix.

    Local-lora (every model that runs piece by piece from its file): the same path, with three differences.
    Once the file is open, the time left is estimated again from the speed measured on this computer (a log line). When
    the held-out questions say the adapter helped and a pack is about Godot, a few Godot tasks are answered by the base
    and the trained model too, each script judged by a real Godot 4: fewer passed than before means DON'T KEEP (they are
    left out, with a note, when no Godot is installed). And what is written on KEEP is an adapter (output "adapter"), not
    a new model: llama-server.sh loads it next to the model file; Ollama isn't used. With `full_copy` the whole model is
    written too, with the adapter built in (output "gguf"), and that is what llama-server.sh, the Modelfile and Ollama get.

    Retrieval variants: records the recipe and writes HOW-TO-USE.md (Vision serves the packs; how to score it,
    with the plan's or recipe's target server and model name), and returns without training or loading anything.

    External-lora (Qwen4, GLM-5.3-Flash): the same, plus a LoRA recipe folder written by lora_recipe.make_recipe
    (the plan's "external_lora": lora_dir; a variant that has one keeps its folder, and a remake keeps your edits to
    its recipe.env and the adapter/ you trained there), recorded in the recipe's "lora"; HOW-TO-USE.md and the
    result's "next_steps" give the commands from there on (copy, train, convert and serve, eval, keep), the
    training step with the recipe's own command. A folder holding a LoRA recipe this variant didn't write is
    refused unless `replace`. Nothing is trained, loaded or uploaded.

    `name`: the variant's name (default: the plan's or recipe's). `register`: default the plan's or recipe's choice
    (a plan's default is "if Ollama is installed"). `cfg`, `target_url`, `target_model`: default the plan's or
    recipe's. `replace`: build even if the variant's folder holds a recipe of another name (it is taken over).
    `log`: called with one line of progress at a time (default: the job's `line`). `job`: a PackJob (or anything with
    msg/progress) training reports into."""
    say = _sayer(log, job)
    store = _store(store)
    base_path, packs, src_name, src_cfg = _source(recipe_or_plan, store)
    name = _check_name(name if name else (src_name or ""))
    if not name:
        raise VariantError("Name the variant (e.g. qwen3.5-godot).")
    cfg = _check_cfg(cfg) if cfg is not None else src_cfg
    src_target = recipe_or_plan.get("target") if isinstance(recipe_or_plan.get("target"), dict) else {}
    target_url = _opt_text(target_url, "The target URL") or src_target.get("url")
    target_model = _opt_text(target_model, "The target model") or src_target.get("model")
    if register is None:
        register = recipe_or_plan.get("register")       # None here too: the plan's default (Ollama installed?)
    # What the plan or recipe chose for a LoRA trained elsewhere: the plan's "external_lora", the recipe's "lora".
    src_lora = recipe_or_plan.get("external_lora") or recipe_or_plan.get("lora") or {}
    src_lora = src_lora if isinstance(src_lora, dict) else {}
    src_hf = src_lora["base_hf_given"] if "base_hf_given" in src_lora else src_lora.get("base_hf")
    base_hf = _opt_text(base_hf, "The base checkpoint (base_hf)") or src_hf
    lora_route = _opt_text(lora_route, "The LoRA route (lora_route)") or src_lora.get("route_asked")
    judge = _check_judge(judge if judge is not None else recipe_or_plan.get("judge"))
    full_copy = recipe_or_plan.get("full_copy") if full_copy is None else full_copy
    src_method = recipe_or_plan.get("method") if recipe_or_plan.get("method") in METHODS else None
    # The GGUF as it was given ("~/models/x.gguf"), when that is still this file: the commands that run on the Spark
    # keep that form (see _shown_path).
    shown = src_lora.get("base_gguf_shown")
    if not (isinstance(shown, str) and shown.startswith("~/")
            and os.path.abspath(os.path.expanduser(shown)) == os.path.abspath(os.path.expanduser(base_path))):
        shown = None
    notes = []
    common = dict(name=name, cfg=cfg, register=register, check=False, data=getattr(engine, "data_dir", None) or data,
                  target_url=target_url, target_model=target_model, base_hf=base_hf, lora_route=lora_route, judge=judge,
                  full_copy=full_copy)
    try:
        fresh = plan(shown or base_path, packs, store, method=method or src_method, **common)
    except VariantError as e:
        if method is not None or src_method is None:
            raise
        fresh = plan(shown or base_path, packs, store, **common)     # the model can't take the plan's method any more
        notes.append(f"built as {fresh['method']}, not {src_method}: {e}")
    register = fresh["register"]
    before = {e.get("key"): e.get("version") for e in (recipe_or_plan.get("packs") or []) if isinstance(e, dict)}
    for e in fresh["packs"]:
        if before.get(e["key"]) not in (None, e["version"]):
            notes.append(f"{e['name']} changed since that plan or recipe (v{before[e['key']]} → v{e['version']}): "
                         f"building with v{e['version']}")
    folder = Path(fresh["folder"])            # created by the first file a build writes into it
    existing = _load_recipe(folder)
    if existing and existing.get("name") != name:
        if not replace:
            raise VariantError(f"The folder {folder} already holds another variant, {existing.get('name')!r}. Choose "
                               f"another name, or build with replace=True (--replace) to take its folder over.")
        notes.append(f"took over the folder of the variant {existing.get('name')!r} (replace)")
    recipe = existing or _new_recipe(fresh)
    starts = (len(recipe.get("history") or []), len(recipe.get("outputs") or [])) if existing else (0, 0)
    lineage = None
    old_base = recipe.get("base") or {}
    if existing and (os.path.realpath(old_base.get("path") or "") != os.path.realpath(fresh["base"]["path"])
                     or (old_base.get("fingerprint") != fresh["base"]["fingerprint"]
                         and old_base.get("fingerprint") not in _known_as(fresh["base"]))):
        lineage = _lineage(old_base, fresh["base"])
        recipe["history"].append({"at": now_iso(), "what": "rebased onto a new base model",
                                  "from": _brief_base(old_base), "to": _brief_base(fresh["base"]),
                                  "lineage": lineage["lineage"], "reason": lineage["reason"]})
        say(f"new base {fresh['base']['name']}: {lineage['lineage']} ({lineage['reason']})")
    if existing and existing.get("name") != name:
        recipe["history"].append({"at": now_iso(), "what": "replaced", "from": existing.get("name"), "to": name})
    old_packs = [f"{p.get('key')} v{p.get('version')}" for p in recipe.get("packs") or []]
    recipe.update({"name": name, "slug": fresh["slug"], "base": fresh["base"], "method": fresh["method"],
                   "cfg": fresh["cfg"], "judge": fresh["judge"], "full_copy": fresh["full_copy"], "register": register,
                   "target": fresh["target"],
                   "private": fresh["private"],
                   "books": fresh["books"],
                   "packs": [{k: e[k] for k in ("key", "id", "version", "name", "license")} for e in fresh["packs"]]})
    new_packs = [f"{e['key']} v{e['version']}" for e in fresh["packs"]]
    if old_packs and old_packs != new_packs:
        recipe["history"].append({"at": now_iso(), "what": "packs changed", "from": old_packs, "to": new_packs})
    commit = lambda: _commit(folder, recipe, *starts)  # noqa: E731
    if fresh["method"] == "retrieval":
        res = _build_retrieval(recipe, fresh, folder, notes, say, commit)
    elif fresh["method"] == EXTERNAL:
        res = _build_external(recipe, fresh, packs, folder, notes, say, commit, store, replace)
    else:
        res = _build_trained(engine, recipe, fresh, packs, folder, register, force, recompile, say, job, data, notes,
                             commit)
    if lineage is not None:
        res["lineage"] = lineage
    return res


def _pack_versions(p: dict) -> dict:
    return {e["key"]: e["version"] for e in p["packs"]}


def _latest_scores(fresh: dict) -> list[str]:
    """For a retrieval note: each pack's newest scorecard on this exact model, as one line."""
    out = []
    ids = _known_as(fresh["base"])
    for e in fresh["packs"]:
        try:
            pack = Pack(Path(e["path"]))
        except Exception:  # noqa: BLE001
            continue
        card = next((c for c in pack.scorecards() if c.get("fingerprint") in ids), None)
        if card:
            conds = card.get("conditions") or {}
            bits = [f"{k} {c.get('accuracy', 0) * 100:.0f}%" for k, c in conds.items()
                    if isinstance(c, dict) and c.get("accuracy") is not None]
            out.append(f"- {e['name']}: {', '.join(bits) or 'no accuracy recorded'} (scorecard {card.get('id')}, "
                       f"{card.get('at')})")
    return out


def _retrieval_note(fresh: dict, kind: str = "retrieval") -> list[str]:
    """HOW-TO-USE.md's lines for retrieval: why it isn't compiled, how to serve and score it, how to rebuild it."""
    m = fresh["model"]
    serve = next((s for s in fresh["steps"] if s["id"] == "serve"), {})
    scores = [s for s in fresh["steps"] if s["id"].startswith("score-")]
    lines = [f"# {fresh['name']}: {m['name']} with your knowledge packs ({kind})", ""]
    if fresh.get("private"):
        books = f" ({', '.join(fresh['books'])})" if fresh.get("books") else ""
        lines += [f"**Private.** Built from personal copies of books{books}: keep this folder and the packs to "
                  "yourself; don't upload, share or publish them.", ""]
    if m["supported"]["reason"]:
        lines += ["Why it isn't trained here:", ""]
        for reason in m["supported"]["reasons"]:
            lines += [reason, ""]
    lines += ["## Use it", "",
              f"1. Serve the model as you do now ({m['serve']})" + (":" if serve.get("command") else "."), ""]
    if serve.get("command"):
        lines += ["   ```bash", f"   {serve['command']}", "   ```", ""]
    packs = ", ".join(f"{e['name']} (v{e['version']}, {e['counts']['facts']} confirmed facts)"
                      for e in fresh["packs"])
    lines += ["2. In Vision ▸ Settings ▸ General ▸ Knowledge packs, keep “Use my knowledge packs in chats” on. From the "
              "next message on, Vision puts the confirmed facts that match each message in front of the model, in "
              f"every chat, for any model. Packs: {packs}.", "",
              "3. Score it: the same held-out questions closed-book and with the facts in front of it. The gap is "
              "what the packs buy this model." + ("" if (fresh.get("target") or {}).get("model") else
                                                  " (--model is the name your server serves it under: change it if "
                                                  "that isn't the file's name.)"), "", "   ```bash"]
    lines += [f"   {s['command']}" for s in scores] + ["   ```", ""]
    for w in dict.fromkeys(s["warning"] for s in scores if s.get("warning")):
        lines += [f"**Careful:** {w}", ""]
    latest = _latest_scores(fresh)
    if latest:
        lines += ["Latest scores on this exact model:", ""] + latest + [""]
    flags = fresh.get("cli_flags") or {}
    here = [x for x in fresh["methods"] if x in TRAINED_HERE]
    again = _cmd(VARIANT_PROG, {"packs": flags.get("packs")}, "rebuild", _q(fresh["slug"]),
                 *(["--method", here[0]] if here else ["--model /path/to/model.gguf"]), flags.get("data") or "")
    lines += (["## Train it here as well", "", "Periscope can train the packs into this model on this computer"
               + (f" as an adapter, a small file next to the model. {fresh['local']['text']}" if fresh.get("local") else ".")
               + " Retrieval stays on next to it.", ""] if here else
              ["## On another model", "", "Rebuild the variant onto a model file Periscope can train (a GGUF of nearly any "
               "model that writes text):", ""])
    lines += ["```bash", again, "```", ""]
    ext = fresh.get("external_lora")
    if ext and fresh["method"] != EXTERNAL:
        recipe_step = next((s for s in fresh["steps"] if s["id"] == "lora-recipe"), {})
        lines += ["## A LoRA trained on another machine", "",
                  f"{m['name']} can also get a LoRA trained elsewhere: training runs {ext['train_where']}; "
                  f"then {ext['serve_where']}. This command writes the recipe and adds the steps to this note:", "",
                  "```bash", recipe_step.get("command") or "", "```", ""]
    return lines


def _build_retrieval(recipe: dict, fresh: dict, folder: Path, notes: list, say, commit) -> dict:
    note = folder / NOTE_FILE
    _atomic_write(note, "\n".join(_retrieval_note(fresh)))
    out = {"at": now_iso(), "method": "retrieval", "trained": False, "promoted": False, "reused": False,
           "gguf": None, "ollama": None, "modelfile": None, "llama_server": None, "note": str(note),
           "scorecard_id": None, "verdict": None, "base_fingerprint": fresh["base"].get("fingerprint"),
           "base_path": fresh["base"]["path"], "base_signature": fresh["base"].get("signature"),
           "pack_versions": _pack_versions(fresh), "cfg": fresh["cfg"], "target": fresh.get("target"),
           "notes": list(notes)}
    recipe["outputs"].append(out)
    recipe["history"].append({"at": out["at"], "what": "recorded (retrieval only: nothing trained)",
                              "base": _brief_base(fresh["base"]), "packs": [f"{e['key']} v{e['version']}"
                                                                           for e in fresh["packs"]],
                              "why": fresh["why"]})
    commit()
    say(f"recorded {fresh['name']} (retrieval only); how to use it: {note}")
    return {"variant": fresh["slug"], "name": fresh["name"], "path": str(folder), "method": "retrieval",
            "trained": False, "reused": False, "promoted": False, "verdict": None, "scorecard": None,
            "note": str(note), "output": out, "combined": None, "notes": notes, "why": fresh["why"]}


def _brief_step(s: dict) -> dict:
    """What an output records of a next step: what to do and the commands, without the plan's bookkeeping."""
    return {k: s[k] for k in ("id", "what", "command", "then", "alternative_to", "template", "fill_in")
            if s.get(k) is not None}


def _lora_note(fresh: dict, lora: dict, steps: list, warnings: list) -> list[str]:
    """HOW-TO-USE.md's section for an external-lora variant: where its LoRA recipe is, what runs where, each next
    step with its commands, and that none of it has run on the real model or a Spark yet."""
    ext = fresh["external_lora"]
    lines = ["## A LoRA of your own (external-lora)", "",
             f"LoRA recipe: `{lora['path']}` (route {lora['route']}: {ext['route_title']}"
             + (f"; fallback {lora['fallback_route']}" if lora.get("fallback_route") else "") + "). Its README.md has "
             "every step in detail, each labelled with where it comes from.", "",
             f"Training runs {ext['train_where']}. Then {ext['serve_where']}; {ext['eval']}.", "",
             f"**Not verified yet.** {ext['verified']}", ""]
    for w in warnings:
        lines += [f"**Careful:** {w}", ""]
    number = {s["id"]: i for i, s in enumerate(steps, 1)}
    for i, s in enumerate(steps, 1):
        alt = (f" (instead of step {number[s['alternative_to']]})" if s.get("alternative_to") in number else "")
        lines += [f"{i}. {s['what']}{alt}. {s['why']}", ""]
        cmds = [c for c in (s.get("command"), s.get("then")) if c]
        if cmds:
            lines += ["   ```bash"] + [f"   {c}" for c in cmds] + ["   ```", ""]
        if s.get("fill_in"):
            lines += ["   Fill in: " + "; ".join(f"{k}: {v}" for k, v in s["fill_in"].items()) + ".", ""]
    return lines


def _build_external(recipe: dict, fresh: dict, packs: list, folder: Path, notes: list, say, commit,
                    store: PackStore, replace: bool) -> dict:
    """An external-lora build: the retrieval record and note, plus the LoRA recipe folder (lora_recipe.make_recipe)
    and the next steps from there. Nothing is trained, loaded or uploaded."""
    from . import lora_recipe as lr
    ext = fresh["external_lora"]
    ldir = Path(ext["lora_dir"])
    marker = f"periscope variant {fresh['slug']}"      # make_recipe's history "by", so a remake knows the folder
    rj = ldir / "recipe.json"
    if rj.is_file() and not ext["recorded"]:
        try:
            held = json.loads(rj.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            held = {}
        held = held if isinstance(held, dict) else {}
        ours = any(isinstance(h, dict) and h.get("by") == marker for h in held.get("history") or [])
        if not ours and not replace:
            raise VariantError(f"{ldir} already holds a LoRA recipe ({held.get('slug') or 'unreadable'}) that the "
                               f"variant {fresh['name']} didn't write. Move it away, or build with replace=True "
                               f"(--replace) to remake it for this variant.")
        if not ours:
            notes.append(f"remade the LoRA recipe in {ldir} for this variant (replace)")
    old_lora = recipe.get("lora") if isinstance(recipe.get("lora"), dict) else {}
    if (old_lora.get("base_fingerprint") and old_lora["base_fingerprint"] not in _known_as(fresh["base"])
            and (ldir / "adapter").exists()):
        notes.append(f"{ldir / 'adapter'} was trained for the earlier base ({old_lora.get('base_name')}): train "
                     f"again for {fresh['model']['name']} before you serve it")
    t = fresh.get("target") or {}
    lcfg = {"slug": ext["lora_slug"], "by": marker}
    if t.get("url"):
        lcfg["server_url"] = _without_credentials(t["url"])      # it is written into README.md and recipe.json
    if t.get("model"):
        lcfg["served_model"] = t["model"]
    rep: dict = {}
    say(f"writing the LoRA recipe {ext['lora_slug']} ({ext['model']}, route {ext['route']}) in {ldir}")
    try:
        # The GGUF as you gave it: a "~/..." path stays so in the commands that run on the Spark (lora_recipe reads
        # the header here through expanduser).
        r = lr.make_recipe(packs, ldir, model=ext["model"], base_gguf=ext.get("base_gguf_shown") or ext["base_gguf"],
                           base_hf=ext["base_hf"],
                           route=ext.get("route_request") or ext["route_asked"] or "auto", store=store, cfg=lcfg,
                           report=rep)
    except lr.RecipeError as e:
        raise VariantError(f"Writing the LoRA recipe for {fresh['name']} failed: {e}") from None
    lwarn = list(dict.fromkeys(rep.get("warnings") or []))
    notes.extend(f"LoRA recipe: {n}" for n in dict.fromkeys(rep.get("notes") or []))
    notes.extend(f"LoRA recipe warning: {w}" for w in lwarn)
    done = {**ext, "lora_dir": r["path"], "lora_slug": r["slug"], "route": r["route"],
            "fallback_route": r.get("fallback_route")}
    steps, warned = _external_steps(done, fresh["packs"], fresh.get("cli_flags") or {}, folder, fresh["slug"],
                                    fresh["name"], fresh["base"]["path"], t, None, None, False,
                                    commands=r.get("commands"), written=True)
    nxt = [s for s in steps if s["id"] not in ("lora-export", "lora-recipe")]
    lora = {"slug": r["slug"], "path": r["path"], "model": ext["model"], "route": r["route"],
            "fallback_route": r.get("fallback_route"), "route_asked": ext["route_asked"],
            "train_where": ext["train_where"], "serve_where": ext["serve_where"], "base_gguf": ext["base_gguf"],
            "base_gguf_shown": ext.get("base_gguf_shown"), "base_hf": ext["base_hf_given"],
            "base_hf_used": (r.get("base") or {}).get("hf"),
            "base_fingerprint": fresh["base"].get("fingerprint"), "base_name": fresh["model"]["name"],
            "made": r.get("updated"), "format": r.get("format")}
    note = folder / NOTE_FILE
    lines = _retrieval_note(fresh, "retrieval, and a LoRA of your own") + _lora_note(fresh, lora, nxt,
                                                                                    warned + lwarn)
    _atomic_write(note, "\n".join(lines))
    out = {"at": now_iso(), "method": EXTERNAL, "trained": False, "promoted": False, "reused": False,
           "gguf": None, "ollama": None, "modelfile": None, "llama_server": None, "note": str(note),
           "scorecard_id": None, "verdict": None, "base_fingerprint": fresh["base"].get("fingerprint"),
           "base_path": fresh["base"]["path"], "base_signature": fresh["base"].get("signature"),
           "pack_versions": _pack_versions(fresh), "cfg": fresh["cfg"], "target": fresh.get("target"),
           "lora": {"slug": r["slug"], "path": r["path"], "route": r["route"],
                    "fallback_route": r.get("fallback_route"), "commands": r.get("commands")},
           "next_steps": [_brief_step(s) for s in nxt], "notes": list(notes)}
    recipe["lora"] = lora
    recipe["outputs"].append(out)
    recipe["history"].append({"at": out["at"], "what": "LoRA recipe written (external-lora: nothing trained here)",
                              "base": _brief_base(fresh["base"]), "packs": [f"{e['key']} v{e['version']}"
                                                                           for e in fresh["packs"]],
                              "lora": r["slug"], "route": r["route"], "train_where": ext["train_where"]})
    commit()
    say(f"recorded {fresh['name']} (external-lora); LoRA recipe: {r['path']}; how to go on: {note}")
    return {"variant": fresh["slug"], "name": fresh["name"], "path": str(folder), "method": EXTERNAL,
            "trained": False, "reused": False, "promoted": False, "verdict": None, "scorecard": None,
            "note": str(note), "output": out, "combined": None, "notes": notes, "why": fresh["why"],
            "lora": lora, "next_steps": nxt, "warnings": list(dict.fromkeys(warned + lwarn))}


def _reuse(recipe: dict, fresh: dict, digest: str, recompile: bool) -> tuple[bool, str, dict | None]:
    """Whether the strand of the newest earlier build that trained one can be applied to this base as it is, and why
    (or why not). Promoted or not: a build whose registration failed, or that the scorecard turned down, left a strand
    that fits just as well; whether this build keeps it is decided again (scored when the packs have tests)."""
    from .fingerprint import APPLY_AS_IS, explain_lineage
    if recompile:
        return False, "a recompile was asked for", None
    prev = next((o for o in reversed(recipe.get("outputs") or []) if o.get("strand_id")), None)
    if prev is None:
        return False, "no earlier build to reuse", None
    if prev.get("combined_digest") != digest:
        return False, "the packs changed since the last build", prev
    if (prev.get("cfg") or {}) != (fresh.get("cfg") or {}):
        return False, "the training settings changed since the last build", prev
    a, b = prev.get("base_signature") or prev.get("base_fingerprint"), fresh["base"].get("signature")
    if not a or not b:
        return False, "a fingerprint is missing, so the earlier strand can't be vouched for on this base", prev
    lin = explain_lineage(a, b)
    if lin["lineage"] in APPLY_AS_IS:
        return True, f"the base is {lin['lineage']} to the last build's ({lin['reason']})", prev
    return False, f"the base is {lin['lineage']} to the last build's ({lin['reason']}): fitting afresh", prev


def _export_path(E, name: str) -> Path | None:
    """Where Engine.export writes the GGUF called `name` (None if the engine can't say)."""
    try:
        return Path(E.proj_dir()) / "exports" / f"{engine_slug(name)}.gguf"
    except Exception:  # noqa: BLE001
        return None


def _godot_there() -> bool:
    """Whether a Godot 4 can be run here."""
    from . import godot as gd
    try:
        return bool(gd._godot(None))
    except Exception:  # noqa: BLE001 — not installed, or not runnable
        return False


def _judge_godot(E, tasks: int, say, job=None) -> dict:
    """The open model with its live strand off and on, on the first `tasks` Godot tasks (one try each, no sampling, the
    task's prompt alone), every script judged by a real Godot 4: {"tasks": {id: {"base", "trained"}} (None: no answer
    could be judged), "base", "trained" (passed, of the tasks judged on both sides), "of", "text"}. The scripts of one side
    are written side by side. Raises engine.Stopped when `job` is stopped."""
    from . import compile_lora as cl
    from . import godot as gd
    from . import godot_bench as gb
    ids = [t["id"] for t in gd.list_tasks()]
    ids = ([t for t in GODOT_FIRST if t in ids] + [t for t in ids if t not in GODOT_FIRST])[:tasks]
    passed = {}
    check = getattr(job, "check", None) or (lambda: None)
    with cl.local_server(E, job=job) as url:
        if url in cl._BESIDE:
            cl._BESIDE[url].total = 2 * len(ids)                   # for the time left
        for side, model in (("base", E.model_name), ("trained", E.model_name + "@compiled")):
            say(f"asking the {side} model for {len(ids)} Godot scripts")
            rep = gb.run(url, model, tasks=ids, n=1, conditions=("closed",), temperature=0.0, seed=None, parallel=len(ids),
                         max_tokens=GODOT_TOKENS, request_timeout=7 * 86400, save=False)
            check()                                     # a stop, not the scripts it left unwritten
            for t in ids:
                tries = (rep["tasks"][t].get("closed") or {}).get("samples") or [{}]
                passed.setdefault(t, {})[side] = ok = None if tries[0].get("error") else bool(tries[0].get("ok"))
                say(f"  {t}: " + ("couldn't be judged" if ok is None else "passes" if ok else "fails"))
    both = [v for v in passed.values() if v.get("base") is not None and v.get("trained") is not None]
    base, trained = (sum(v[k] for v in both) for k in ("base", "trained"))
    return {"tasks": passed, "base": base, "trained": trained, "of": len(both),
            "text": f"Godot tasks passed: {base} of {len(both)} before, {trained} of {len(both)} after"}


def _full_copy(E, sid: str, name: str, register: bool, say, job) -> dict:
    """The model of `E` once more as a new file with the strand built in, and in Ollama if asked: {"path", "ollama"?}."""
    from ..big.adapter import export_strand
    from ..gguf_io import ollama_create
    check = getattr(job, "check", None) or (lambda: None)

    def progress(done, total):
        check()
        if job is not None:
            job.msg = f"Writing the whole model with the adapter built in: {done / 1e9:.1f} of {total / 1e9:.1f} GB"
    res = export_strand(E, sid, name=name, k=1.0, form="full", progress=progress)
    say(res["text"])
    out = {"path": res["path"]}
    if register:
        info = E.model_info or {}
        ollama_create(name, res["path"], info.get("renderer"), info.get("parser"), info.get("parameters") or "",
                      info.get("template"), info.get("system"))
        out["ollama"] = name
        say(f"registered it with Ollama as {name}")
    return out


def _build_trained(E, recipe, fresh, packs, folder, register, force, recompile, say, job, data, notes,
                   commit) -> dict:
    """A compile or local-lora build (see `build`)."""
    from . import compile_lora as cl
    from . import jobs
    from ..engine import Stopped
    from ..strand_jobs import _awake, apply
    check = getattr(job, "check", None) or (lambda: None)          # raises Stopped once the person stopped the job
    no_tests = [e["key"] for e in fresh["packs"] if not e["counts"]["probes"]]
    if no_tests and not force:
        raise VariantError(f"Build tests first: {', '.join(no_tests)} {'has' if len(no_tests) == 1 else 'have'} no "
                           f"tests, so nothing could say whether the compile helped. Run "
                           + "; ".join(f"`{_cmd(PROG, fresh.get('cli_flags') or {}, 'build-tests', _q(k))}`"
                                       for k in no_tests)
                           + " (or build with force / --force to compile and promote unscored).")
    if not sum(e["counts"]["examples"] for e in fresh["packs"]):
        raise VariantError("Nothing to compile: confirm some facts or add behaviours to the packs first.")
    if register and ollama_program() is None:
        raise VariantError("Ollama isn't installed (or not on PATH), so the variant can't be registered with it. "
                           "Install Ollama, or build the GGUF only (register=False / --no-register).")
    problem = ollama_name_problem(fresh["name"]) if register else None
    if problem:
        raise VariantError(problem)
    if E is None:
        E = jobs.load_engine(fresh["base"]["path"], data, log=say)
    started, how = time.time(), fresh["method"]
    judge = fresh["judge"] or {}
    questions = judge.get("questions") or None
    out = {"at": now_iso(), "method": how, "trained": False, "reused": False, "promoted": False,
           "gguf": None, "adapter": None, "ollama": None, "modelfile": None, "llama_server": None, "note": None,
           "scorecard_id": None,
           "verdict": None, "base_fingerprint": fresh["base"].get("fingerprint"), "base_path": fresh["base"]["path"],
           "base_signature": fresh["base"].get("signature"), "pack_versions": _pack_versions(fresh),
           "cfg": fresh["cfg"], "notes": notes}
    failure = None
    with jobs.model_lock(E), _awake() if how == LOCAL else contextlib.nullcontext():     # one model: nothing else may use it
        loaded = _ensure_loaded(E, fresh["base"]["path"], say)
        if loaded:
            notes.append(f"loaded {Path(fresh['base']['path']).name} into Periscope's engine for the build")
        godot = fresh["local"]["parts"]["godot"]["tasks"] if how == LOCAL else 0
        if how == LOCAL:
            e = fresh["packs"]
            examples = sum(x["counts"]["examples"] for x in e)
            est = local_estimate(fresh["model"], examples=examples, tokens=sum(x["counts"]["tokens"] for x in e) // examples,
                                 probes=sum(x["counts"]["probes"] for x in e), godot=godot > 0, cfg=fresh["cfg"],
                                 judge=judge, engine=_open_in(E, fresh["base"]["path"]))
            say(est["text"])
            if hasattr(job, "expect"):
                job.expect = time.time() - started + sum(est["seconds"]) / 2
        combined, creport = assemble(folder, packs, fresh["name"])
        say(f"combined {len(packs)} pack(s): {creport['facts']} facts, {creport['behaviours']} behaviours, "
            f"{creport['probes']} tests, {creport['examples']} training examples")
        out.update(combined_digest=creport["digest"], model=E.model_name)
        reuse, why_reuse, prev = _reuse(recipe, fresh, creport["digest"], recompile)
        state = _set_aside(E, folder, say)
        sid = combined.meta.get("strand_id")
        card, verdict, compiled = None, None, None
        try:
            if reuse and combined.meta.get("strand_id") != prev["strand_id"]:
                reuse, why_reuse = False, "the combined pack no longer points at the last build's strand"
            if reuse:
                try:
                    res = apply(E, prev["strand_id"], "live")
                except Exception as e:  # noqa: BLE001 — e.g. the strand lives in another Periscope data folder
                    res = {"needs_refit": True, "why": f"{e.__class__.__name__}: {e}"}
                if res.get("needs_refit"):
                    reuse, why_reuse = False, f"the earlier strand doesn't fit this model as it is ({res.get('why')})"
                else:
                    say(f"reusing the strand of the last build: {why_reuse}")
                    sid = prev["strand_id"]
                    if combined.probes():
                        with cl.local_server(E, job=job) as url:
                            full = cl.score_compiled(combined, url, E.model_name, limit=questions,
                                                     fingerprint=fresh["base"]["fingerprint"], log=say)
                        card, verdict = jobs.brief_card(full), full.get("verdict")
                        out["scorecard_id"] = full.get("id")
                    else:          # as on a fresh compile: unscored, so only `force` keeps it
                        notes.append("the reused strand wasn't scored: the packs have no tests")
            if not reuse:
                say(f"compiling (not reusing: {why_reuse})")
                res = jobs.compile_pack(E, combined, fresh["cfg"], score=bool(combined.probes()), limit=questions, job=job,
                                        log=say)
                compiled, card, verdict = res["compiled"], res["scorecard"], res["verdict"]
                out["scorecard_id"] = compiled.get("scorecard_id")
                out["trained"] = True
                sid = compiled.get("strand_id")
                notes.extend(res.get("notes") or [])
            if godot and verdict is not None and verdict.get("promote"):
                try:
                    out["godot"] = g = _judge_godot(E, godot, say, job)
                except Stopped:
                    raise
                except Exception as e:  # noqa: BLE001 — the questions were answered; say what is missing
                    notes.append(f"the Godot tasks couldn't be run ({e}), so only the held-out questions decided")
                else:
                    worse = g["trained"] < g["base"]
                    verdict = {**verdict, "promote": not worse, "reasons": [*verdict["reasons"], g["text"] + (
                        ": it got worse at Godot" if worse else "")]}
                    say(g["text"])
            elif godot:
                notes.append("the Godot tasks were left out: the held-out questions had already decided")
            check()
            out.update(reused=reuse, reuse_reason=why_reuse, strand_id=sid, verdict=verdict)
            if verdict is not None and not verdict.get("promote") and not force:
                say("not promoted: " + "; ".join(verdict.get("reasons") or []))
            elif verdict is None and not force:
                say("not promoted: the compile wasn't scored")
            else:
                try:
                    prom = jobs.promote(E, combined, fresh["name"], register=register, force=force, log=say,
                                        form="adapter" if how == LOCAL else "full")
                    if fresh["full_copy"]:
                        out["adapter"] = prom.get("path")
                        prom.update(_full_copy(E, sid, fresh["name"], register, say, job))
                except Stopped:
                    raise
                except Exception as e:  # noqa: BLE001 — recorded in the recipe below, then raised
                    failure = e
                    written = _export_path(E, fresh["name"]) if how == "compile" else None
                    if written is not None and written.is_file() and written.stat().st_mtime >= started - 1:
                        out["gguf"] = str(written)
                    out["error"] = f"{e.__class__.__name__}: {e}"
                    say(f"promoting failed: {out['error']}")
                else:
                    out.update(promoted=True, ollama=prom.get("ollama"),
                               **{"adapter" if how == LOCAL and not fresh["full_copy"] else "gguf": prom.get("path")},
                               forced=bool(force and not (verdict or {}).get("promote")))
                    notes.extend(prom.get("notes") or [])
        finally:
            out["engine_restored"] = _put_back(E, state, sid, say)
    if out["gguf"] or out["adapter"]:
        books = f" ({', '.join(fresh['books'])})" if fresh.get("books") else ""
        header = [f"{fresh['name']}: {fresh['model']['name']} + " + ", ".join(f"{e['key']} v{e['version']}"
                                                                             for e in fresh["packs"]),
                  f"Built by Periscope ({FORMAT}, {out['at']}); base fingerprint {out['base_fingerprint']}."]
        if fresh.get("private"):
            header.append(f"Private: built from personal copies of books{books}. Keep it to yourself; don't push or "
                          "share it.")
        if out.get("forced"):
            header.append("Promoted with force: the scorecard did not say it helped.")
        if out.get("error"):
            header.append(f"Not registered: {out['error']}")
        mf = folder / MODELFILE if out["gguf"] else None
        if mf:
            _atomic_write(mf, modelfile_text(out["gguf"], E.model_info, bool(fresh["model"].get("chat_template")), header))
        cmd = serve_command(out["gguf"] or fresh["base"]["path"], fresh["name"], fresh["model"].get("context_length"),
                            adapter=None if out["gguf"] else out["adapter"])
        # No names or titles in the shell script (a title can hold anything): what it is built from is in the recipe.
        sh_lines = ["#!/bin/sh", f"# llama-server for a model variant built by Periscope; what it is made of is in "
                                 f"{RECIPE_FILE}, next to this file."]
        if fresh.get("private"):
            sh_lines.append("# Private: built from personal copies of books. Keep it to yourself; don't push or share it.")
        if out.get("forced"):
            sh_lines.append("# Promoted with force: the scorecard did not say it helped.")
        from ..big.adapter import _thinks
        if out["adapter"] and _thinks(E.gf):
            sh_lines += ["# The adapter was trained and tested with the model's thinking switched off. For the answers that "
                         "were", f"# tested: ./{SERVE_FILE} --reasoning off"]
            notes.append("The adapter was trained and tested with the model's thinking switched off; how it does with "
                         f"thinking on wasn't tested. `{SERVE_FILE} --reasoning off` serves it as it was tested.")
        sh = folder / SERVE_FILE
        _atomic_write(sh, "\n".join(sh_lines) + f"\nexec {cmd} \"$@\"\n")
        try:
            sh.chmod(0o755)
        except OSError:
            pass
        out.update(modelfile=str(mf) if mf else None, llama_server=str(sh), llama_server_command=cmd)
    out["combined"] = {k: creport[k] for k in ("digest", "examples", "facts", "behaviours", "probes", "controls")}
    recipe["outputs"].append(out)
    what = ("promoted" + (" (forced)" if out.get("forced") else "") if out["promoted"] else
            "promotion failed" if failure is not None else "not promoted")
    recipe["history"].append({"at": out["at"], "what": "built: " + (
                                  "reused the last strand" if out["reused"] else "trained an adapter" if how == LOCAL else
                                  "compiled") + f", {what}", "base": _brief_base(fresh["base"]),
                              "packs": [f"{e['key']} v{e['version']}" for e in fresh["packs"]],
                              "verdict": (verdict or {}).get("reasons"), "gguf": out["gguf"], "adapter": out["adapter"],
                              **({"error": out["error"]} if out.get("error") else {})})
    commit()
    if failure is not None:
        where = (f" The GGUF was written to {out['gguf']}; once the problem is fixed, `ollama create "
                 f"{_q(fresh['name'])} -f {_q(out['modelfile'])}` registers it." if out["gguf"] else "")
        raise VariantError(f"Promoting {fresh['name']} failed: {out['error'].rstrip('.')}.{where} The build is recorded in "
                           f"{folder / RECIPE_FILE}, and the next build reuses its strand instead of training "
                           f"again.") from failure
    made = out["gguf"] or out["adapter"]
    say(f"{fresh['name']}: " + (f"written to {made}" if made else
                                "no adapter kept" if how == LOCAL else "no new model written"))
    return {"variant": fresh["slug"], "name": fresh["name"], "path": str(folder), "method": how,
            "trained": out["trained"], "reused": out["reused"], "promoted": out["promoted"], "verdict": verdict,
            "scorecard": card, "output": out, "combined": creport, "compiled": compiled, "notes": notes}


# ====================================================================================================== rebuild


def rebuild(engine, slug: str, new_model_path=None, register: bool | None = None, force: bool = False, log=None,
            job=None, *, store: PackStore | None = None, cfg: dict | None = None, data=None, recompile: bool = False,
            target_url: str | None = None, target_model: str | None = None, method: str | None = None,
            base_hf: str | None = None, lora_route: str | None = None, judge: dict | None = None,
            full_copy: bool | None = None) -> dict:
    """"A newer base model came out": make the variant `slug` again on `new_model_path` (default: the base it has, to
    remake it with the packs as they are now), re-planned with the same packs at their CURRENT versions. The new file
    is inspected and compared with the old base (fingerprint lineage: identical, same-base, same-shape or different);
    a strand from the last build is reused only when it applies as it is (identical or same-base, and the packs and
    settings unchanged), otherwise everything is compiled afresh from the new base. Both bases are recorded in the
    recipe's history. If the new model can't be trained here, the variant becomes retrieval-only, and the note says why.
    A retrieval variant is trained when the new model is one Periscope compiles; on one that is read from its file, where
    training can take hours, it stays a retrieval variant unless you give `method`. Returns build()'s result with "lineage"
    ({lineage, reason, checks}).

    An external-lora variant stays external-lora when the new model can take it (Qwen4, GLM-5.3-Flash), and remakes
    its LoRA recipe in the same folder for the new base; otherwise it is rebuilt with the new model's default method,
    and a note says why. Its --base-hf (the 16-bit checkpoint) is kept only for the same weights (lineage identical
    or same-base: another quantization of the same checkpoint), and its route only for the same family; a note says
    what was dropped. `method`, `base_hf`, `lora_route`, `judge`, `full_copy`: as in `plan`, over the recipe's.

    `register`, `cfg`: default the recipe's. `target_url` / `target_model` (where a retrieval model is served):
    default the recipe's server URL; its served model name is kept only for the same file or an identical copy (a
    name such as "qwen4-35b-a3b" names the old model: scoring the new file under it would score the wrong model), and
    a note says when it was dropped."""
    from ..engine import IN_MEMORY
    say = _sayer(log, job)
    store = _store(store)
    recipe = get_variant(store, slug)
    if new_model_path is None or (isinstance(new_model_path, str) and not new_model_path.strip()):
        new_model_path = (recipe.get("base") or {}).get("path")
        if not new_model_path:
            raise VariantError(f"{recipe['name']}'s recipe names no base model file: give the new one.")
        shown = ((recipe.get("lora") or {}) if isinstance(recipe.get("lora"), dict) else {}).get("base_gguf_shown")
        if (isinstance(shown, str) and shown.startswith("~/")
                and os.path.abspath(os.path.expanduser(shown)) == os.path.abspath(new_model_path)):
            new_model_path = shown          # as it was given: "~/..." stays so in what runs on the Spark
    new = inspect_model(new_model_path, cache_dir=data)
    if not new["methods"]:
        raise VariantError(f"{recipe['name']} can't be rebuilt on {new['name']}: {new['supported']['reason']}")
    lin = _lineage(recipe.get("base") or {}, new)
    say(f"rebuilding {recipe['name']} on {new['name']}: {lin['lineage']} to {recipe['base'].get('name')} "
        f"({lin['reason']})")
    old_target = recipe.get("target") if isinstance(recipe.get("target"), dict) else {}
    same_model = (lin["lineage"] == "identical"
                  or os.path.realpath((recipe.get("base") or {}).get("path") or "") == os.path.realpath(new["path"]))
    url = _opt_text(target_url, "The target URL") or old_target.get("url")
    model = _opt_text(target_model, "The target model") or (old_target.get("model") if same_model else None)
    dropped = []
    if old_target.get("model") and not model:
        dropped.append(f"the served model name {old_target['model']!r} named the old base, so scoring commands for "
                       f"{new['name']} use its own name; pass --target-model with the name your server serves it under")
        say(dropped[-1])
    if full_copy is None and method is None and recipe.get("method") == "compile" and new["arch"] in IN_MEMORY and LOCAL in new["methods"]:
        full_copy = True                       # it was built into the weights, a model file of its own: that is what is wanted again
    full_copy = recipe.get("full_copy") if full_copy is None else full_copy
    if register is None and (recipe.get("method") == "compile" or recipe.get("full_copy")):
        register = recipe.get("register")      # a retrieval recipe's "register" was never used: decide afresh
    method = _opt_text(method, "The method")
    lora = recipe.get("lora") if isinstance(recipe.get("lora"), dict) else {}
    if method is None and recipe.get("method") == EXTERNAL:
        if EXTERNAL in new["methods"]:
            method = EXTERNAL
        else:
            dropped.append(f"{new['name']} can't take a LoRA trained outside Periscope (only Qwen4 and GLM-5.3-Flash "
                           f"can), so it is rebuilt as {new['methods'][0]}; the LoRA recipe in {lora.get('path')} is "
                           f"left as it is")
            say(dropped[-1])
    if method is None and recipe.get("method") == "retrieval" and LOCAL in new["methods"]:
        method = "retrieval"            # hours of training only when asked for
        dropped.append(f"kept as a retrieval variant; Periscope can also train an adapter for {new['name']} here: rebuild "
                       f"with --method {LOCAL}")
        say(dropped[-1])
    same_family = bool(lora) and lora.get("model") == lora_model(new)
    if base_hf is None and lora.get("base_hf"):
        # The same file (a Hugging Face folder has no fingerprint, so its lineage reads "different") or the same
        # weights: the checkpoint still fits.
        if same_family and (same_model or lin["lineage"] in ("identical", "same-base")):
            base_hf = lora["base_hf"]
        else:
            dropped.append(f"the 16-bit checkpoint {lora['base_hf']!r} (--base-hf) was for the old base: pass "
                           f"--base-hf with {new['name']}'s own checkpoint")
            say(dropped[-1])
    if lora_route is None and lora.get("route_asked"):
        if same_family:
            lora_route = lora["route_asked"]
        else:
            dropped.append(f"the LoRA route {lora['route_asked']!r} was for {lora.get('model')}: the new model "
                           f"gets its own default route")
    p = plan(new_model_path, recipe.get("packs") or [], store, name=recipe["name"],
             cfg=cfg if cfg is not None else recipe.get("cfg"), register=register, check=False,
             data=getattr(engine, "data_dir", None) or data, target_url=url, target_model=model, method=method,
             base_hf=base_hf, lora_route=lora_route, judge=judge if judge is not None else recipe.get("judge"),
             full_copy=full_copy)
    res = build(engine, p, recipe["name"], register=p["register"], force=force, log=log, job=job, store=store,
                data=data, recompile=recompile, target_url=url, target_model=model)
    res["lineage"] = lin
    res["notes"] = dropped + list(res.get("notes") or [])
    return res


# ====================================================================================================== record a lora eval


def _load_report(report, lora_dir=None) -> tuple[dict, str | None]:
    """(an adapter-eval report as a dict, the path it came from or None) from a dict, a path to its JSON, or "latest":
    the newest eval-<time>.json `lora eval --recipe-dir` saved in `lora_dir` (its Godot reports left aside)."""
    path = None
    if isinstance(report, str) and report.strip() == "latest":
        folder = Path(lora_dir or "")
        found = sorted((f for f in folder.glob("eval-*.json") if f.is_file() and ".godot-" not in f.name),
                       key=lambda f: (f.stat().st_mtime, f.name), reverse=True) if lora_dir else []
        if not found:
            raise ReportNotFound(f"No `lora eval` report in {folder}: run lora eval with {EVAL_RECIPE_DIR} {folder}, "
                               f"or give the report's path.")
        report = found[0]
    if isinstance(report, (str, os.PathLike)):
        path = Path(report).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"No such `lora eval` report: {path}")
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise VariantError(f"{path} can't be read as JSON ({e.__class__.__name__}: {e}).") from None
    if not isinstance(report, dict) or not str(report.get("format") or "").startswith("adapter-eval/"):
        fmt = report.get("format") if isinstance(report, dict) else type(report).__name__
        raise VariantError(f"{path or 'That'} isn't a `lora eval` report (format adapter-eval/1, written by "
                           f"packs/adapter_eval.py), but {fmt!r}.")
    v = report.get("verdict")
    if not isinstance(v, dict) or not isinstance(v.get("keep"), bool):
        raise VariantError(f"{path or 'The report'} has no verdict (verdict.keep): only a finished `lora eval` can "
                           f"say whether to keep the adapter.")
    return report, (str(path) if path else (str(report["saved"]) if report.get("saved") else None))


def record_eval(slug: str, report, store: PackStore | None = None) -> dict:
    """Record a `lora eval` verdict in the variant `slug`'s outputs: keep the adapter or not, and why.

    `report`: what `lora eval` (packs/adapter_eval.py) returned or saved, format adapter-eval/1, as a dict, the path
    of its JSON, or "latest" (the newest eval-<time>.json in the variant's LoRA recipe folder, where `lora eval
    --recipe-dir` saves it). The variant must have a LoRA recipe (an external-lora build), and the report must be
    about it: a report that names another recipe folder (report["recipe"]["dir"]) is refused, and one that names none
    (lora eval ran without --recipe-dir, and it isn't saved in the variant's recipe folder) is recorded with
    "verified": False and a note. What is recorded: the verdict ({"keep", "promote" (the same, for readers of compile
    verdicts), "reasons", "checks": {name: ok}}), where the report is, the two sides it compared (URL and model, no
    keys), its packs and mode, and notes when the report scored other packs or other versions than the variant's, or
    is older than the LoRA recipe. Nothing is loaded, served or switched: the output's "next" says what to do (keep
    serving it, or go back to the base). list_variants' "kept" counts it only until the next build (`_current_eval`).

    Returns the output entry it added (also in the recipe's "outputs", with a history line). VariantError for a
    report that isn't one, has no verdict or is about another recipe, or a variant without a LoRA recipe;
    FileNotFoundError for a missing file; NotFound for no such variant."""
    store = _store(store)
    rec = get_variant(store, slug)
    lora = rec.get("lora") if isinstance(rec.get("lora"), dict) else None
    if not lora:
        raise VariantError(f"{rec['name']} has no LoRA recipe yet: build it with method external-lora (--method "
                           f"external-lora), then train, serve and `lora eval` the adapter, and record that report.")
    report, where = _load_report(report, lora.get("path"))
    v = report["verdict"]
    keep = v["keep"]
    notes = []
    # Which adapter the verdict is about: the recipe folder `lora eval --recipe-dir` names in the report (or, without
    # one, the folder the report is saved in) must be this variant's LoRA recipe.
    mine_dir = os.path.realpath(os.path.expanduser(str(lora.get("path") or "")))
    made_for = report.get("recipe").get("dir") if isinstance(report.get("recipe"), dict) else None
    if made_for:
        if os.path.realpath(os.path.expanduser(str(made_for))) != mine_dir:
            raise VariantError(f"That `lora eval` report was made for the LoRA recipe in {made_for}, not "
                               f"{rec['name']}'s ({lora.get('path')}): its verdict is about another adapter. Record it "
                               f"in the variant whose recipe that is, or run lora eval with {EVAL_RECIPE_DIR} "
                               f"{lora.get('path')}.")
        verified = True
    elif where and os.path.realpath(os.path.dirname(os.path.expanduser(where))) == mine_dir:
        verified = True
    else:
        verified = False
        notes.append(f"the report names no LoRA recipe folder (lora eval ran without {EVAL_RECIPE_DIR}), so nothing "
                     f"shows it is about this variant's adapter: recorded as unverified")
    settings = report.get("settings") if isinstance(report.get("settings"), dict) else {}
    scored = [p for p in settings.get("packs") or [] if isinstance(p, dict) and p.get("slug")]
    mine = {p.get("key"): p.get("version") for p in rec.get("packs") or []}
    if scored and {p["slug"] for p in scored} != set(mine):
        notes.append(f"the report scored {', '.join(p['slug'] for p in scored)}; the variant is made of "
                     f"{', '.join(mine)}")
    changed = [f"{p['slug']} v{p.get('version')} (the variant has v{mine[p['slug']]})" for p in scored
               if p["slug"] in mine and p.get("version") is not None and p.get("version") != mine[p["slug"]]]
    if changed:
        notes.append("the report scored other pack versions: " + ", ".join(changed))
    if report.get("at") and lora.get("made") and str(report["at"]) < str(lora["made"]):
        notes.append(f"the report ({report['at']}) is older than the LoRA recipe's last remake ({lora['made']}): it "
                     f"may be about an earlier adapter")
    checks = v.get("checks") if isinstance(v.get("checks"), dict) else {}
    side = lambda d: {k: (d or {}).get(k) for k in ("base_url", "url", "model", "lora_scale")  # noqa: E731
                      if (d or {}).get(k) is not None}
    if lora.get("model") == "glm":
        back = f"cd {GLM_REPO_DIR} && ./scripts/variant.sh stock && ./start.sh restart"
        nxt = ("keep serving the variant (scripts/variant.sh status shows it); Vision keeps putting the packs' facts "
               "in front of it too" if keep else f"go back to the stock model: {back}")
    else:
        nxt = ("keep serving the base with --lora (convert_and_serve.sh qwen4 serve); Vision keeps putting the "
               "packs' facts in front of it too" if keep else
               "serve the GGUF without --lora again (your usual llama-server or Spark Swapper card)")
    out = {"at": now_iso(), "method": EXTERNAL, "what": "lora eval", "trained": False, "trained_outside": True,
           "promoted": False, "kept": keep, "reused": False, "gguf": None, "ollama": None, "modelfile": None,
           "llama_server": None, "note": None, "scorecard_id": None,
           "verdict": {"keep": keep, "promote": keep, "reasons": [str(r) for r in v.get("reasons") or []],
                       "checks": {k: c.get("ok") for k, c in checks.items() if isinstance(c, dict)},
                       "from": "lora eval"},
           "eval": {"report": where, "format": report.get("format"), "at": report.get("at"),
                    "mode": report.get("mode"), "base": side(report.get("base")),
                    "adapter": side(report.get("adapter")), "packs": [{"slug": p["slug"], "version": p.get("version")}
                                                                      for p in scored],
                    "private": bool(report.get("private")), "between_sides": settings.get("between_sides")},
           "verified": verified, "lora": lora.get("slug"),
           "base_fingerprint": (rec.get("base") or {}).get("fingerprint"),
           "base_path": (rec.get("base") or {}).get("path"), "pack_versions": mine, "next": nxt, "notes": notes}
    # Only history and outputs: _commit adds them to the recipe as it is on disk, leaving every other field alone.
    recipe = {"history": list(rec.get("history") or []), "outputs": list(rec.get("outputs") or [])}
    starts = (len(recipe["history"]), len(recipe["outputs"]))
    recipe["outputs"].append(out)
    recipe["history"] += [
        {"at": out["at"], "what": f"lora eval recorded: {'keep it' if keep else 'do not keep it'}",
         "report": where, "lora": lora.get("slug"), "verified": verified, "reasons": out["verdict"]["reasons"][:4]}]
    _commit(Path(rec["path"]), recipe, *starts)
    return out


# ====================================================================================================== explain


EXPLAIN_SYSTEM = ("You write clear, friendly, accurate instructions for a Python programmer who makes his own private "
                  "variants of local models with Periscope and Vision. You never invent commands, flags, files or "
                  "results.")
EXPLAIN_PROMPT = """Turn this plan into numbered, step-by-step instructions.

Rules:
- Keep every command exactly as written, character for character, each in its own ```bash block.
- For each step say, in one or two plain sentences, what it does and why, and what to check before going on.
- Mention what is missing or blocked, and what fixes it.
- Don't add commands, flags or files that aren't in the plan. Under 450 words.

PLAN SUMMARY:
{summary}

STEPS (in order, as JSON):
{steps}

MISSING:
{missing}

WARNINGS:
{warnings}
"""


def _commands(p: dict) -> list[str]:
    out = []
    for s in p.get("steps") or []:
        for c in (s.get("command"), s.get("then")):
            if c and c not in out:
                out.append(c)
    return out


def explain(plan_: dict, teacher=None, report: dict | None = None, *, allow_hosted: bool = False) -> str:
    """The plan in words. Without a teacher: its summary. With a teacher (a Teacher, e.g. Teacher.vision("big-model")):
    friendly step-by-step instructions for a Python programmer, written by the teacher from the plan; every command
    in the plan is checked to be there verbatim, and any the teacher dropped or changed are added at the end under
    "Exact commands". On any error (unreachable, empty reply) it falls back to the summary.

    The teacher sees the plan: file paths, pack names and, for a private plan (built from personal copies of books),
    the books' titles. So a private plan is not sent to a teacher outside your machines unless `allow_hosted`; the
    summary is returned instead, and the report says why. Outside your machines is judged as books judges a reader
    of book pages (books._privacy): a non-local URL, a local gateway serving a hosted model name, and a route of
    Vision's local API server that Vision doesn't report as private (it is asked, GET /v1/models: a route it can't
    vouch for counts as hosted). A plan that isn't private is sent with a warning in the report.

    `report`, if given, is filled with {"source": "teacher" | "summary", "error", "missing_commands", "warning",
    "refused" (True when a private plan was kept from a hosted teacher)}."""
    rep = report if report is not None else {}
    rep.update(source="summary", error=None, missing_commands=[], warning=None, refused=False)
    summary = plan_.get("summary") or ""
    if teacher is None:
        return summary
    pv = _teacher_privacy(teacher)
    if not pv["local"]:
        # A Vision route Vision calls hosted (or can't vouch for): books' own words; else why the URL or model is out.
        why = pv.get("warning") if pv.get("vision_route") is not None else _off_machine(pv)
        if plan_.get("private") and not allow_hosted:
            rep["refused"] = True
            rep["error"] = (f"Not sent: this plan is private (built from personal copies of books; it names them and "
                            f"your files), and the teacher is outside your machines ({why}). "
                            f"Use a teacher on your own machines, or pass "
                            f"allow_hosted=True (--allow-hosted) to send it anyway.")
            return summary
        rep["warning"] = ("The plan (file paths, pack names" + (", book titles" if plan_.get("private") else "")
                          + f") went to a teacher outside your machines ({why}).")
    elif pv.get("warning") and plan_.get("private"):
        rep["warning"] = pv["warning"]
    steps = [{k: s.get(k) for k in ("id", "what", "why", "command", "then", "can_run_now", "blocked_by")}
             for s in plan_.get("steps") or []]
    prompt = EXPLAIN_PROMPT.format(summary=summary, steps=json.dumps(steps, indent=1, ensure_ascii=False),
                                   missing="\n".join(f"- {m['what']}" for m in plan_.get("missing") or []) or "- none",
                                   warnings="\n".join(f"- {w}" for w in plan_.get("warnings") or []) or "- none")
    try:
        text = (teacher.ask(prompt, system=EXPLAIN_SYSTEM, max_tokens=1600) or "").strip()
    except Exception as e:  # noqa: BLE001 — any failure falls back to the summary
        rep["error"] = f"{e.__class__.__name__}: {e}"
        return summary
    if not text:
        rep["error"] = "the teacher's reply was empty"
        return summary
    lost = [c for c in _commands(plan_) if c not in text]
    if lost:
        rep["missing_commands"] = lost
        text += ("\n\nExact commands (the instructions above left these out or changed them):\n\n```bash\n"
                 + "\n".join(lost) + "\n```\n")
    rep["source"] = "teacher"
    return text


# ====================================================================================================== HTTP


def _flag(b: dict, key: str, default):
    v = b.get(key, default)
    if v is None or isinstance(v, bool):
        return default if v is None else v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str) and v.strip().lower() in ("true", "yes", "on", "1", "false", "no", "off", "0"):
        return v.strip().lower() in ("true", "yes", "on", "1")
    raise ValueError(f'"{key}" must be true or false (got {v!r})')


def _body(body) -> dict:
    if not isinstance(body, dict):
        raise ValueError(f"The request body must be a JSON object (got {type(body).__name__}).")
    return body


def _body_text(b: dict, key: str, missing: str | None = None) -> str | None:
    """A text field of a request body, stripped; None when absent or empty (ValueError `missing` if it is required).
    ValueError, naming the field, when it isn't text."""
    v = b.get(key)
    if v is None or (isinstance(v, str) and not v.strip()):
        if missing:
            raise ValueError(missing)
        return None
    if not isinstance(v, str):
        raise ValueError(f'"{key}" must be text (got {type(v).__name__}: {v!r})')
    return v.strip()


def _body_packs(b: dict) -> list:
    """The body's "packs": a list of pack names (or {"key"/"id": ...} entries), or one comma-separated string."""
    packs = b.get("packs")
    if isinstance(packs, str):
        packs = [x.strip() for x in packs.split(",") if x.strip()]
    if packs is None or packs == []:
        raise ValueError('Name the packs: "packs": ["godot-4", ...]')
    if not isinstance(packs, list):
        raise ValueError(f'"packs" must be a list of pack names, e.g. ["godot-4"] (got {type(packs).__name__}: '
                         f'{packs!r})')
    out = []
    for item in packs:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
        elif isinstance(item, dict) and any(isinstance(item.get(k), str) and item[k].strip() for k in ("key", "id")):
            out.append(item)
        else:
            raise ValueError(f'Each pack must be a pack name (text) or {{"key": "..."}} (got {item!r})')
    return out


def _body_cfg(b: dict) -> dict | None:
    """The body's "cfg", checked (`_check_cfg`): an object of training settings with numbers where numbers go."""
    return _check_cfg(b.get("cfg")) or None


def _body_teacher(b: dict) -> dict | None:
    t = b.get("teacher")
    if t is None:
        return None
    if not isinstance(t, dict) or not all(isinstance(t.get(k), str) for k in ("base_url", "model", "api_key_env")
                                          if t.get(k) is not None):
        raise ValueError('"teacher" must be an object such as {"base_url": "http://127.0.0.1:11434/v1", "model": '
                         '"qwen3:32b"}')
    return {k: t[k] for k in ("base_url", "model", "api_key_env") if t.get(k)} or None


def _body_lora(b: dict) -> dict:
    """The body's method, external-lora and local-lora fields: {"method", "base_hf", "lora_route", "judge", "full_copy"} (None
    when absent)."""
    return {"method": _body_text(b, "method"), "base_hf": _body_text(b, "base_hf"),
            "lora_route": _body_text(b, "lora_route"),
            "judge": None if b.get("judge") is None else _check_judge(b["judge"]), "full_copy": _flag(b, "full_copy", None)}


def http_plan(body: dict, store: PackStore | None = None, data=None, engine=None) -> dict:
    """POST /variants/plan {"model": path, "packs": [...], "name", "cfg", "teacher": {base_url, model},
    "target_url", "target_model", "register", "method": "compile" | "local-lora" | "retrieval" | "external-lora",
    "base_hf", "lora_route", "judge": {"questions", "godot_tasks"}, "full_copy": true | false}: the plan (see `plan`; `engine`: for the measured
    speed of the model it has open). Fields of the wrong type are refused with a ValueError that names them."""
    b = _body(body)
    model = _body_text(b, "model", 'Name the model file: "model": "/path/to/model.gguf"')
    return plan(model, _body_packs(b), store, name=_body_text(b, "name"), cfg=_body_cfg(b),
                teacher=_body_teacher(b), target_url=_body_text(b, "target_url"),
                target_model=_body_text(b, "target_model"), register=_flag(b, "register", None), data=data,
                engine=engine, **_body_lora(b))


def start_build(E, body: dict, store: PackStore | None = None) -> dict:
    """POST /variants/build {"model", "packs", "name", "cfg", "register" (default: if Ollama is installed), "force":
    false, "recompile": false, "replace": false, "target_url", "target_model", "method", "base_hf", "lora_route",
    "judge", "full_copy"}: a job (jobs.start) running `build` on engine `E`; returns the job at once. Retrieval and external-lora
    builds don't
    hold the model; overlapping builds of one variant merge into its recipe (see `_commit`)."""
    from . import jobs
    b = _body(body)
    model = _body_text(b, "model", 'Name the model file: "model": "/path/to/model.gguf"')
    register, force = _flag(b, "register", None), _flag(b, "force", False)
    recompile, replace = _flag(b, "recompile", False), _flag(b, "replace", False)
    target_url, target_model = _body_text(b, "target_url"), _body_text(b, "target_model")
    p = plan(model, _body_packs(b), store, name=_body_text(b, "name"), cfg=_body_cfg(b), check=False,
             register=register, data=E.data_dir, target_url=target_url, target_model=target_model, **_body_lora(b))
    return jobs.start(E, "variant-build", lambda job: build(E, p, p["name"], register=p["register"], force=force,
                                                            job=job, store=store, recompile=recompile,
                                                            replace=replace),
                      uses_model=p["method"] in TRAINED_HERE)


def start_rebuild(E, slug: str, body: dict, store: PackStore | None = None) -> dict:
    """POST /variants/{slug}/rebuild {"model": the new base file (default: the base it has, to remake it with the
    packs as they are now), "register", "force", "recompile", "cfg", "target_url", "target_model", "method",
    "base_hf", "lora_route", "judge", "full_copy"}: a job running `rebuild` on engine `E`."""
    from . import jobs
    b = _body(body)
    model = _body_text(b, "model")
    get_variant(store, slug)        # NotFound now, not in the job
    register, force = _flag(b, "register", None), _flag(b, "force", False)
    recompile, cfg = _flag(b, "recompile", False), _body_cfg(b)
    target_url, target_model = _body_text(b, "target_url"), _body_text(b, "target_model")
    lora = _body_lora(b)
    if lora["method"] is not None:
        _check_method_name(lora["method"])          # a misspelt method: 400 now, not a failed job
    return jobs.start(E, "variant-rebuild", lambda job: rebuild(E, slug, model, register=register, force=force,
                                                                job=job, store=store, cfg=cfg, recompile=recompile,
                                                                target_url=target_url, target_model=target_model,
                                                                **lora),
                      uses_model=True)


def http_record_eval(slug: str, body: dict, store: PackStore | None = None) -> dict:
    """POST /variants/{slug}/eval {"report": an adapter-eval/1 report (the object `lora eval` returned), the path of
    the JSON it saved, or "latest"}: `record_eval`, the output entry it added. Sync: it only reads the report and writes the
    recipe."""
    b = _body(body)
    report = b.get("report")
    if report is None or (isinstance(report, str) and not report.strip()):
        raise ValueError('Send the `lora eval` report: "report": {...} or "report": "/path/to/eval-....json"')
    if not isinstance(report, (str, dict)):
        raise ValueError(f'"report" must be the report (an object) or the path of its JSON (got '
                         f'{type(report).__name__})')
    return record_eval(slug, report.strip() if isinstance(report, str) else report, store)


# ====================================================================================================== command line


def _cli_cfg(args) -> dict | None:
    try:
        cfg = json.loads(args.cfg) if getattr(args, "cfg", None) else {}
    except ValueError as e:
        raise VariantError(f"--cfg must be a JSON object ({e})") from None
    if not isinstance(cfg, dict):
        raise VariantError("--cfg must be a JSON object")
    for k in CFG_FLAGS:
        v = getattr(args, k, None)
        if v is not None:
            cfg[k] = v
    return cfg or None


def _cli_judge(args) -> dict | None:
    """{"questions", "godot_tasks"} from --questions and --godot-tasks, or None when neither was given."""
    given = {k: getattr(args, k, None) for k in JUDGE}
    return _check_judge(given) if any(v is not None for v in given.values()) else None


def _print(obj, as_json: bool, text: str):
    print(json.dumps(obj, indent=1, ensure_ascii=False, default=str) if as_json else text)


def build_parser() -> argparse.ArgumentParser:
    """The command line of `python -m periscope.packs.variant`."""
    ap = argparse.ArgumentParser(prog=VARIANT_PROG, description="Your own variants of a model: a model file plus "
                                 "knowledge packs, kept as a recipe you can rebuild on a newer base model.")
    ap.add_argument("--packs", action="append", metavar="DIR", help="pack folder(s) (default $KNOWLEDGE_PACKS or "
                    "~/KnowledgePacks)")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def data_flag(p):
        p.add_argument("--data", metavar="DIR", help="Periscope's data folder (default $PERISCOPE_DATA or ~/.periscope)")

    def target_flags(p):
        p.add_argument("--target-url", metavar="URL", help="where the model is served, for the retrieval scoring "
                       f"steps (default {DEFAULT_TARGET_URL}) and, with --method external-lora, the eval and the LoRA "
                       "recipe's server (default: your Spark, SPARK:PORT for Qwen4, SPARK:8888 for GLM, to fill in). "
                       "A user:password@ in it is left out of everything written down")
        p.add_argument("--target-model", metavar="NAME", help="the name that server serves it under (default: the "
                       "model's own name)")

    def train_flags(p):
        p.add_argument("--steps", type=int)
        p.add_argument("--rank", type=int)
        p.add_argument("--alpha", type=float)
        p.add_argument("--lr", type=float)
        p.add_argument("--beta", type=float)
        p.add_argument("--max-len", dest="max_len", type=int)
        p.add_argument("--layers")
        p.add_argument("--probe", type=int)
        p.add_argument("--cfg", help="other training settings as JSON")
        data_flag(p)
        target_flags(p)
        p.add_argument("--no-register", action="store_true", help="write the GGUF only; don't register it with Ollama "
                       "(default: register it if Ollama is installed, or as the recipe says)")
        p.add_argument("--force", action="store_true", help="promote even if the scorecard didn't say it helped")
        p.add_argument("--recompile", action="store_true", help="train afresh even if the last strand would fit")
        lora_flags(p)

    def lora_flags(p):
        p.add_argument("--method", choices=METHODS, help="compile (a model held in memory: Qwen 3.5, Gemma 3, Granite MoE; a new "
                       "model file), local-lora (every other model: an adapter trained here), retrieval, or external-lora (Qwen4, "
                       "GLM-5.3-Flash: a LoRA trained on another machine). Default: what trains the packs in here, else "
                       "retrieval")
        p.add_argument("--questions", type=int, metavar="N", help="local-lora: ask at most N held-out questions to "
                       f"decide (default {JUDGE['questions']}; 0: all of them)")
        p.add_argument("--godot-tasks", dest="godot_tasks", type=int, metavar="N", help="local-lora: and N Godot tasks "
                       f"when a pack is about Godot and Godot 4 is installed (default {JUDGE['godot_tasks']})")
        p.add_argument("--full-copy", dest="full_copy", action="store_true", default=None, help="local-lora: also write the "
                       "whole model as a new file with the adapter built in, for programs that can't load an adapter")
        p.add_argument("--base-hf", metavar="ID_OR_DIR", help="external-lora: the Hugging Face id or folder of the "
                       "16-bit checkpoint the LoRA is trained on (GLM default zai-org/GLM-5.3-Flash)")
        p.add_argument("--lora-route", metavar="ROUTE", help="external-lora: auto, gguf, lora16 or merge (Qwen4); "
                       "cloud (GLM)")

    def plan_flags(p):
        p.add_argument("model")
        p.add_argument("pack", nargs="+")
        p.add_argument("--name")
        target_flags(p)
        data_flag(p)
        p.add_argument("--no-register", action="store_true", help="plan to write the GGUF only (no Ollama)")
        lora_flags(p)

    p = sub.add_parser("inspect", help="what a model file is, how Periscope can train it here, and what that takes")
    p.add_argument("model")
    p = sub.add_parser("plan", help="the steps to make a variant (changes nothing)")
    plan_flags(p)
    p.add_argument("--teacher-url", metavar="URL", help="the teacher that writes tests (default: each pack's)")
    p.add_argument("--teacher-model", metavar="NAME", default="")
    p = sub.add_parser("explain", help="the plan as friendly step-by-step instructions (from the teacher, if given)")
    plan_flags(p)
    p.add_argument("--teacher-url", help="an OpenAI-compatible base URL (e.g. Vision's http://127.0.0.1:8337/v1)")
    p.add_argument("--teacher-model", default="")
    p.add_argument("--allow-hosted", action="store_true", help="send a private plan to a teacher outside your "
                   "machines anyway")
    p = sub.add_parser("build", help="make the variant: train, score and keep (a new model file, or an adapter for a model "
                       "read from its file); record a retrieval variant; or write an external-lora variant's LoRA recipe")
    p.add_argument("pack", nargs="+")
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--replace", action="store_true", help="take over the folder of a variant of another name")
    train_flags(p)
    p = sub.add_parser("rebuild", help="make a variant again on a newer base model (or on its own, with the packs "
                       "as they are now)")
    p.add_argument("slug")
    p.add_argument("--model", help="the new base model file (default: the base it has)")
    train_flags(p)
    sub.add_parser("list", help="every variant")
    p = sub.add_parser("show", help="one variant's recipe")
    p.add_argument("slug")
    p = sub.add_parser("record-eval", help="record a `lora eval` verdict (keep the adapter or not) in an "
                       "external-lora variant")
    p.add_argument("slug")
    p.add_argument("report", metavar="latest|REPORT.json", help="the report `lora eval` saved (it prints the path), "
                   "or latest: the newest eval-<time>.json in the variant's LoRA recipe folder")
    return ap


def main(argv: list[str] | None = None) -> int:
    """`python -m periscope.packs.variant <command>`; returns the exit code (0 done, 1 failed, 2 bad command line,
    3 not found)."""
    from .jobs import NotFound
    from .teacher import Teacher
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as e:
        return int(e.code or 0)
    from . import jobs
    roots = [x for r in args.packs or [] for x in str(r).split(os.pathsep) if x]
    store = jobs.pack_store(roots or None)
    say = lambda s: print(s, file=sys.stderr)  # noqa: E731
    register = False if getattr(args, "no_register", False) else None
    try:
        if args.cmd == "inspect":
            info = inspect_model(args.model)
            _print(info, args.json, inspect_text(info))
        elif args.cmd in ("plan", "explain"):
            teacher = (Teacher(base_url=args.teacher_url, model=args.teacher_model or "")
                       if args.teacher_url else None)
            p = plan(args.model, args.pack, store, name=args.name, target_url=args.target_url,
                     target_model=args.target_model, register=register, data=args.data,
                     teacher=teacher if args.cmd == "plan" else None, method=args.method, base_hf=args.base_hf,
                     lora_route=args.lora_route, judge=_cli_judge(args),
                     full_copy=args.full_copy)
            if args.cmd == "plan":
                text = p["summary"] + "\n\nSteps:\n" + "\n".join(_step_text(s) for s in p["steps"]) + (
                    "\n\nWarnings:\n" + "\n".join(f"  {w}" for w in p["warnings"]) if p["warnings"] else "")
                _print(p, args.json, text)
            else:
                rep = {}
                text = explain(p, teacher, rep, allow_hosted=args.allow_hosted)
                for k in ("error", "warning"):
                    if rep.get(k) and not args.json:
                        print(f"{k}: {rep[k]}", file=sys.stderr)
                _print({"text": text, **rep}, args.json, text)
        elif args.cmd == "build":
            p = plan(args.model, args.pack, store, name=args.name, cfg=_cli_cfg(args), check=False,
                     register=register, data=args.data, target_url=args.target_url, target_model=args.target_model,
                     method=args.method, base_hf=args.base_hf, lora_route=args.lora_route, judge=_cli_judge(args),
                     full_copy=args.full_copy)
            res = build(None, p, args.name, register=p["register"], force=args.force, log=say, store=store,
                        data=args.data, recompile=args.recompile, replace=args.replace)
            _print(res, args.json, _result_text(res))
        elif args.cmd == "rebuild":
            res = rebuild(None, args.slug, args.model, register=register, force=args.force, log=say,
                          store=store, cfg=_cli_cfg(args), data=args.data, recompile=args.recompile,
                          target_url=args.target_url, target_model=args.target_model, method=args.method,
                          base_hf=args.base_hf, lora_route=args.lora_route, judge=_cli_judge(args),
                     full_copy=args.full_copy)
            _print(res, args.json, _result_text(res))
        elif args.cmd == "record-eval":
            out = record_eval(args.slug, args.report, store)
            v = out["verdict"]
            _print(out, args.json, "\n".join([f"{args.slug}: {'keep it' if v['keep'] else 'do not keep it'} "
                                              f"(lora eval, {out['eval'].get('at')})"]
                                             + [f"  {r}" for r in v["reasons"][1:]]
                                             + [f"  note: {n}" for n in out["notes"]] + [f"  next: {out['next']}"]))
        elif args.cmd == "list":
            vs = list_variants(store)
            _print(vs, args.json, "\n".join(
                f"{v['slug']}: " + (v["error"] if v.get("error") else
                                    f"{v['base']['name']} + {', '.join('%s v%s' % (p['key'], p['version']) for p in v['packs'])}"
                                    f" ({v['method']}, {v['builds']} build(s))") for v in vs) or "no variants yet")
        elif args.cmd == "show":
            r = get_variant(store, args.slug)
            _print(r, True, "")
        return 0
    except NotFound as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    except (VariantError, FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 3 if isinstance(e, FileNotFoundError) else 1


def inspect_text(info: dict) -> str:
    """What `inspect` prints: what the file is, how packs can be trained into it here, and the other ways."""
    s, ext = info["supported"], info.get("external_lora")
    lines = [f"{info['name']}: {_model_words(info)}; fingerprint {info['fingerprint']}"]
    if len(info["files"]) > 1:
        lines.append(f"  {len(info['files'])} files, opened together as they are ({_gb(info['size'])})")
    if s["how"] == LOCAL:
        rec = recommend(info)
        lines += [f"train it here: yes, an adapter (--method {LOCAL})", f"  {info['plan_text']}",
                  f"  for a small pack: {local_estimate(info)['text']}", f"recommended: {rec['method']}. {rec['why']}"]
    elif s["compile"]:
        lines.append("train it here: yes, into a new model file (--method compile)")
    else:
        lines += ["train it here: no"] + [f"  {r}" for r in s["reasons"]]
    lines.append("retrieval: " + ("yes (the packs' facts put in front of it in every chat)" if info["retrieval"] else
                                  "no (it doesn't answer in a chat)"))
    if ext:
        lines.append(f"external-lora: yes, trained {ext['train_where']}; then {ext['serve_where']} (--method {EXTERNAL})")
    if info.get("serve_command") and info["retrieval"]:
        lines.append(f"serve it: {info['serve_command']}")
    return "\n".join(lines)


def _step_text(s: dict) -> str:
    """One step of a plan as the command line prints it."""
    tags = [t for t in ("optional" if s.get("optional") else "",
                        f"instead of {s['alternative_to']}" if s.get("alternative_to") else "",
                        "fill in the CAPITALS" if s.get("template") else "") if t]
    return (f"  {'ready ' if s['can_run_now'] else 'later '} {s['id']}: {s['what']}"
            + (f" ({', '.join(tags)})" if tags else "")
            + (f"\n          {s['command']}" if s.get("command") else "")
            + (f"\n          then: {s['then']}" if s.get("then") else "")
            + (f"\n          blocked: {'; '.join(s['blocked_by'])}" if s.get("blocked_by") else "")
            + (f"\n          warning: {s['warning']}" if s.get("warning") else ""))


def _result_text(res: dict) -> str:
    lines = [f"{res['name']} ({res['method']}): {res['path']}"]
    if res.get("lineage"):
        lines.append(f"  new base: {res['lineage']['lineage']} ({res['lineage']['reason']})")
    if res["method"] in TRAINED_HERE:
        done = "reused the last strand" if res["reused"] else "trained an adapter" if res["method"] == LOCAL else "compiled"
        kept = ("KEEP" if res["promoted"] else "DON'T KEEP") if res["method"] == LOCAL else \
            "promoted" if res["promoted"] else "not promoted"
        lines.append(f"  {done}; {kept}")
        for r in (res.get("verdict") or {}).get("reasons") or []:
            lines.append(f"    {r}")
        o = res["output"]
        if o.get("gguf"):
            lines += [f"  GGUF: {o['gguf']}", f"  Modelfile: {o['modelfile']}", f"  serve: {o['llama_server_command']}"]
        if o.get("adapter"):
            lines += [f"  adapter: {o['adapter']}", f"  serve: {o['llama_server_command']}"]
    else:
        lines.append(f"  nothing trained; how to use it: {res['note']}")
    if res["method"] == EXTERNAL and res.get("lora"):
        lines.append(f"  LoRA recipe: {res['lora']['path']} (route {res['lora']['route']}); next:")
        for s in res.get("next_steps") or []:
            lines.append(f"    {s['id']}: {s['what']}" + (f" (instead of {s['alternative_to']})"
                                                           if s.get("alternative_to") else ""))
            lines += [f"      {c}" for c in (s.get("command"), s.get("then")) if c]
        lines += [f"  warning: {w}" for w in res.get("warnings") or []]
    lines += [f"  note: {n}" for n in res.get("notes") or []]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
