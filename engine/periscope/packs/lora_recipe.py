"""A private LoRA recipe: one folder you copy to the DGX Spark (Qwen4, trained on the GGUF you serve) or a rented GPU
box (GLM, or a 16-bit LoRA on Qwen4) to train an adapter on your knowledge packs, and the commands to turn it into
what your server loads. For when another machine should do the work: Periscope trains both models on this computer too
(packs/variant.py, method "local-lora").

    from periscope.packs import lora_recipe
    r = lora_recipe.make_recipe(["godot-4"], model="auto", base_gguf="~/models/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf",
                                base_hf="~/models/Qwen4-35B-A3B")
    r["path"]      # ~/KnowledgePacks/_lora/qwen4-godot-4/
    r["route"]     # 'gguf': Unsloth's training on the GGUF you serve, the route that fits one Spark ('lora16', a
                   # 16-bit LoRA for a rented H200 or 2x H100, is the fallback in r["fallback_route"])
    lora_recipe.list_recipes(store)          # every recipe under the pack roots, newest first
    lora_recipe.get_recipe(store, "qwen4-godot-4")

What the folder holds (written to `<root of the first pack>/_lora/<slug>/`, or `out_dir`):

- `data/`: the packs' training data, written by train_export.export_training (chat conversations as
  {"messages": [...]}, and preference pairs when the packs have corrected answers).
- `train_lora.py`, `convert_and_serve.sh`, `requirements-spark.txt`: copied verbatim from lora_templates/.
  `train_lora.py` is standalone (no Periscope import), so the folder works on a machine without Periscope.
- `parity_check.py` (Qwen4 recipes only), copied verbatim too: transformers against your llama-server on fixed
  prompts (tokenizer ids, greedy tokens, logprobs), PASS or FAIL, to run on the Spark before trusting any
  comparison; the README's step 5 says how.
- `README.md`: README.md.tmpl filled in with your paths: what runs where, the commands, time and memory (each figure
  labelled with where it comes from), how to check it worked.
- `recipe.env`: your paths for convert_and_serve.sh, as shell assignments an exported variable overrides. A remake
  keeps the values you edited there (unless `cfg` or the new base sets them).
- `recipe.json` (format "lora-recipe/1"): the packs and their versions, the base GGUF's fingerprint and architecture
  (read from its header), the route, the hyperparameters, created/updated and a history of remakes.

Where. `_lora` starts with an underscore, which no pack slug can (slugify keeps letters, digits and dashes), so the
recipes can never land inside a pack's folder and travel with that pack's export. Recipes made earlier under
`<root>/lora/` are still listed and remade in place, unless `lora/` is itself a pack. `out_dir` must be a new or empty
folder, or one that already holds a recipe, and not inside a pack.

Which model and route. `model="auto"` reads `general.architecture` from `base_gguf`'s header: `qwen4exp` is Qwen4,
`glm5-next` is GLM-5.3-Flash; without a GGUF, the model type in `base_hf`'s config.json (qwen4_exp, glm5_next) or its
name decides. Other GLMs (glm4, glm4moe, glm-dsa) aren't taken for GLM-5.3-Flash: pass model="glm" with their own
base_hf to use the cloud route anyway. `route="auto"`: Qwen4 with its qwen4exp GGUF -> "gguf" (Unsloth's
GGUF-base training on the quantized file you serve, the route that fits one Spark; never run here), with "lora16"
recorded as the fallback; without a GGUF, "lora16". Why: Qwen4 35B-A3B has ~35B main parameters (~3.8B active per
token) plus ~20.5B Per-Layer N-gram Embedding (PLE) parameters, ~56B in all, ~112 GB in bf16 (QWEN4_SIZE, from
Hugging Face's Qwen4 blog), so a 16-bit LoRA with everything on the GPU needs ~130 GB: more than one DGX Spark (128
GB, shared with the OS) and more than one H100 80GB. "lora16" (a 16-bit LoRA on the Hugging Face checkpoint with
transformers + PEFT, the path run end to end here on a tiny model) is therefore labelled for a rented H200 141GB (or
2x H100), or a box that keeps the PLE table frozen off the GPU (~84 GB, main weights only); the README and a warning
say so. "merge" (the adapter merged into the weights and requantized) only when asked; GLM -> "cloud" (a 16-bit LoRA
on rented GPUs, then merge + EXL3 back on one Spark).

Privacy. Packs built from personal copies of books (pack.holds_personal_copies) are exported for your private
training only: recipe.json says so (`private`, `personal_copies`: each such pack's name once, `notice`) and the
README repeats it. recipe.json also lists the books themselves (`books`: [{"title", "author" when known, "pack"}],
each book once per pack, from the packs' pack.json personal_copies; `book_count`: the different books over all
packs; `books_untitled`: packs that hold personal copies but name no book), the same list as data/manifest.json, so a
consent screen can say which books; neither file leaves your machine, and the README names packs, never titles.
Nothing in the recipe uploads anything: the user copies the folder, and train_lora.py pushes nothing and runs no
trackers.

What was checked where: the folder layout, the README, recipe.json, the architecture read from GGUF headers and the
templates are tested here; train_lora.py was run end to end on a tiny model on CPU, and its Unsloth path against a
stand-in Unsloth. Nothing ran on Qwen4, GLM, a Spark or the real Unsloth: the README labels every step "verified
here", "official docs" or "to check".
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import logging
import math
import os
import re
import shlex
import shutil
from pathlib import Path

from .pack import Pack, PackStore, _atomic_write, holds_personal_copies, now_iso, slugify

logger = logging.getLogger(__name__)

FORMAT = "lora-recipe/1"
TEMPLATES = Path(__file__).resolve().parent / "lora_templates"
TEMPLATE_FILES = ("train_lora.py", "convert_and_serve.sh", "requirements-spark.txt")
QWEN4_TEMPLATE_FILES = ("parity_check.py",)     # copied into Qwen4 recipes only
README_TEMPLATE = "README.md.tmpl"
MODELS = ("qwen4", "glm")
ROUTES = {"qwen4": ("gguf", "lora16", "merge"), "glm": ("cloud",)}
RECIPES_DIR = "_lora"       # under each pack root; no pack slug can start with "_" (see slugify)
LEGACY_DIR = "lora"         # where earlier recipes went: still read (and remade in place) unless it is a pack
ROUTE_TITLES = {
    "gguf": "an attention-only LoRA trained by Unsloth directly on the GGUF you serve, loaded by llama-server with --lora",
    "lora16": "a 16-bit attention-only LoRA on the Hugging Face checkpoint, trained on a rented H200 (or 2x H100), or "
              "with the PLE table offloaded, and loaded by llama-server over the GGUF you serve",
    "merge": "a 16-bit LoRA (trained on a rented H200 or 2x H100, or with the PLE table offloaded) merged into the "
             "weights, converted to GGUF and quantized (no adapter at run time)",
    "cloud": "a 16-bit LoRA trained on rented GPUs, merged into the weights and requantized to EXL3 for one Spark",
}
MODEL_TITLES = {"qwen4": "Qwen4 35B-A3B (~56B with its PLE n-gram table, ~3.8B active per token; llama.cpp arch "
                         "qwen4exp) on one DGX Spark",
                "glm": "GLM-5.3-Flash (320B / 18B active MoE) trained in the cloud, served on one DGX Spark"}
# Defaults, and where each comes from (recorded in recipe.json and the README).
HYPER = {"r": 16, "alpha": 16, "dropout": 0.0, "lr": 2e-4, "epochs": 2, "max_seq": 1024, "batch": 1, "grad_accum": 4,
         "seed": 0, "targets": "attention", "thinking": "off", "train_on": "last"}
HYPER_SOURCES = {
    "targets": "Unsloth's Qwen4 guide (per search results): attention-only LoRA; vision, routed experts and the "
               "engram table frozen",
    "max_seq, batch, grad_accum": "Unsloth's Qwen4 guide (per search results): start at 1,024 tokens, batch 1, "
                                  "gradient accumulation 4",
    "r, alpha, lr": "a third-party rule of thumb: r 16-32, alpha = r, learning rate 2e-4",
}
GLM_HF_DEFAULT = "zai-org/GLM-5.3-Flash"   # the official release (block FP8, per your GLM repo's scripts/config.sh)
GLM53_ARCHS = ("glm5-next",)               # llama.cpp's architecture name for GLM-5.3-Flash (gguf-py constants)
MODEL_ARCHS = {"qwen4": ("qwen4exp",), "glm": GLM53_ARCHS}   # what model_for_arch maps to each model (for messages)
GLM53_MODEL_TYPES = ("glm5_next",)         # transformers' model_type for it (your GLM repo's prepare.sh checks this)
_GLM53_NAME = re.compile(r"glm[-_ ]?5[._-]?3", re.I)
QWEN4_GGUF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"   # what Spark Swapper serves (its catalog.json)
# Qwen4 35B-A3B's size, in billions of parameters and GB: main_b, active_b (per token) and ple_b from the source below;
# bf16_gb = 56B x 2 bytes; lora16_gb = bf16 weights + activations, gradients of the LoRA and its optimizer state with
# everything on one GPU; lora16_ple_off_gb = the same with the PLE table kept off the GPU (35B x 2 bytes + ~14 GB).
QWEN4_SIZE = {"main_b": 35, "active_b": 3.8, "ple_b": 20.5, "total_b": 56, "bf16_gb": 112, "lora16_gb": 130,
              "lora16_ple_off_gb": 84, "spark_gb": 128}
QWEN4_SIZE_SOURCE = ("Hugging Face's Qwen4 blog (https://raw.githubusercontent.com/huggingface/blog/main/qwen4.md, "
                     "line 21: ~35B main parameters, ~3.8B active per token, ~20.5B PLE parameters, ~56B total; it "
                     "serves the BF16 checkpoint on one H200 141GB, and its LoRA example runs on an h200x2 job)")
QWEN4_RENTED = "a rented H200 141GB (or 2x H100 80GB)"
# Files that never go to a rented box (the same list as cloud_train.HOME_ONLY_FILES): book titles and pack names
# (data/manifest.json, recipe.json), the held-out tests and dropped rows. Training reads none of them.
HOME_ONLY = ("data/manifest.json", "data/heldout.json", "data/dropped.jsonl", "recipe.json")
# What a copy to a rented box leaves out: HOME_ONLY plus the recipe's notes and Spark-side files, which training never
# reads (README.md names your packs and folders; recipe.env holds your paths; convert_and_serve.sh runs on the Spark
# after the adapter is back). The same set as cloud_providers.ssh.LOCAL_DATA_FILES, so copying it yourself sends no
# more than `lora cloud submit` over ssh would.
RENTED_KEEP_HOME = HOME_ONLY + ("README.md", "recipe.env", "convert_and_serve.sh")
SERVER_DEFAULTS = {"qwen4": ("http://SPARK:PORT/v1", "qwen4-35b-a3b"), "glm": ("http://SPARK:8888/v1", "GLM-5.3-Flash")}
TARGET_NAMES = ("q_proj, k_proj, v_proj, o_proj, qkv_proj, in_proj_qkv, in_proj_z, out_proj, and MLA's q_a_proj, "
                "q_b_proj, kv_a_proj_with_mqa, kv_b_proj")
PERSONAL_NOTICE = ("Holds material from personal copies of books: exported for the owner's private training only. "
                   "Keep the data, the adapter and any merged model on your own machines (or a rented box, deleted "
                   "afterwards); don't share or upload them.")


class RecipeError(ValueError):
    pass


# ====================================================================================== the base model


def gguf_header(path) -> dict:
    """What the recipe needs from a GGUF's header: its architecture, name, whether it stores Qwen4's fused
    attn_qkv_gate tensors, every kind of fused tensor `lora fuse` handles that it stores (`fused_kinds`:
    attn_qkv_gate, ssm_beta_alpha, the mHC hc_*_down_inject pairs, attn_qkv from convert_hf_to_gguf.py --fuse-qkv;
    None when lora_fuse couldn't read it), and the tensor count. Opens every part of a split model; reads no tensor
    data."""
    from ..gguf_io import GGUFSet
    with GGUFSet.open(path) as g:
        names = list(g.tensors)
        info = {"arch": str(g.arch() or ""), "name": g.field("general.name", None),
                "fused_qkv_gate": any(n.endswith("attn_qkv_gate.weight") for n in names),
                "n_tensors": len(names), "files": [str(p) for p in g.paths]}
    try:
        from .lora_fuse import inspect_base
        info["fused_kinds"] = sorted({f["kind"] for f in inspect_base(path)["fused"]})
    except Exception as e:  # noqa: BLE001 - unknown: the script's FUSE=auto finds out on the machine that runs it
        logger.debug("lora_fuse couldn't inspect %s: %s", path, e)
        info["fused_kinds"] = None
    return info


def model_for_arch(arch: str) -> str | None:
    """'qwen4' for llama.cpp's qwen4exp, 'glm' for glm5-next (GLM-5.3-Flash), else None. Other GLM architectures
    (glm4, glm4moe, glm-dsa: GLM-4.x, GLM-5.2) are None too: the GLM route's defaults (the zai-org/GLM-5.3-Flash
    checkpoint, its FP8 loading, the EXL3 requantization for your Spark repo) are GLM-5.3-Flash's."""
    a = (arch or "").lower()
    if a == "qwen4exp" or a.startswith("qwen4"):
        return "qwen4"
    if a in GLM53_ARCHS:
        return "glm"
    return None


def _model_for_type(mt: str | None) -> str | None:
    m = (mt or "").lower()
    if m.startswith("qwen4"):
        return "qwen4"
    if m in GLM53_MODEL_TYPES:
        return "glm"
    return None


def _hf_model_type(base_hf: str | None) -> str | None:
    if not base_hf:
        return None
    cfg = Path(base_hf).expanduser() / "config.json"
    if cfg.is_file():
        try:
            c = json.loads(cfg.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return str(c.get("model_type") or (c.get("text_config") or {}).get("model_type") or "")
    return None


_OTHER_GLM = ("is a GLM, but not GLM-5.3-Flash ({want}): the GLM route's defaults are GLM-5.3-Flash's. For another "
              "GLM, pass model='glm' with base_hf, the Hugging Face checkpoint of the model you serve")


def detect_model(base_gguf_info: dict | None, base_hf: str | None) -> tuple[str | None, str]:
    """Which model the recipe is for ('qwen4', 'glm' or None), and how that was decided."""
    if base_gguf_info and base_gguf_info.get("arch"):
        arch = base_gguf_info["arch"]
        m = model_for_arch(arch)
        if m:
            return m, f"general.architecture {arch!r} in the GGUF's header"
        if arch.lower().startswith("glm"):
            return None, f"the GGUF's architecture {arch!r} " + _OTHER_GLM.format(want="glm5-next")
        return None, f"the GGUF's architecture {arch!r} is neither Qwen4 (qwen4exp) nor GLM-5.3-Flash (glm5-next)"
    mt = _hf_model_type(base_hf)
    if mt:
        m = _model_for_type(mt)
        if m:
            return m, f"model_type {mt!r} in {base_hf}/config.json"
        if mt.lower().startswith("glm"):
            return None, f"model_type {mt!r} in {base_hf}/config.json " + _OTHER_GLM.format(want="glm5_next")
        return None, f"model_type {mt!r} in {base_hf}/config.json is neither Qwen4 nor GLM-5.3-Flash"
    low = (base_hf or "").lower()
    if "qwen4" in low:
        return "qwen4", f"'qwen4' in the base's name ({base_hf})"
    if _GLM53_NAME.search(low):
        return "glm", f"'GLM-5.3' in the base's name ({base_hf})"
    if "glm" in low:
        return None, f"the base's name ({base_hf}) " + _OTHER_GLM.format(want="GLM-5.3")
    return None, "no GGUF header, config.json or name to tell from"


def _glm53(gguf_info: dict | None, base_hf: str | None) -> tuple[bool, str]:
    """Whether a GLM recipe's base is GLM-5.3-Flash, and what said so. With nothing to go on, the default base
    (zai-org/GLM-5.3-Flash) is."""
    if gguf_info and gguf_info.get("arch"):
        a = gguf_info["arch"]
        return a.lower() in GLM53_ARCHS, f"the GGUF's architecture {a!r}"
    mt = _hf_model_type(base_hf)
    if mt:
        return mt.lower() in GLM53_MODEL_TYPES, f"model_type {mt!r} in base_hf's config.json"
    if base_hf:
        return bool(_GLM53_NAME.search(str(base_hf))), f"the base's name ({base_hf})"
    return True, f"the default base, {GLM_HF_DEFAULT}"


def choose_route(model: str, route: str, base_gguf_info: dict | None, gguf_elsewhere: bool = False
                 ) -> tuple[str, str | None, str]:
    """(route, fallback route or None, why).

    Qwen4 with a qwen4exp GGUF defaults to "gguf" (Unsloth's training on the quantized file you serve, which fits one
    Spark; never run anywhere yet), with "lora16" as the fallback: a 16-bit LoRA needs ~130 GB with everything on the
    GPU (QWEN4_SIZE), so it is for a rented H200 (or 2x H100), or a box that keeps the PLE table off the GPU. Without a
    GGUF the only route left is "lora16". Asking for "lora16" makes "gguf" its fallback when there is a GGUF.
    `gguf_elsewhere`: a GGUF was given that isn't on this machine (it lives on the Spark), so its header couldn't be
    read: it counts as the qwen4exp GGUF you serve."""
    allowed = ROUTES[model]
    has_gguf = bool(base_gguf_info and str(base_gguf_info.get("arch") or "").lower() == "qwen4exp") or \
        (model == "qwen4" and gguf_elsewhere and not base_gguf_info)
    if route != "auto":
        if route not in allowed:
            raise RecipeError(f"route {route!r} doesn't fit {model}: use one of {', '.join(allowed)} (or auto)")
        fallback = "lora16" if route == "gguf" else ("gguf" if route == "lora16" and has_gguf else None)
        return route, fallback, "asked for"
    if model == "glm":
        return "cloud", None, "with an outside trainer GLM needs a 16-bit LoRA (~640 GB of bf16 weights), which one Spark can't hold"
    z = QWEN4_SIZE
    sizes = (f"Qwen4 35B-A3B is ~{z['total_b']}B parameters with its PLE n-gram table (~{z['bf16_gb']} GB in bf16), so "
             f"a 16-bit LoRA with everything on the GPU needs ~{z['lora16_gb']} GB: more than one DGX Spark "
             f"({z['spark_gb']} GB, shared with the OS)")
    if has_gguf:
        return "gguf", "lora16", (f"{sizes}. Unsloth's training on the quantized GGUF you serve fits the Spark; the "
                                  f"16-bit route is the fallback for {QWEN4_RENTED}, or with the PLE table offloaded "
                                  f"(~{z['lora16_ple_off_gb']} GB)")
    return "lora16", None, (f"no Qwen4 GGUF given, so the 16-bit route on the Hugging Face checkpoint. {sizes}: train "
                            f"it on {QWEN4_RENTED}, or with the PLE table offloaded (~{z['lora16_ple_off_gb']} GB), "
                            f"or pass base_gguf (the GGUF you serve) for the route that trains on the Spark")


# ====================================================================================== rendering


def render(template: str, values: dict, flags: dict) -> str:
    """Fill a README template: `{{name}}` from `values`; lines between `<!--if:flag-->` and `<!--end:flag-->`
    (or `<!--if:!flag-->` ... `<!--end:!flag-->`) kept only when the flag is set (unset). Raises RecipeError for a
    placeholder with no value or an unbalanced block, so a README never ships half-filled."""
    out, stack = [], []
    for n, line in enumerate(template.splitlines(), 1):
        m = re.fullmatch(r"\s*<!--(if|end):(!?)([a-z_0-9]+)-->\s*", line)
        if m:
            kind, neg, name = m.groups()
            if kind == "if":
                stack.append((neg + name, bool(flags.get(name)) != bool(neg)))
            else:
                if not stack or stack[-1][0] != neg + name:
                    raise RecipeError(f"README template line {n}: <!--end:{neg}{name}--> doesn't close the open block")
                stack.pop()
            continue
        if all(active for _, active in stack):
            out.append(line)
    if stack:
        raise RecipeError(f"README template: block {stack[-1][0]!r} is never closed")
    text = "\n".join(out) + "\n"
    missing = sorted(set(re.findall(r"\{\{([a-z_0-9]+)\}\}", text)) - set(values))
    if missing:
        raise RecipeError(f"README template: no value for {', '.join(missing)}")
    text = re.sub(r"\{\{([a-z_0-9]+)\}\}", lambda mm: str(values[mm.group(1)]), text)
    return re.sub(r"\n{3,}", "\n\n", text)


def _sh(v) -> str:
    """Quoted for a shell, except a leading ~/ (left for the shell to expand) when the rest needs no quoting."""
    s = str(v)
    if s.startswith("~/") and shlex.quote(s[2:]) == s[2:]:
        return s
    return shlex.quote(s)


def _num(v) -> str:
    """2e-4 rather than 0.0002; 2 rather than 2.0."""
    if isinstance(v, float) and 0 < abs(v) < 1e-3:
        m, e = f"{v:.3e}".split("e")
        return f"{m.rstrip('0').rstrip('.')}e{int(e)}"
    return f"{v:g}" if isinstance(v, float) else str(v)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _env_path(p: str) -> tuple[str, bool]:
    """(value, expand) for recipe.env: "~/x" becomes "$HOME/x", expanded on the machine that runs the script."""
    rest = p[2:]
    if p.startswith("~/") and not any(c in rest for c in '"$`\\'):
        return f"$HOME/{rest}", True
    return str(Path(p).expanduser()), False


def _abs_local(p: str, what: str, warnings: list, hub_id_ok: bool = False) -> str:
    """A relative local path made absolute: the recipe's scripts run from the recipe folder, so a path relative to
    where you made the recipe would be read from the wrong place (and train_lora.py would take a missing folder for a
    Hugging Face id). "~/..." and absolute paths stay as given. With `hub_id_ok`, a value that isn't a folder here and
    doesn't start with "." is a Hugging Face id and stays as given. A relative path that isn't on this machine stays
    as given, with a warning."""
    if not p or p.startswith("~") or Path(p).is_absolute():
        return p
    if Path(p).exists():
        return os.path.abspath(p)
    if hub_id_ok and not p.startswith("."):
        return p
    warnings.append(f"{what} {p!r} is a relative path that isn't on this machine: the recipe's scripts run from the "
                    f"recipe folder, so they would look for it there. Give an absolute path, or one starting with ~/")
    return p


def _looks_local(p: str) -> bool:
    """A filesystem path rather than a Hugging Face id (org/name)."""
    return p.startswith(("/", "~", ".")) or Path(p).expanduser().is_dir()


def _cmd(parts: list) -> str:
    """A shell command over several lines (backslash continuations), each option with its value on one line."""
    lines, cur = [], []
    for p in parts:
        if isinstance(p, str) and p.startswith("--") and cur:
            lines.append(" ".join(cur))
            cur = []
        cur.append(p)
    if cur:
        lines.append(" ".join(cur))
    return " \\\n    ".join(lines)


# ====================================================================================== the recipe


def _resolve_packs(packs, store: PackStore) -> list[Pack]:
    if isinstance(packs, (str, Pack)):
        packs = [packs]
    out = []
    for p in packs or []:
        if isinstance(p, Pack):
            out.append(p)
        elif isinstance(p, str):
            for part in [s.strip() for s in p.split(",") if s.strip()]:
                out.append(store.get(part))
        else:
            raise RecipeError(f"not a pack: {p!r}")
    if not out:
        raise RecipeError("a recipe needs at least one pack")
    seen, uniq = set(), []
    for p in out:
        if p.id not in seen:
            seen.add(p.id)
            uniq.append(p)
    return uniq


def _root_of(pack: Pack, store: PackStore) -> Path:
    """The pack root (a PackStore root) that holds `pack`."""
    pp = pack.path.resolve()
    for r in store.roots:
        try:
            pp.relative_to(r.resolve())
            return r
        except ValueError:
            continue
    return pack.path.parent


def _holds_personal(pack: Pack) -> bool:
    return holds_personal_copies(pack.meta)


def _has_pairs(packs: list[Pack]) -> bool:
    return any((b.get("rejected") or "").strip() for p in packs for b in p.behaviours())


def _export(packs: list[Pack], data_dir: Path, opts: dict, store: PackStore, report: dict):
    """Write data/ with train_export.export_training, passing only the options it takes."""
    try:
        train_export = importlib.import_module(".train_export", __package__)
    except ImportError as e:
        raise RecipeError("Periscope's training export (periscope/packs/train_export.py) isn't available in this "
                          f"build ({e}), and the recipe needs it to write data/. Update Periscope, or run "
                          "`python -m periscope.packs export-training` once it exists.") from None
    fn = getattr(train_export, "export_training", None)
    if fn is None:
        raise RecipeError("periscope/packs/train_export.py has no export_training()")
    params = inspect.signature(fn).parameters
    kw = {k: v for k, v in opts.items() if k in params}
    for k in ("store", "report"):
        if k in params:
            kw[k] = store if k == "store" else report.setdefault("export", {})
    skipped = sorted(k for k, v in opts.items() if k not in params and v not in (None, False, True))
    if skipped:
        report.setdefault("notes", []).append(f"export_training takes no {', '.join(skipped)}: not passed")
    try:
        return fn(packs, data_dir, **kw)
    except (RuntimeError, ValueError) as e:     # e.g. nothing confirmed to train on: say where it came from
        raise RecipeError(f"The training export failed: {e}") from e


def _export_summary(exported) -> dict | None:
    """The part of the export's manifest worth keeping in recipe.json (the whole one is data/manifest.json)."""
    if not isinstance(exported, dict):
        return None
    keep = {k: exported[k] for k in ("format", "counts", "private", "privacy", "personal_copy_packs", "book_count",
                                     "books", "books_untitled", "local_only") if k in exported}
    dropped = exported.get("dropped")
    if isinstance(dropped, dict):
        keep["dropped"] = {k: v for k, v in dropped.items() if not isinstance(v, list)}
    if exported.get("warnings"):
        keep["warnings"] = list(exported["warnings"])[:20]
    keep["manifest"] = "data/manifest.json" if exported.get("format") else None
    return _plain(keep)


def _books(packs: list[Pack], exported) -> dict:
    """{"books": [{"title", "author"?, "pack"}], "book_count", "books_untitled"} for recipe.json: the export's own
    list (train_export.books_of, also in data/manifest.json) when it has one, else the same read from the packs'
    pack.json personal_copies here (each book once per pack; book_count counts different books over all packs)."""
    if isinstance(exported, dict) and isinstance(exported.get("books"), list):
        return {"books": _plain(exported["books"]), "book_count": int(exported.get("book_count") or 0),
                "books_untitled": list(exported.get("books_untitled") or [])}
    books, untitled, distinct = [], [], set()
    for p in packs:
        seen = set()
        for c in (p.meta.get("personal_copies") if isinstance(p.meta, dict) else None) or []:
            title = " ".join(str(c.get("title") or "").split()) if isinstance(c, dict) else ""
            if not title:
                continue
            author = " ".join(str(c.get("author") or "").split())
            key = (title.casefold(), author.casefold())
            if key in seen:
                continue
            seen.add(key)
            distinct.add(key)
            books.append({"title": title, **({"author": author} if author else {}), "pack": p.slug})
        if not seen and _holds_personal(p):
            untitled.append(p.slug)
    return {"books": books, "book_count": len(distinct), "books_untitled": untitled}


def _jsonl_count(path: Path) -> int:
    with open(path, encoding="utf-8", errors="replace") as f:
        return sum(1 for line in f if line.strip())


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _data_files(data_dir: Path) -> dict:
    out = {}
    for p in sorted(data_dir.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(data_dir))
            out[rel] = {"bytes": p.stat().st_size, "sha256": _sha256(p)}
            if p.suffix == ".jsonl":
                out[rel]["rows"] = _jsonl_count(p)
    return out


def _plain(x):
    """JSON-safe copy (an export manifest may hold Paths or sets)."""
    return json.loads(json.dumps(x, default=lambda o: sorted(o) if isinstance(o, set) else str(o)))


def _fingerprint(path: Path, report: dict) -> dict | None:
    try:
        from .fingerprint import fingerprint, signature_fields
        fp = fingerprint(str(path))
        sig = signature_fields(fp) or {}
        return {"id": fp.get("id"), "arch": fp.get("arch"), "quantization": fp.get("quantization"),
                "n_params": fp.get("n_params"), "signature": sig, "notes": fp.get("notes") or []}
    except Exception as e:  # noqa: BLE001 — the recipe still works without one; say so
        report.setdefault("notes", []).append(f"couldn't fingerprint {path.name}: {type(e).__name__}: {e}")
        return None


def _pack_folder_above(d: Path) -> Path | None:
    """The knowledge-pack folder (one with pack.json) that holds `d`, `d` itself included, or None."""
    d = d.expanduser().resolve()
    for q in (d, *d.parents):
        if (q / "pack.json").is_file():
            return q
    return None


def _legacy_ok(root: Path) -> bool:
    """Whether `<root>/lora` may be read as a folder of recipes: it isn't a pack."""
    return not (root / LEGACY_DIR / "pack.json").exists()


def _default_dir(root: Path, slug: str) -> Path:
    """`<root>/_lora/<slug>`, or the folder an earlier version made at `<root>/lora/<slug>` (so a remake stays in
    place), unless `<root>/lora` is a pack."""
    legacy = root / LEGACY_DIR / slug
    if _legacy_ok(root) and _load(legacy) is not None and not (root / RECIPES_DIR / slug).exists():
        return legacy
    return root / RECIPES_DIR / slug


def _check_folder(rdir: Path) -> dict:
    """The folder's earlier recipe.json ({} for a new or empty folder). Raises RecipeError for a folder that holds
    other things (a project, a pack) so make_recipe never deletes or overwrites files it didn't write there."""
    pack = _pack_folder_above(rdir)
    if pack is not None:
        raise RecipeError(f"{rdir} is inside the knowledge pack folder {pack}: exporting that pack would carry this "
                          f"recipe's training data with it. Pick a folder outside any pack (the default is "
                          f"<pack root>/{RECIPES_DIR}/<slug>).")
    if not rdir.exists():
        return {}
    if not rdir.is_dir():
        raise RecipeError(f"{rdir} exists and isn't a folder")
    rj = rdir / "recipe.json"
    if rj.is_file():
        old = _load(rdir)
        if old is None:
            raise RecipeError(f"{rj} isn't a Periscope LoRA recipe (no readable recipe.json of format lora-recipe/*), "
                              f"so nothing in {rdir} is overwritten. Pick another folder, or move that file away.")
        return old
    if any(rdir.iterdir()):
        raise RecipeError(f"{rdir} already holds files and isn't a LoRA recipe folder (no recipe.json): pick a new or "
                          f"empty folder, so nothing of yours is overwritten.")
    return {}


def _clear_data(data_dir: Path, old: dict) -> list[str]:
    """Remove the data files the earlier recipe.json lists (what the export wrote); keep anything else in data/ and
    return it (relative paths)."""
    listed = set(((old.get("data") or {}).get("files") or {}))
    kept = []
    if data_dir.is_dir():
        for f in sorted(data_dir.rglob("*")):
            if f.is_file() or f.is_symlink():
                rel = str(f.relative_to(data_dir))
                if rel in listed:
                    f.unlink()
                else:
                    kept.append(rel)
        for d in sorted((q for q in data_dir.rglob("*") if q.is_dir()), key=lambda q: len(q.parts), reverse=True):
            if not any(d.iterdir()):
                d.rmdir()
    return kept


# recipe.env lines: `[[ -n "${NAME:-}" ]] || NAME=VALUE` (what Periscope writes), or a plain `NAME=VALUE`.
_ENV_LINE = re.compile(r'^\s*(?:\[\[\s+-n\s+"\$\{\w+:-\}"\s+\]\]\s+\|\|\s+)?(?:export\s+)?([A-Za-z_]\w*)=(.*)$')


def _read_env(path: Path) -> dict[str, tuple[str, str]]:
    """{NAME: (raw value text, whole line)} for every assignment in an existing recipe.env (the last one wins)."""
    out = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return out
    for line in lines:
        if line.lstrip().startswith("#"):
            continue
        m = _ENV_LINE.match(line)
        if m:
            out[m.group(1)] = (m.group(2), line)
    return out


def _train_cmd(kind: str, *, gguf_shown, base_hf_s: str, engine: str, model: str, base_hf, data_args: list,
               hyper_args: list) -> tuple[str, list]:
    """(command, model arguments) for route kind "gguf" (Unsloth on the GGUF) or "16bit" (the Hugging Face base)."""
    if kind == "gguf":
        model_args = ["--gguf", _sh(gguf_shown or "SERVED_GGUF"), "--engine", "unsloth", "--tokenizer", _sh(base_hf_s)]
        precision = []
    else:
        model_args = ["--base", _sh(base_hf_s), "--engine", engine]
        if model == "glm" and str(base_hf) == GLM_HF_DEFAULT:
            model_args.append("--dequantize-fp8")   # the official release is block FP8
        precision = ["--bf16"]
    return _cmd(["python", "train_lora.py", *model_args, *data_args, "--out", "adapter", *hyper_args, *precision]), \
        model_args


def make_recipe(packs, out_dir=None, *, model: str = "auto", base_gguf=None, base_hf=None, route: str = "auto",
                store: PackStore | None = None, cfg: dict | None = None, report: dict | None = None) -> dict:
    """Write a private LoRA recipe folder for `packs` and return its recipe.json (plus "path").

    - `packs`: Pack objects, or ids/slugs/names (a comma-separated string works) found in `store` (default
      PackStore()).
    - `out_dir`: where to write it; default `<root of the first pack>/_lora/<slug>/`. It must be new, empty or a
      recipe folder already, and not inside a pack (RecipeError otherwise: nothing of yours is overwritten). Making a
      recipe again in the same folder refreshes data/ (only the files the export wrote before; others are kept),
      the templates and the README, keeps `created`, adds a history line, and keeps the values you edited in
      recipe.env unless `cfg` or the new base sets them; files you made there (adapter/, merged/, eval reports) are
      left alone.
    - `model`: "auto", "qwen4" or "glm". `base_gguf`: the GGUF you serve (any part of a split model): its header gives
      the architecture and whether it has Qwen4's fused attn_qkv_gate tensors, and it is fingerprinted. A path that
      doesn't exist here (it lives on the Spark) is recorded as given. `base_hf`: the Hugging Face id or folder of
      the 16-bit checkpoint (Qwen4: its config.json is what llama.cpp's LoRA converter reads; GLM: the weights
      the adapter is trained on and merged into; default zai-org/GLM-5.3-Flash, and required for a GLM that isn't
      GLM-5.3-Flash). A relative path in either (a file or folder that is here) is made absolute, since the
      recipe's scripts run from the recipe folder; "~/..." stays as given, and a relative path that isn't here is
      kept with a warning. A `model` given whose architecture the GGUF (or base_hf's config.json) doesn't have is a
      warning; base_hf and the GGUF disagreeing about it is a RecipeError. `route`: "auto", or one of "gguf",
      "lora16", "merge" (Qwen4) and "cloud" (GLM).
    - `cfg`: overrides. Hyperparameters (r, alpha, dropout, lr, epochs, max_seq, batch, grad_accum, seed, targets,
      thinking, train_on, engine); export options (prefs: True/False/"auto" = when the packs hold corrected
      answers; replay: a JSONL of general conversations to mix in; facts: False leaves facts out; system: a system
      prompt); paths (llama_cpp_dir, server_args, served_model, server_url, glm_repo, exllamav3_dir, target_host,
      exl3_bits, exl3_head_bits, quant_type); `slug`; `by` (who made it, for the history).
    - `report`: a dict filled with notes and warnings as it goes.

    Raises RecipeError (a ValueError) when the model can't be told or doesn't fit the route, when the folder isn't
    safe to write, and when the training export is missing or fails.
    """
    report = report if report is not None else {}
    notes, warnings = report.setdefault("notes", []), report.setdefault("warnings", [])
    store = store or PackStore()
    cfg = dict(cfg or {})
    packs = _resolve_packs(packs, store)
    if model not in ("auto",) + MODELS:
        raise RecipeError(f"model must be auto, qwen4 or glm, not {model!r}")

    # Relative paths become absolute here: the scripts run from the recipe folder, not from where you are now.
    if base_gguf:
        base_gguf = _abs_local(str(base_gguf), "base_gguf", warnings)
    if base_hf:
        base_hf = _abs_local(str(base_hf), "base_hf", warnings, hub_id_ok=True)
    gguf_info, fp = None, None
    gguf_path = Path(base_gguf).expanduser() if base_gguf else None      # read here
    gguf_shown = str(base_gguf) if base_gguf else None                  # as given: ~/ stays portable
    if gguf_path is not None:
        if gguf_path.is_file():
            gguf_info = gguf_header(gguf_path)
            fp = _fingerprint(gguf_path, report)
        else:
            notes.append(f"{gguf_path} isn't on this machine: recorded as given, without its header or fingerprint")
    detected, how = detect_model(gguf_info, str(base_hf) if base_hf else None)
    if model == "auto":
        if not detected and gguf_info and gguf_info.get("arch"):
            raise RecipeError(f"There is no recipe for training this model on another machine: {how}, and those two are the "
                              f"only ones a DGX Spark or rented GPUs are set up for here. Train it on this computer instead: "
                              f"make a variant of it (`python -m periscope.packs variant build`, method local-lora), which writes a LoRA "
                              f"adapter for llama-server.")
        if not detected:
            raise RecipeError(f"Couldn't tell which model this is for ({how}). Pass model='qwen4' or model='glm'.")
        model = detected
    elif detected and detected != model:
        raise RecipeError(f"model={model!r}, but the base looks like {detected} ({how})")
    hf_type = _hf_model_type(str(base_hf)) if base_hf else None
    hf_model = _model_for_type(hf_type)
    garch = (gguf_info or {}).get("arch")
    if gguf_info and hf_type and hf_model != model:
        if model_for_arch(garch) == model:
            raise RecipeError(f"base_hf's config.json says model_type {hf_type!r}, which doesn't match the GGUF's "
                              f"architecture {garch!r} ({model}): the adapter has to be trained on the model you "
                              f"serve")
        raise RecipeError(f"base_hf's config.json says model_type {hf_type!r} and the GGUF's architecture is "
                          f"{garch!r}: neither is {model}, which model={model!r} asks for. The adapter has to be "
                          f"trained on the model you serve: give that model's GGUF and checkpoint")
    if gguf_info and model_for_arch(garch) != model:
        # model was given and the GGUF isn't of that model's architecture (detect_model knew neither)
        warnings.append(f"model={model!r}, but the GGUF's architecture is {garch!r}, not "
                        f"{' or '.join(MODEL_ARCHS[model])}: the recipe's {model} settings (target modules, the "
                        f"fuse step, the server and EXL3 steps) are {model}'s and may not fit it. Check that "
                        f"base_gguf is the GGUF you serve. There are recipes for Qwen4 and GLM-5.3-Flash only; any other "
                        f"model is trained on this computer (`python -m periscope.packs variant build`, method local-lora)")
    elif not gguf_info and hf_type and hf_model != model:
        warnings.append(f"model={model!r}, but base_hf's config.json says model_type {hf_type!r}, not "
                        f"{model}'s: the recipe's {model} settings may not fit it. Check that base_hf is the model "
                        f"you serve")
    route, fallback, route_why = choose_route(model, route, gguf_info,
                                              gguf_elsewhere=gguf_path is not None and gguf_info is None)
    if route == "gguf" and gguf_path is None:
        raise RecipeError("route 'gguf' trains on the GGUF you serve: pass base_gguf")
    glm53, glm53_how = (_glm53(gguf_info, str(base_hf) if base_hf else None) if model == "glm" else (None, ""))
    if model == "glm" and not glm53:
        if not base_hf:
            raise RecipeError(f"This base isn't GLM-5.3-Flash ({glm53_how}), whose checkpoint the GLM route defaults "
                              f"to. Pass base_hf: the Hugging Face id or folder of the model you serve, so the adapter "
                              f"is trained on that model.")
        warnings.append(f"The base isn't GLM-5.3-Flash ({glm53_how}): training and the merge work for any GLM "
                        f"transformers loads, but the README's EXL3 settings and your GLM repo's start.sh are "
                        f"GLM-5.3-Flash's: check that exllamav3 and your server take this model.")
    if model == "glm" and not base_hf:
        base_hf = GLM_HF_DEFAULT
        notes.append(f"base_hf defaulted to {GLM_HF_DEFAULT}, the official release. Per your GLM repo's "
                     f"scripts/config.sh it is block FP8 (~306 GiB): a 16-bit LoRA needs it in bf16 (~640 GB)")

    if model == "qwen4" and route in ("lora16", "merge"):
        z = QWEN4_SIZE
        warnings.append(f"route {route!r} trains a 16-bit LoRA: ~{z['lora16_gb']} GB with everything on the GPU "
                        f"(~{z['total_b']}B parameters with the PLE table, ~{z['bf16_gb']} GB in bf16), which doesn't "
                        f"fit one DGX Spark ({z['spark_gb']} GB, shared with the OS) or one H100 80GB. Train it on "
                        f"{QWEN4_RENTED}, or on a box that keeps the PLE table off the GPU (~{z['lora16_ple_off_gb']} "
                        f"GB); on the Spark use route 'gguf' (pass base_gguf)")
    hyper = {k: cfg.get(k, v) for k, v in HYPER.items()}
    engine = cfg.get("engine") or ("unsloth" if route == "gguf" else "peft")
    if route == "gguf" and engine != "unsloth":
        raise RecipeError("route 'gguf' needs engine 'unsloth' (only Unsloth trains on a GGUF base)")

    first = packs[0]
    slug = slugify(cfg.get("slug") or f"{model}-" + "-".join(p.slug for p in packs))
    rdir = Path(out_dir).expanduser() if out_dir else _default_dir(_root_of(first, store), slug)
    old = _check_folder(rdir)
    slug = old.get("slug") or _unique_slug(store, slug, rdir)
    rdir.mkdir(parents=True, exist_ok=True)

    # data/
    personal_ids = [p.id for p in packs if _holds_personal(p)]
    prefs = cfg.get("prefs", "auto")
    prefs = _has_pairs(packs) if prefs == "auto" else bool(prefs)
    opts = {"prefs": prefs, "replay": cfg.get("replay"), "facts": cfg.get("facts", True), "system": cfg.get("system")}
    data_dir = rdir / "data"
    kept_data = _clear_data(data_dir, old)
    if kept_data:
        notes.append(f"data/ holds files the earlier export didn't write, kept as they are: {', '.join(kept_data)}")
    data_dir.mkdir(parents=True, exist_ok=True)
    exported = _export(packs, data_dir, opts, store, report)
    summary = _export_summary(exported)
    for name in (summary or {}).get("personal_copy_packs") or []:     # the export's own reading of the licences
        label = name if isinstance(name, str) else (name.get("name") if isinstance(name, dict) else None)
        match = next((p for p in packs if label in (p.name, p.slug, p.id)), None) if label else None
        if match is not None and match.id not in personal_ids:       # it lists keys (slugs): compare packs, not names
            personal_ids.append(match.id)
    personal = [p.name for p in packs if p.id in personal_ids]        # each pack once, in the recipe's order
    books = _books(packs, exported)
    files = {k: v for k, v in _data_files(data_dir).items() if k not in kept_data}
    if "train.jsonl" not in files:
        raise RecipeError(f"the training export wrote no data/train.jsonl (it wrote: {', '.join(files) or 'nothing'})")
    train_rows = files["train.jsonl"].get("rows", 0)
    if not train_rows:
        warnings.append("data/train.jsonl is empty: confirm some facts or add behaviours to the packs first")
    has_prefs = files.get("prefs.jsonl", {}).get("rows", 0) > 0
    has_val = files.get("val.jsonl", {}).get("rows", 0) > 0

    # the templates, verbatim
    for name in TEMPLATE_FILES + (QWEN4_TEMPLATE_FILES if model == "qwen4" else ()):
        shutil.copyfile(TEMPLATES / name, rdir / name)
    for name in ("train_lora.py", "convert_and_serve.sh"):
        (rdir / name).chmod(0o755)

    # commands
    base_hf_s = str(base_hf) if base_hf else "BASE_HF_DIR"
    data_args = ["--data", "data/train.jsonl"] + (["--val", "data/val.jsonl"] if has_val else []) + \
                (["--prefs", "data/prefs.jsonl"] if has_prefs else [])
    hyper_args = ["--r", str(hyper["r"]), "--alpha", _num(float(hyper["alpha"])), "--dropout",
                  _num(float(hyper["dropout"])), "--lr", _num(float(hyper["lr"])), "--epochs",
                  _num(float(hyper["epochs"])), "--max-seq", str(hyper["max_seq"]),
                  "--batch", str(hyper["batch"]), "--grad-accum", str(hyper["grad_accum"]), "--seed",
                  str(hyper["seed"]), "--targets", hyper["targets"], "--thinking", hyper["thinking"],
                  "--train-on", hyper["train_on"]]
    common = dict(gguf_shown=gguf_shown, base_hf_s=base_hf_s, model=model, base_hf=base_hf, data_args=data_args,
                  hyper_args=hyper_args)
    train_cmd, model_args = _train_cmd("gguf" if route == "gguf" else "16bit", engine=engine, **common)
    fallback_cmd = None
    if fallback == "lora16":
        fallback_cmd, _ = _train_cmd("16bit", engine="peft", **common)
    elif fallback == "gguf":
        fallback_cmd, _ = _train_cmd("gguf", engine="unsloth", **common)
    script_route = {"gguf": "qwen4", "lora16": "qwen4", "merge": "qwen4-merge", "cloud": "glm"}[route]
    eval_url, eval_model = SERVER_DEFAULTS[model]
    eval_url, eval_model = cfg.get("server_url") or eval_url, cfg.get("served_model") or eval_model
    pack_slugs = ",".join(p.slug for p in packs)
    # Always explicit: `lora eval` runs the Godot suite unless told --no-godot (variant plans say the same).
    godot_flag = " --godot" if any("godot" in p.slug for p in packs) else " --no-godot"
    if script_route == "qwen4":
        eval_cmd = (f"python -m periscope.packs lora eval --url {eval_url} --model {eval_model} --toggle-lora "
                    f"--packs {pack_slugs} --n 3{godot_flag}")
    elif script_route == "qwen4-merge":
        eval_cmd = (f"python -m periscope.packs lora eval --url {eval_url} --model {eval_model} "
                    f"--adapter-url http://SPARK:8081/v1 --adapter-model {eval_model}-merged --packs {pack_slugs} "
                    f"--n 3{godot_flag}")
    else:
        eval_cmd = (f"for p in {' '.join(_sh(p.slug) for p in packs)}; do python -m periscope.packs score \"$p\" "
                    f"--target-url {eval_url} --model {eval_model} --kind tensorfold; done")
    # One Spark serves one GLM at a time: the verdict comes from a base report saved while the stock serves
    # (`lora eval --save-base-report`), and the new checkpoint scored against it later (--against-report latest:
    # packs, conditions and Godot settings are taken from the report, so both sides are asked the same). The packs
    # CLI's `lora eval`, not the module form: it resolves recipe slugs and refuses hosted servers for book packs.
    eval_base_cmd = (f"python -m periscope.packs lora eval --url {eval_url} --model {eval_model} --kind tensorfold "
                     f"--packs {pack_slugs} --recipe-dir {_sh(rdir)} --n 3{godot_flag} --save-base-report")
    eval_against_cmd = (f"python -m periscope.packs lora eval --url {eval_url} --model {eval_model} --kind "
                        f"tensorfold --recipe-dir {_sh(rdir)} --against-report latest")
    commands = {
        "list_modules": f"python train_lora.py --base {_sh(base_hf_s)} --list-modules",
        "dry_run": f"python train_lora.py {' '.join(model_args)} --data data/train.jsonl --dry-run",
        "train": train_cmd.replace(" \\\n    ", " "),
        "convert": f"DRY_RUN=1 ./convert_and_serve.sh {script_route}",
        "eval": eval_cmd,
    }
    if model == "glm":
        commands["eval_base_report"] = eval_base_cmd
        commands["eval_against_report"] = eval_against_cmd
    if fallback_cmd:
        commands["train_fallback"] = fallback_cmd.replace(" \\\n    ", " ")

    # recipe.env: values derived from this call win; otherwise what the earlier recipe.env held is kept
    fused = gguf_info.get("fused_qkv_gate") if gguf_info else None
    fused_kinds = gguf_info.get("fused_kinds") if gguf_info else None
    env = OrderedSettings()
    env.add("RECIPE_ROUTE", route, explicit=True)
    if base_hf and _looks_local(str(base_hf)):
        env.add("BASE_HF_DIR", *_env_path(str(base_hf)), explicit=True)
    else:
        env.comment(f"BASE_HF_DIR: the local folder of {base_hf or 'the base Hugging Face checkpoint'} (config.json "
                    f"and tokenizer{'' if model == 'qwen4' else ', and the 16-bit weights for the merge'})")
        env.add("BASE_HF_DIR", "")
    if model == "qwen4":
        env.add("SERVED_GGUF", *(_env_path(gguf_shown) if gguf_shown else ("",)), explicit=bool(gguf_shown))
        # FUSE=1 when the header shows a fused tensor `lora fuse` handles; otherwise auto, which runs `lora fuse` too
        # (it copies the adapter as it is when there is nothing to fuse). Only you set FUSE=0.
        env.comment("FUSE: auto or 1 run `lora fuse` (it fuses what the served GGUF stores fused and copies the adapter "
                    "as it is otherwise); 0 skips it")
        env.add("FUSE", "1" if fused or fused_kinds else "auto", explicit=gguf_info is not None)
        env.add("LLAMA_CPP_DIR", cfg.get("llama_cpp_dir") or "$HOME/llama.cpp", expand=not cfg.get("llama_cpp_dir"),
                explicit="llama_cpp_dir" in cfg)
        env.comment("SERVER_ARGS: the flags you already serve with, read with shell quoting, e.g. "
                    "'--ctx-size 262144 --jinja --chat-template-kwargs \"{\\\"enable_thinking\\\": false}\"'")
        env.add("SERVER_ARGS", cfg.get("server_args") or "", explicit="server_args" in cfg)
        env.add("QUANT_TYPE", cfg.get("quant_type") or "Q4_K_M", explicit="quant_type" in cfg)
    else:
        env.add("GLM_REPO", cfg.get("glm_repo") or "$HOME/glm-5.3-flash-1210-dgx-spark", expand=not cfg.get("glm_repo"),
                explicit="glm_repo" in cfg)
        env.add("EXLLAMAV3_DIR", cfg.get("exllamav3_dir") or "$HOME/exllamav3", expand=not cfg.get("exllamav3_dir"),
                explicit="exllamav3_dir" in cfg)
        env.add("EXL3_BITS", str(cfg.get("exl3_bits", 2.5)), explicit="exl3_bits" in cfg)
        env.add("EXL3_HEAD_BITS", str(cfg.get("exl3_head_bits", 6)), explicit="exl3_head_bits" in cfg)
        env.comment("EXL3_HQ: 1 passes -hq (attention and shared-expert layers at higher bitrates), 0 leaves it out")
        env.add("EXL3_HQ", "1")
    old_env = _read_env(rdir / "recipe.env") if old else {}
    env_text, env_kept = env.text(now_iso(), old_env)
    (rdir / "recipe.env").write_text(env_text, encoding="utf-8")
    if env_kept:
        notes.append(f"recipe.env: kept your earlier values of {', '.join(env_kept)} (the matching cfg keys, or a "
                     f"new base, replace them)")

    # README
    steps = math.ceil(max(train_rows, 1) * float(hyper["epochs"]) / (hyper["batch"] * hyper["grad_accum"])) \
        if train_rows else 0
    on_spark = model == "qwen4" and route == "gguf"          # where training runs: the Spark, or a rented box
    target_host = cfg.get("target_host") or ("spark" if on_spark else "gpu-box")
    gguf_needed = route == "gguf" or fallback == "gguf"
    values = {
        "title": " + ".join(p.name for p in packs) + f" -> {model}",
        "created": (old.get("created") or now_iso())[:10],
        "packs_list": ", ".join(f"“{p.name}” v{p.version}" for p in packs),
        "model_title": MODEL_TITLES[model], "route": route, "route_title": ROUTE_TITLES[route],
        "personal_packs": ", ".join(f"“{n}”" for n in personal),
        "data_summary": ", ".join(f"{k}: " + (_plural(v["rows"], "row") if "rows" in v else _plural(v["bytes"], "byte"))
                                  for k, v in sorted(files.items(), key=lambda kv: (kv[0] != "train.jsonl", kv[0]))),
        "fingerprint_note": f" (fingerprint {fp['id']})" if fp and fp.get("id") else "",
        "recipe_dir": _sh(rdir), "recipe_dir_remote": f"~/{RECIPES_DIR}/{slug}", "target_host": target_host, "slug": slug,
        "train_where": "Spark" if on_spark else "GPU box",
        "train_where_long": "the Spark's GB10" if on_spark else "the rented GPUs",
        "qwen4_sizes": _qwen4_sizes(), "qwen4_rented": QWEN4_RENTED,
        "rsync_excludes": "" if on_spark else "".join(f"--exclude /{f} " for f in RENTED_KEEP_HOME),
        "rsync_comment": ("your own machine to your own machine" if on_spark else
                          "to the rented box, without the files that stay home (book titles, held-out tests, "
                          "these notes)"),
        "base_hf": _sh(base_hf_s), "model_args": " ".join(model_args),
        "targets": hyper["targets"], "target_names": TARGET_NAMES,
        "targets_why": ("llama.cpp can't convert LoRAs on routed experts (issue #34019), and Unsloth's Qwen4 guide "
                        "trains attention only." if model == "qwen4" else
                        "Attention-only keeps the adapter small and the merge cheap; routed experts are most of "
                        "GLM's 320B parameters."),
        "train_cmd": train_cmd, "fallback_train_cmd": fallback_cmd or "",
        "settings_source": "Where they come from: " + "; ".join(f"{k}: {v}" for k, v in HYPER_SOURCES.items()) + ".",
        "train_examples": _plural(train_rows, "training example"), "steps": _plural(steps, "optimizer step"),
        "memory_note": _memory_note(model, route, engine),
        "fallback_memory_note": _memory_note(model, fallback, "unsloth" if fallback == "gguf" else "peft")
        if fallback else "",
        "unsloth_install": ('pip install unsloth "gguf>=0.10.0"   # Unsloth, and the gguf package it needs to read a '
                            'GGUF' if route == "gguf" else "pip install unsloth"),
        "script_route": script_route, "served_gguf": _sh(gguf_shown) if gguf_shown else "SERVED_GGUF",
        "fuse_note": ("your GGUF's header has them: checked here" if fused else
                      (f"your GGUF's header has none, but it stores other fused tensors ({', '.join(fused_kinds)}), "
                       f"which `lora fuse` handles the same way: checked here") if fused_kinds else
                      ("your GGUF's header has no fused tensors, so `lora fuse` will copy the adapter as it is"
                       if fused is False and fused_kinds is not None else
                       "your GGUF's header has none; `lora fuse` reads it again when it runs" if fused is False else
                       "per llama.cpp's gguf-py constants; no GGUF was given" if not base_gguf else
                       "per llama.cpp's gguf-py constants; your GGUF wasn't readable here")),
        "quant_type": cfg.get("quant_type") or "Q4_K_M",
        "exl3_bits": cfg.get("exl3_bits", 2.5), "exl3_head_bits": cfg.get("exl3_head_bits", 6),
        "glm_repo": _sh(cfg.get("glm_repo") or "~/glm-5.3-flash-1210-dgx-spark"),
        "glm53_how": glm53_how,
        "server_url": eval_url, "served_model": eval_model, "pack_slugs": pack_slugs, "first_pack": first.slug,
        "pack_words": " ".join(_sh(p.slug) for p in packs), "eval_cmd": eval_cmd, "eval_base_cmd": eval_base_cmd, "eval_against_cmd": eval_against_cmd,
        "godot_flag": godot_flag,
        **{k: _num(v) for k, v in hyper.items()},
    }
    flags = {"qwen4": model == "qwen4", "glm": model == "glm", "personal": bool(personal),
             "qwen4_spark": model == "qwen4" and on_spark, "qwen4_rented": model == "qwen4" and not on_spark,
             "rented": not on_spark,
             "unsloth": engine == "unsloth" or route == "gguf", "unsloth_fallback": fallback == "gguf",
             "route_gguf": route == "gguf", "route_merge": route == "merge", "fallback": bool(fallback),
             "fallback_gguf": fallback == "gguf", "fallback_lora16": fallback == "lora16",
             "gguf_needed": gguf_needed, "not_glm53": model == "glm" and not glm53}
    readme = render((TEMPLATES / README_TEMPLATE).read_text(encoding="utf-8"), values, flags)
    (rdir / "README.md").write_text(readme, encoding="utf-8")

    if personal and not on_spark:
        warnings.append(f"{', '.join(personal)}: material from personal copies of books, and the {route} route trains "
                        f"on a rented box. Copy data/ there yourself and delete it afterwards (the README says how).")

    created = old.get("created") or now_iso()
    history = list(old.get("history") or [])
    by = cfg.get("by", "periscope")
    history.append({"at": now_iso(), "by": by, "what": ("remade" if old else "made") + " from " +
                    ", ".join(f"{p.slug} v{p.version}" for p in packs) + f" ({model}, {route})"})
    del history[:-200]
    recipe = {
        "format": FORMAT, "slug": slug, "name": values["title"], "model": model, "model_how": how if detected else
        "asked for", "route": route, "route_why": route_why, "fallback_route": fallback, "engine": engine,
        "packs": [{"id": p.id, "slug": p.slug, "name": p.name, "version": p.version, "path": str(p.path),
                   "personal_copies": p.id in personal_ids} for p in packs],
        "private": True, "personal_copies": personal, **books, "notice": PERSONAL_NOTICE if personal else
        "For your private training: nothing in this folder uploads anything.",
        "base": {"gguf": gguf_shown, "gguf_path": str(gguf_path) if gguf_path else None, "gguf_found": bool(gguf_info),
                 "arch": (gguf_info or {}).get("arch"), "gguf_name": (gguf_info or {}).get("name"),
                 "fused_qkv_gate": fused, "fused_kinds": fused_kinds, "fingerprint": fp,
                 "hf": str(base_hf) if base_hf else None,
                 "hf_model_type": _hf_model_type(str(base_hf)) if base_hf else None,
                 **({"glm53": glm53, "glm53_how": glm53_how} if model == "glm" else {})},
        "hyperparameters": hyper, "hyperparameter_sources": HYPER_SOURCES,
        "data": {"dir": "data", "files": files, "train_rows": train_rows, "prefs": has_prefs, "val": has_val,
                 "export_options": {k: v for k, v in opts.items() if v is not None}, "export": summary,
                 **({"kept_files": kept_data} if kept_data else {})},
        "commands": commands, "steps_estimate": steps,
        "files": sorted(p.name for p in rdir.iterdir() if p.is_file()) + (["recipe.json"] if not
                                                                         (rdir / "recipe.json").exists() else []),
        "created": created, "updated": now_iso(), "history": history,
        "warnings": list(warnings), "notes": list(notes),
    }
    _atomic_write(rdir / "recipe.json", json.dumps(recipe, indent=1, ensure_ascii=False) + "\n")
    _register(store, slug, rdir)
    return {**recipe, "path": str(rdir)}


def _unique_slug(store: PackStore, slug: str, rdir: Path) -> str:
    """`slug`, or slug-2, slug-3, ... when another folder already holds a recipe by that slug (so get_recipe is
    never ambiguous)."""
    taken = {}
    for d in _recipe_dirs(store):
        r = _load(d) or {}
        taken.setdefault(r.get("slug") or d.name, d.resolve())
    base, n = slug, 2
    while slug in taken and taken[slug] != rdir.resolve():
        slug = f"{base}-{n}"
        n += 1
    return slug


def _memory_note(model: str, route: str | None, engine: str) -> str:
    """The memory line for the README: whose figure it is, for the engine the command runs."""
    if model == "glm":
        return ("the bf16 weights alone are ~640 GB [estimate: 320B x 2 bytes]; with activations and the LoRA's "
                "optimizer state that means 8x H200 (141 GB each) or 8x B200 class GPUs [estimate]. train_lora.py "
                "spreads the model over every visible GPU (device_map auto: simple, not fast) [to check on the GPU "
                "box]; for speed, launch it under accelerate with FSDP instead [not set up here].")
    z = QWEN4_SIZE
    if route == "gguf":
        return ("Unsloth's GGUF training of UD-Q4_K_XL takes about 8 GB of GPU memory with offloading "
                "[Unsloth's Qwen4 guide, per search results: to check on the Spark]; the PLE n-gram table (~"
                f"{z['ple_b']}B parameters) is frozen and read from the file, not trained. The quantized base is "
                "what makes Qwen4 trainable on one Spark: in bf16 it is ~"
                f"{z['bf16_gb']} GB [official docs: Hugging Face's Qwen4 blog].")
    told = (f"Qwen4 35B-A3B is ~{z['main_b']}B main parameters (~{z['active_b']}B active per token) plus ~{z['ple_b']}B "
            f"PLE n-gram embedding parameters, ~{z['total_b']}B in all, so its bf16 weights alone are ~{z['bf16_gb']} "
            f"GB [official docs: Hugging Face's Qwen4 blog]. With activations at --max-seq and the adapter's gradients "
            f"and optimizer state, a 16-bit LoRA with everything on the GPU needs ~{z['lora16_gb']} GB [estimate]: it "
            f"does NOT fit one DGX Spark ({z['spark_gb']} GB shared by the GPU, the CPU and the OS) or one H100 80GB. "
            f"Train it on {QWEN4_RENTED}: the blog serves the BF16 checkpoint on one H200 141GB, and train_lora.py "
            f"spreads the model over every visible GPU (device_map auto) [to check on the GPU box]. A box with its own "
            f"CPU memory can keep the frozen PLE table off the GPU, ~{z['lora16_ple_off_gb']} GB (main weights only) "
            f"[estimate]; train_lora.py doesn't do that by itself (it needs a device_map that puts the PLE / engram "
            f"module on the CPU) [to check], and on the Spark it gains nothing, since the CPU and the GPU share one "
            f"memory.")
    if engine == "unsloth":
        return (told + " Unsloth quotes about 73 GB for its own 16-bit LoRA [Unsloth's Qwen4 guide, per search "
                "results], about the main weights alone (35B x 2 bytes); read it as the PLE-offloaded figure.")
    return (told + " With --engine peft (plain transformers + PEFT, what this command runs) it wasn't measured. Unsloth "
            "quotes about 73 GB for its own 16-bit LoRA [Unsloth's Qwen4 guide, per search results], a different "
            "engine, and about the main weights alone (35B x 2 bytes).")


def _qwen4_sizes() -> str:
    """One sentence on Qwen4 35B-A3B's size and what it means for training, with its source, for the README."""
    z = QWEN4_SIZE
    return (f"Qwen4 35B-A3B has ~{z['main_b']}B main parameters (~{z['active_b']}B active per token) plus ~{z['ple_b']}B "
            f"Per-Layer N-gram Embedding (PLE) parameters, ~{z['total_b']}B in all: ~{z['bf16_gb']} GB in bf16 "
            f"**[official docs: {QWEN4_SIZE_SOURCE}]**. A 16-bit LoRA with everything on the GPU needs ~"
            f"{z['lora16_gb']} GB **[estimate]**: more than one DGX Spark ({z['spark_gb']} GB, which the OS shares) "
            f"and more than one H100 80GB; with the frozen PLE table kept off the GPU, ~{z['lora16_ple_off_gb']} GB "
            f"(main weights only) **[estimate]**")


class OrderedSettings:
    """recipe.env: shell assignments that keep a value already exported (`[[ -n "${X:-}" ]] || X=...`)."""

    def __init__(self):
        self.items: list[tuple[str, str, bool, bool]] = []

    def add(self, name: str, value: str, expand: bool = False, explicit: bool = False):
        """`explicit`: the value comes from this call (an argument, cfg, the GGUF's header), so it replaces what an
        earlier recipe.env held; otherwise the earlier value is kept."""
        self.items.append((name, value, expand, explicit))

    def comment(self, text: str):
        self.items.append(("#", text, False, False))

    def text(self, when: str, old: dict | None = None) -> tuple[str, list[str]]:
        """(the file's text, the names whose earlier value was kept). `old` is _read_env() of the earlier file:
        assignments for names Periscope doesn't write (EXL3_EXTRA, LORA_SCALE, ...) are kept too, line for line."""
        old = old or {}
        lines = [f"# Settings for convert_and_serve.sh, written by Periscope's lora recipe on {when}.",
                 "# Paths are as Periscope saw them: fix them if this folder runs on another machine. A remake keeps",
                 "# the values you set here, unless Periscope is given new ones.",
                 "# An exported variable of the same name wins over the value here."]
        kept, written = [], set()
        for name, value, expand, explicit in self.items:
            if name == "#":
                lines.append(f"# {value}")
                continue
            written.add(name)
            v = f'"{value}"' if expand else shlex.quote(value)
            if name in old and not explicit:
                if old[name][0] != v:
                    kept.append(name)
                v = old[name][0]
            lines.append(f'[[ -n "${{{name}:-}}" ]] || {name}={v}')
        extra = [(n, line) for n, (_, line) in old.items() if n not in written]
        if extra:
            lines.append("# Kept from the earlier recipe.env:")
            lines += [line for _, line in extra]
            kept += [n for n, _ in extra]
        return "\n".join(lines) + "\n", kept


# ====================================================================================== listing


def _index_path(store: PackStore) -> Path:
    return store.home / RECIPES_DIR / "index.json"


def _read_index(store: PackStore) -> dict:
    out = {}
    paths = [_index_path(store)]
    if _legacy_ok(store.home):
        paths.insert(0, store.home / LEGACY_DIR / "index.json")    # an earlier version's index
    for p in paths:
        try:
            d = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        except (OSError, json.JSONDecodeError):
            d = {}
        if isinstance(d, dict):
            out.update(d)
    return out


def _register(store: PackStore, slug: str, rdir: Path):
    """Remember a recipe written outside the pack roots' recipe folders, so list_recipes finds it."""
    r = rdir.resolve()
    for root in store.roots:
        if r.parent == (root / RECIPES_DIR).resolve() or (_legacy_ok(root) and r.parent == (root / LEGACY_DIR).resolve()):
            return
    idx = _read_index(store)
    idx[slug] = str(r)
    _atomic_write(_index_path(store), json.dumps(idx, indent=1, ensure_ascii=False) + "\n")


def _recipe_dirs(store: PackStore) -> list[Path]:
    """Every recipe folder: `<root>/_lora/*`, an earlier version's `<root>/lora/*` (unless that is a pack), and the
    folders the index remembers. A folder inside a pack is skipped."""
    seen, out = set(), []
    for root in store.roots:
        for name in (RECIPES_DIR, LEGACY_DIR):
            d = root / name
            if not d.is_dir() or (name == LEGACY_DIR and not _legacy_ok(root)):
                continue
            for sub in sorted(d.iterdir()):
                if (sub / "recipe.json").is_file() and sub.resolve() not in seen:
                    seen.add(sub.resolve())
                    out.append(sub)
    for path in _read_index(store).values():
        p = Path(path)
        if (p / "recipe.json").is_file() and p.resolve() not in seen and _pack_folder_above(p) is None:
            seen.add(p.resolve())
            out.append(p)
    return out


def _load(d: Path) -> dict | None:
    try:
        r = json.loads((d / "recipe.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(r, dict) or not str(r.get("format", "")).startswith("lora-recipe/"):
        return None
    return r


def _adapter_summary(d: Path) -> dict | None:
    m = d / "adapter" / "train_manifest.json"
    if not m.is_file():
        return {"trained": (d / "adapter" / "adapter_config.json").is_file()} if (d / "adapter").is_dir() else None
    try:
        man = json.loads(m.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"trained": True, "manifest": "unreadable"}
    sft = next((s for s in man.get("stages") or [] if s.get("stage") == "sft"), {})
    return {"trained": True, "created": man.get("created"), "loss_first": sft.get("loss_first"),
            "loss_last": sft.get("loss_last"), "val_loss_before": sft.get("val_loss_before"),
            "val_loss_after": sft.get("val_loss_after"), "targets": (man.get("targets") or {}).get("count")}


def list_recipes(store: PackStore | None = None) -> list[dict]:
    """Every recipe under the pack roots' _lora/ folders (and those made elsewhere with out_dir), newest first:
    {slug, name, model, route, packs, private, personal_copies, book_count, created, updated, path, adapter}."""
    store = store or PackStore()
    out = []
    for d in _recipe_dirs(store):
        r = _load(d)
        if r is None:
            continue
        out.append({"slug": r.get("slug") or d.name, "name": r.get("name"), "model": r.get("model"),
                    "route": r.get("route"), "packs": [p.get("slug") for p in r.get("packs") or []],
                    "private": r.get("private", True), "personal_copies": r.get("personal_copies") or [],
                    "book_count": r.get("book_count") or 0,
                    "base_arch": (r.get("base") or {}).get("arch"), "created": r.get("created"),
                    "updated": r.get("updated"), "path": str(d), "adapter": _adapter_summary(d)})
    return sorted(out, key=lambda x: x.get("updated") or "", reverse=True)


def get_recipe(store: PackStore | None, slug: str) -> dict:
    """One recipe's recipe.json, with "path", the files now in its folder and its adapter's training summary.
    Raises KeyError when there is none by that slug."""
    store = store or PackStore()
    for d in _recipe_dirs(store):
        r = _load(d)
        if r is not None and (r.get("slug") == slug or d.name == slug):
            present = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file() and
                             "data" not in p.relative_to(d).parts[:1])
            return {**r, "path": str(d), "present": present, "adapter": _adapter_summary(d)}
    raise KeyError(f"No LoRA recipe {slug!r} under {', '.join(str(r / RECIPES_DIR) for r in store.roots)}")


def template_path(name: str) -> Path:
    """The packaged template file `name` (see TEMPLATE_FILES and README_TEMPLATE)."""
    p = TEMPLATES / name
    if not p.is_file():
        raise FileNotFoundError(f"No LoRA template {name!r} in {TEMPLATES}")
    return p


__all__ = ["FORMAT", "make_recipe", "list_recipes", "get_recipe", "gguf_header", "detect_model", "choose_route",
           "render", "model_for_arch", "RecipeError", "TEMPLATES", "TEMPLATE_FILES", "template_path", "RECIPES_DIR"]

