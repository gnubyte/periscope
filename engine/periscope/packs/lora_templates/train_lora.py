#!/usr/bin/env python3
"""Train a private LoRA adapter on your own chat data. Works for any Hugging Face causal LM; nothing is uploaded.

Periscope (`python -m periscope.packs lora recipe`) copies this file into a recipe folder. It imports nothing from
Periscope, so the folder works on any machine with Python and the packages in requirements-spark.txt: the Spark for
Qwen4 trained on its GGUF with Unsloth (--gguf); a rented GPU box for a 16-bit LoRA on Qwen4 35B-A3B (~56B parameters
with its PLE n-gram table, ~112 GB in bf16 per Hugging Face's Qwen4 blog, ~130 GB to train with everything on the
GPU: an H200 141GB or 2x H100 80GB, not one Spark) and for GLM. With several GPUs the model is spread over all of
them (device_map auto).

    # which linear layers the model has, and which this script would train (reads config.json only, no weights)
    python train_lora.py --base BASE_DIR_OR_ID --list-modules
    # check the data against the tokenizer and chat template (token lengths, what would be cut), then stop
    python train_lora.py --base BASE_DIR_OR_ID --data data/train.jsonl --dry-run
    # train an attention-only LoRA and save it in adapter/
    python train_lora.py --base BASE_DIR_OR_ID --data data/train.jsonl --out adapter
    # with Unsloth, straight on the GGUF file you serve (Unsloth's GGUF training; check Unsloth's Qwen4 guide;
    # needs `pip install unsloth "gguf>=0.10.0"`)
    python train_lora.py --gguf Qwen4-35B-A3B-UD-Q4_K_XL.gguf --engine unsloth --tokenizer BASE_CONFIG_DIR \\
        --data data/train.jsonl --out adapter

What it trains on: `--data` is JSONL, one conversation per line as {"messages": [{"role", "content"}, ...]} ending
with the assistant's answer (rows of {"prompt", "completion"} strings are read too). Each conversation becomes one
prompt -> answer example: the turns before the last assistant message are the prompt, that message is the answer
(`--train-on all` makes one example per assistant message instead). Rows that can't be used are dropped and
counted in the manifest with the reason; nothing is skipped silently. `--prefs` (JSONL of {"prompt" or
"messages", "chosen", "rejected"}) adds a DPO stage after the supervised one (TRL's DPOTrainer). Without `--val`,
`--val-frac` of the conversations are held out for a validation loss, whole: identical copies of one conversation
(Periscope's export repeats weighted behaviours) and every answer of one conversation stay on the same side.

The loss is on the answer only: examples go to TRL's SFTTrainer as conversational prompt-completion pairs, so the
chat template renders the prompt (with its generation prompt) and the prompt + answer, and only the answer's tokens
count (completion_only_loss). The first example's trained tokens are decoded and printed before training, and
saved in the manifest, so you can see the mask is right for your model's template.

What it trains (`--targets`): `attention` (the default) picks the nn.Linear layers named like attention or
DeltaNet projections -- q_proj, k_proj, v_proj, o_proj, qkv_proj, in_proj_qkv, in_proj_z, out_proj, and MLA's
q_a_proj, q_b_proj, kv_a_proj_with_mqa, kv_b_proj -- and never anything under routed experts, a router or gate,
a vision/audio tower, the embeddings or an engram / n-gram table (Qwen4's PLE), the output head, the MTP head,
mHC residual mixers or a sparse-attention indexer. `attention+shared` adds the shared expert's MLP.
`regex:PATTERN` picks linear layers whose full name matches PATTERN (re.search); the exclusions still apply, and
routed experts are refused unless `--allow-experts`, because llama.cpp can't convert expert LoRAs (its issue
#34019: "Unprocessed experts"). The chosen layer names are printed with counts. Once PEFT (or Unsloth) has wrapped
the model, the script checks that the adapter sits on exactly those layers and that no expert weight trains, and
stops before training if not.

What it writes in `--out`: the PEFT adapter (adapter_config.json, adapter_model.safetensors), the chat template
it trained with (chat_template.jinja) and train_manifest.json: data hashes, base, the layers trained,
hyperparameters, library versions, the loss curve, validation loss before and after, train/val sizes, every
dropped row and why, the thinking setting, the mask check, and a few greedy answers with and without the adapter.

Privacy: data is read from local files only. Nothing is pushed to a hub and no tracker runs (report_to="none";
W&B and Hugging Face telemetry are switched off). With `--base` as a Hugging Face id, the model itself is
downloaded; pass a local folder (and `--offline`) to make no network calls at all.

What was checked where: this script was run end to end on a tiny model on CPU (transformers + PEFT + TRL), and its
layer selection on tiny Qwen4-Exp and GLM-5.3-Flash configs built from transformers' own classes. The --engine
unsloth path was run against a stand-in Unsloth that records its calls; the calls themselves (from_pretrained with
gguf_file, get_peft_model with full module names) follow Unsloth 2026.12.13's source, read, not run. Nothing here
ran on Qwen4 35B-A3B, GLM-5.3-Flash, a DGX Spark or the real Unsloth: those steps are marked "to check" in the
recipe's README.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import re
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path

MANIFEST_FORMAT = "periscope.lora-train/1"

# Leaf names of attention-like projections (standard attention, fused qkv, Gated DeltaNet, MLA).
ATTENTION_LEAVES = ("q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "in_proj_qkv", "in_proj_z", "out_proj",
                    "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj")
# The shared expert's MLP (attention+shared): these leaves under a parent named like a shared expert.
SHARED_LEAVES = ("gate_proj", "up_proj", "down_proj", "gate_up_proj")
SHARED_PARENT = re.compile(r"^(shared_experts?|shared_mlp|shared_expert_mlp)$")
EXPERT_ISSUE = ("llama.cpp can't convert LoRAs on routed experts (issue #34019, 'Unprocessed experts'), and they "
                "are most of an MoE's weights")

# Rules that keep a layer frozen whatever --targets says, checked on the dotted name's segments in this order.
_ROUTER = {"gate", "router", "routers", "shared_expert_gate", "e_score_correction", "moe_gate"}
_VISION_PREFIXES = ("visual", "vision", "vit", "image", "img_", "patch_embed", "multi_modal_projector",
                    "mm_projector", "audio", "speech", "video")
_MTP = re.compile(r"^(mtp|nextn|mtp_\w+|nextn_\w+|mtp\d+)$")


def exclusion_reason(name: str, n_layers: int | None = None) -> str | None:
    """Why the layer called `name` (a dotted module name) is never trained, or None when it may be."""
    segs = name.split(".")
    for s in segs:
        if s == "experts" or s.startswith("experts_") or re.fullmatch(r"expert\d*", s) or s == "block_sparse_moe":
            return "routed experts"
    for s in segs:
        if s in _ROUTER or s.startswith("router"):
            return "router / gate"
    for s in segs:
        if s.startswith(_VISION_PREFIXES):
            return "vision / audio tower"
    for s in segs:
        if "embed" in s or "engram" in s or "ngram" in s or s == "ple" or s.startswith("ple_") or s in ("wte", "wpe"):
            return "embeddings / engram table"
    if segs[-1] in ("lm_head", "embed_out") or name == "output":
        return "output head"
    for i, s in enumerate(segs):
        if _MTP.match(s):
            return "MTP head"
        if n_layers and s == "layers" and i + 1 < len(segs) and segs[i + 1].isdigit() and int(segs[i + 1]) >= n_layers:
            return "MTP head"
    for s in segs:
        if "hyper_connection" in s or s.startswith("hc_"):
            return "mHC residual mixer"
    for s in segs:
        if s == "indexer" or s.startswith("indexer_"):
            return "sparse-attention indexer"
    return None


def is_linear(module) -> bool:
    """A 2-D linear layer: torch's nn.Linear, or a quantized/patched class named like one (bitsandbytes, Unsloth)."""
    try:
        import torch
        if isinstance(module, torch.nn.Linear):
            return True
    except ImportError:
        pass
    cls = type(module).__name__
    w = getattr(module, "weight", None)
    return w is not None and getattr(w, "ndim", 2) == 2 and (cls.endswith("Linear") or cls in ("Linear4bit",
                                                                                               "Linear8bitLt",
                                                                                               "QuantLinear"))


def name_pattern(name: str) -> str:
    """The name with its numbers replaced by *: model.layers.3.self_attn.q_proj -> model.layers.*.self_attn.q_proj."""
    return ".".join("*" if s.isdigit() else s for s in name.split("."))


class TargetError(ValueError):
    pass


def _wanted(name: str, targets: str, rx) -> bool:
    segs = name.split(".")
    leaf = segs[-1]
    if targets in ("attention", "attention+shared") and leaf in ATTENTION_LEAVES:
        return True
    if targets == "attention+shared" and leaf in SHARED_LEAVES and any(SHARED_PARENT.match(s) for s in segs[:-1]):
        return True
    if rx is not None and rx.search(name):
        return True
    return False


def select_targets(named_modules, targets: str = "attention", allow_experts: bool = False,
                   n_layers: int | None = None, strict: bool = True) -> dict:
    """Which linear layers to put LoRA on.

    `named_modules`: a model (anything with .named_modules()) or (name, module) pairs. `targets`: "attention",
    "attention+shared" or "regex:PATTERN". `n_layers`: the model's decoder layer count, so layers past it (an MTP
    head kept as extra layers) stay frozen. Returns {"targets", "selected": [names], "by_pattern": {pattern:
    count}, "excluded": {reason: count}, "excluded_patterns": {pattern: reason}, "not_targeted": {pattern: count},
    "experts_allowed"}. With `strict`, raises TargetError when nothing is selected or when routed experts would be
    trained without `allow_experts`.
    """
    if hasattr(named_modules, "named_modules"):
        named_modules = named_modules.named_modules()
    rx = None
    if targets.startswith("regex:"):
        try:
            rx = re.compile(targets[len("regex:"):])
        except re.error as e:
            raise TargetError(f"--targets {targets!r}: not a valid regular expression ({e})") from None
    elif targets not in ("attention", "attention+shared"):
        raise TargetError(f"--targets must be attention, attention+shared or regex:PATTERN, not {targets!r}")
    selected, experts = [], []
    by_pattern, not_targeted = Counter(), Counter()
    excluded, excluded_patterns = Counter(), OrderedDict()
    for name, module in named_modules:
        if not name or not is_linear(module):
            continue
        pat = name_pattern(name)
        if not _wanted(name, targets, rx):
            reason = exclusion_reason(name, n_layers)
            if reason:
                excluded[reason] += 1
                excluded_patterns.setdefault(pat, reason)
            else:
                not_targeted[pat] += 1
            continue
        reason = exclusion_reason(name, n_layers)
        if reason == "routed experts" and allow_experts:
            experts.append(name)
            selected.append(name)
            by_pattern[pat] += 1
            continue
        if reason:
            if reason == "routed experts":
                experts.append(name)
            excluded[reason] += 1
            excluded_patterns.setdefault(pat, reason)
            continue
        selected.append(name)
        by_pattern[pat] += 1
    if strict and experts and not allow_experts:
        raise TargetError(f"--targets {targets!r} matches {len(experts)} routed-expert layers (e.g. {experts[0]}). "
                          f"They stay frozen: {EXPERT_ISSUE}. Pass --allow-experts only if you will never convert "
                          f"the adapter for llama.cpp.")
    if strict and not selected:
        raise TargetError(f"--targets {targets!r} selects no linear layers in this model. Run --list-modules to "
                          f"see its layer names, then pass --targets regex:PATTERN.")
    return {"targets": targets, "selected": selected, "by_pattern": dict(sorted(by_pattern.items())),
            "excluded": dict(sorted(excluded.items())), "excluded_patterns": dict(excluded_patterns),
            "not_targeted": dict(sorted(not_targeted.items())), "experts_allowed": bool(allow_experts and experts)}


# ====================================================================================== data


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _msg(m) -> dict | None:
    if not isinstance(m, dict):
        return None
    role, content = m.get("role"), m.get("content")
    if role not in ("system", "user", "assistant") or not isinstance(content, str):
        return None
    return {"role": role, "content": content}


def _drop(path, line: int, kind: str, reason: str) -> dict:
    return {"file": str(path), "line": line, "kind": kind, "reason": reason}


def read_jsonl(path) -> tuple[list[tuple[int, dict]], list[dict]]:
    """(line number, record) for every JSON object line, and the lines that weren't one."""
    rows, dropped = [], []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                dropped.append(_drop(path, n, "not_json", f"not JSON ({e.msg})"))
                continue
            if not isinstance(rec, dict):
                dropped.append(_drop(path, n, "not_object", "not a JSON object"))
                continue
            rows.append((n, rec))
    return rows, dropped


def chat_examples(path, train_on: str = "last") -> tuple[list[dict], list[dict], dict]:
    """Prompt -> answer examples from a messages JSONL file, the rows dropped (with reasons) and counts."""
    rows, dropped = read_jsonl(path)
    examples, counts = [], Counter()
    for n, rec in rows:
        counts["rows"] += 1
        if "messages" in rec:
            raw = rec["messages"] if isinstance(rec["messages"], list) else []
            msgs = [_msg(m) for m in raw]
            if not raw or any(m is None for m in msgs):
                dropped.append(_drop(path, n, "bad_messages", "messages must be a list of {role: system|user|"
                                       "assistant, content: text}"))
                continue
            extra = sum(1 for m in raw if set(m) - {"role", "content"})
            if extra:
                counts["messages_with_extra_fields_ignored"] += extra
        elif isinstance(rec.get("prompt"), str) and isinstance(rec.get("completion"), str):
            msgs = [{"role": "user", "content": rec["prompt"]}, {"role": "assistant", "content": rec["completion"]}]
        elif "text" in rec:
            dropped.append(_drop(path, n, "plain_text", "plain text row: this script trains chat answers only "
                                   "(put the text in a user/assistant exchange to use it)"))
            continue
        else:
            dropped.append(_drop(path, n, "no_messages", "no messages (or prompt + completion)"))
            continue
        if rec.get("weight") not in (None, 1, 1.0):
            counts["weight_field_not_used"] += 1      # repeat a row to weight it (Periscope's export already does)
        answers = [i for i, m in enumerate(msgs) if m["role"] == "assistant"
                   and any(p["role"] == "user" for p in msgs[:i])]
        if not answers:
            dropped.append(_drop(path, n, "no_answer", "no assistant answer after a user turn"))
            continue
        if msgs[-1]["role"] != "assistant":
            dropped.append(_drop(path, n, "not_ending_with_answer", "the conversation doesn't end with the "
                                   "assistant's answer"))
            continue
        empty = [i for i in answers if not msgs[i]["content"].strip()]
        if answers[-1] in empty:
            dropped.append(_drop(path, n, "empty_answer", "the final assistant answer is empty"))
            continue
        use = answers if train_on == "all" else answers[-1:]
        conv = conversation_key(msgs)
        for i in use:
            if i in empty:
                continue
            examples.append({"prompt": msgs[:i], "completion": [msgs[i]], "line": n, "conv": conv})
        counts["examples"] += len([i for i in use if i not in empty])
    return examples, dropped, dict(counts)


def conversation_key(msgs: list[dict]) -> str:
    """A hash of a whole conversation: rows that repeat one conversation (Periscope's export writes a weighted
    behaviour up to 4 times) share it, so the validation split can keep them together."""
    return hashlib.sha256(json.dumps(msgs, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _as_turns(x, role: str = "assistant") -> list[dict] | None:
    if isinstance(x, str):
        return [{"role": role, "content": x}]
    if isinstance(x, dict):
        m = _msg(x)
        return [m] if m else None
    if isinstance(x, list):
        ms = [_msg(m) for m in x]
        return ms if ms and all(ms) else None
    return None


def pref_examples(path) -> tuple[list[dict], list[dict], dict]:
    """DPO preference pairs as TRL's conversational format {"prompt": [msgs], "chosen": [msg], "rejected": [msg]}."""
    rows, dropped = read_jsonl(path)
    out, counts = [], Counter()
    for n, rec in rows:
        counts["rows"] += 1
        prompt = rec.get("prompt", rec.get("messages"))
        prompt = _as_turns(prompt, role="user")
        if prompt and prompt[-1]["role"] == "assistant":
            prompt = prompt[:-1]
        chosen, rejected = _as_turns(rec.get("chosen")), _as_turns(rec.get("rejected"))
        if not prompt or not chosen or not rejected:
            dropped.append(_drop(path, n, "bad_pair", "needs prompt (or messages), chosen and rejected"))
            continue
        chosen, rejected = [m for m in chosen if m["role"] == "assistant"], [m for m in rejected if m["role"] == "assistant"]
        if not chosen or not rejected or chosen[-1]["content"].strip() == rejected[-1]["content"].strip():
            dropped.append(_drop(path, n, "same_answers", "chosen and rejected must be two different "
                                   "assistant answers"))
            continue
        out.append({"prompt": prompt, "chosen": chosen[-1:], "rejected": rejected[-1:], "line": n})
    counts["pairs"] = len(out)
    return out, dropped, dict(counts)


def split_train_val(examples: list[dict], val_frac: float, seed: int, min_rows: int = 20) -> tuple[list, list, str]:
    """A deterministic held-out slice, chosen by conversation: every row of one conversation goes to the same side,
    including the identical copies Periscope's export writes for a weighted behaviour, and (with --train-on all)
    every answer of one conversation. Otherwise a copy in validation would be one the model trained on, and the
    validation loss would only measure memorisation. Different wordings of one fact are different conversations, so
    they can sit on both sides: a falling validation loss then means the model does better on conversations it never
    saw word for word. Examples without a "conv" key (built by hand) are grouped by line."""
    if val_frac <= 0:
        return examples, [], "no validation split (--val-frac 0)"
    groups: dict[str, list[int]] = OrderedDict()
    for i, e in enumerate(examples):
        groups.setdefault(e.get("conv") or f"line:{e['line']}", []).append(i)
    if len(groups) < min_rows:
        return examples, [], f"no validation split: fewer than {min_rows} distinct conversations ({len(groups)})"
    order = sorted(groups, key=lambda k: min(examples[i]["line"] for i in groups[k]))
    random.Random(seed).shuffle(order)
    want = max(1, int(round(len(examples) * val_frac)))
    held, n_held = set(), 0
    for k in order[:-1]:                       # never every group: training needs at least one
        if n_held >= want:
            break
        held.add(k)
        n_held += len(groups[k])
    held_rows = {i for k in held for i in groups[k]}
    train = [e for i, e in enumerate(examples) if i not in held_rows]
    val = [e for i, e in enumerate(examples) if i in held_rows]
    repeated = sum(1 for k in groups if len(groups[k]) > 1)
    return train, val, (f"{len(held)} of {len(groups)} distinct conversations ({len(val)} of {len(examples)} examples) "
                        f"held out for validation (seed {seed}); {repeated} conversations appear more than once and "
                        f"each stays on one side")


def val_overlap(train: list[dict], val: list[dict]) -> int:
    """How many validation examples repeat a training conversation word for word (a --val file that overlaps
    --data): their validation loss measures memorisation."""
    seen = {e.get("conv") for e in train if e.get("conv")}
    return sum(1 for e in val if e.get("conv") in seen)


# ====================================================================================== tokenizer and template


def template_text(tokenizer) -> str:
    t = getattr(tokenizer, "chat_template", None)
    if isinstance(t, dict):
        return t.get("default") or next(iter(t.values()), "") or ""
    return t or ""


def thinking_kwargs(tokenizer, mode: str) -> tuple[dict, dict]:
    """The apply_chat_template kwargs for --thinking, and what was decided (recorded in the manifest)."""
    supports = "enable_thinking" in template_text(tokenizer)
    kw = {}
    if mode in ("off", "on") and supports:
        kw = {"enable_thinking": mode == "on"}
    note = {"asked": mode, "template_supports_enable_thinking": supports, "passed": kw}
    if mode != "template" and not supports:
        note["note"] = "the chat template has no enable_thinking switch, so nothing was passed"
    return kw, note


def tokenize_pair(tokenizer, prompt: list, completion: list, kw: dict) -> tuple[list, list]:
    """Token ids of the prompt (with the generation prompt) and of prompt + answer, as TRL tokenizes them."""
    p = tokenizer.apply_chat_template(prompt, tokenize=True, return_dict=True, add_generation_prompt=True, **kw)
    f = tokenizer.apply_chat_template(prompt + completion, tokenize=True, return_dict=True, **kw)
    return list(p["input_ids"]), list(f["input_ids"])


def common_prefix(a: list, b: list) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def measure(tokenizer, examples: list[dict], max_seq: int, kw: dict) -> tuple[list[dict], dict]:
    """Token lengths of every example against --max-seq. Returns the examples that can be trained (an example
    whose prompt alone fills --max-seq has no answer tokens left, so it is dropped) and a report."""
    keep, lens, report = [], [], Counter()
    too_long, mismatched = [], []
    for e in examples:
        p_ids, f_ids = tokenize_pair(tokenizer, e["prompt"], e["completion"], kw)
        plen = common_prefix(p_ids, f_ids)
        if plen < len(p_ids):
            mismatched.append(e["line"])
        lens.append(len(f_ids))
        if plen >= max_seq:
            too_long.append({"line": e["line"], "kind": "prompt_too_long",
                             "reason": f"the prompt alone is {plen} tokens, at or over --max-seq {max_seq}: no "
                                       f"answer tokens would be left to learn from"})
            continue
        if len(f_ids) > max_seq:
            report["truncated"] += 1
        keep.append(e)
    s = sorted(lens)
    q = (lambda f: s[min(len(s) - 1, int(f * (len(s) - 1) + 0.5))]) if s else (lambda f: 0)
    out = {"examples": len(examples), "max_seq": max_seq, "tokens": {"min": s[0] if s else 0, "median": q(0.5),
           "p95": q(0.95), "max": s[-1] if s else 0, "total": sum(s)},
           "over_max_seq": sum(1 for x in lens if x > max_seq), "truncated": report["truncated"],
           "dropped_prompt_too_long": too_long,
           "prompt_not_prefix": len(mismatched), "prompt_not_prefix_lines": mismatched[:20]}
    if mismatched:
        out["prompt_not_prefix_note"] = ("for these, the template renders the prompt alone differently from the "
                                         "prompt followed by its answer; TRL trains from where they diverge")
    return keep, out


# ====================================================================================== model loading


def _n_layers(config) -> int | None:
    for c in (getattr(config, "text_config", None), config):
        n = getattr(c, "num_hidden_layers", None) if c is not None else None
        if isinstance(n, int):
            return n
    return None


def _auto_classes():
    import transformers
    classes = [transformers.AutoModelForCausalLM]
    for extra in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
        if hasattr(transformers, extra):
            classes.append(getattr(transformers, extra))
    return classes


def model_from_config(config, trust_remote_code: bool = False):
    """A model for `config` and its class name (see empty_model for one that takes no memory)."""
    errors = []
    for auto in _auto_classes():
        try:
            m = auto.from_config(config, trust_remote_code=trust_remote_code)
            return m, type(m).__name__
        except (ValueError, KeyError, TypeError) as e:
            errors.append(f"{auto.__name__}: {e}")
    raise SystemExit("Couldn't build a model from this config:\n  " + "\n  ".join(errors))


def load_model(src: str, dtype, device_map, trust_remote_code: bool, quantization_config=None):
    import transformers
    major = int(transformers.__version__.split(".")[0])
    kw = {"trust_remote_code": trust_remote_code, ("dtype" if major >= 5 else "torch_dtype"): dtype}
    if device_map is not None:
        kw["device_map"] = device_map
    if quantization_config is not None:
        kw["quantization_config"] = quantization_config
    errors = []
    for auto in _auto_classes():
        try:
            m = auto.from_pretrained(src, **kw)
            return m, type(m).__name__
        except ValueError as e:
            errors.append(f"{auto.__name__}: {e}")
    raise SystemExit("Couldn't load the model:\n  " + "\n  ".join(errors))


def library_versions(extra=()) -> dict:
    out = {"python": platform.python_version(), "platform": f"{platform.system()} {platform.machine()}"}
    for name in ("torch", "transformers", "peft", "trl", "accelerate", "datasets", "safetensors", *extra):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "?")
        except Exception:  # noqa: BLE001 — not installed: recorded as such
            out[name] = None
    return out


# ====================================================================================== reporting


def say(*a):
    print(*a, flush=True)


def print_targets(rep: dict, limit: int = 40):
    say(f"  targets     {rep['targets']}: {len(rep['selected'])} linear layers")
    for pat, n in list(rep["by_pattern"].items())[:limit]:
        say(f"                {n:5d}  {pat}")
    if len(rep["by_pattern"]) > limit:
        say(f"                ... and {len(rep['by_pattern']) - limit} more patterns (all in train_manifest.json)")
    if rep["excluded"]:
        say("              kept frozen: " + ", ".join(f"{k} ({v})" for k, v in rep["excluded"].items()))


def print_module_list(model, rep: dict, cls: str, n_layers):
    say(f"Linear layers in {cls} ({'%d decoder layers' % n_layers if n_layers else 'layer count unknown'}); "
        f"'*' stands for a number:")
    rows = Counter()
    status = {}
    sel = set(rep["selected"])
    for name, module in model.named_modules():
        if not name or not is_linear(module):
            continue
        pat = name_pattern(name)
        rows[pat] += 1
        if name in sel:
            status[pat] = "TRAIN"
        elif pat not in status:
            r = exclusion_reason(name, n_layers)
            status[pat] = f"frozen: {r}" if r else "not targeted"
    width = max((len(p) for p in rows), default=10)
    for pat, n in sorted(rows.items()):
        say(f"  {n:5d}  {pat:<{width}}  {status[pat]}")
    params = Counter()
    for name, p in model.named_parameters():
        if p.dim() >= 3:
            params[name_pattern(name)] += 1
    if params:
        say("3-D parameters (fused experts, convolutions) aren't nn.Linear layers, so they are never targeted: " +
            ", ".join(f"{p} ({n})" for p, n in sorted(params.items())))
    say(f"With --targets {rep['targets']}: {len(rep['selected'])} layers would be trained.")


# ====================================================================================== the run


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Train a private LoRA adapter on chat data (attention-only by "
                                 "default). Nothing is uploaded.", formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_argument_group("model")
    src.add_argument("--base", help="the base model: a Hugging Face id or a local folder (config.json + weights)")
    src.add_argument("--gguf", help="a .gguf base, trained directly with --engine unsloth (Unsloth's GGUF training)")
    src.add_argument("--tokenizer", help="where to read the tokenizer and chat template (default: --base)")
    src.add_argument("--engine", choices=("peft", "unsloth"), default="peft",
                     help="peft: transformers + PEFT + TRL (default); unsloth: Unsloth's FastModel")
    src.add_argument("--trust-remote-code", action="store_true", help="allow model code shipped with the checkpoint")
    src.add_argument("--unsloth-kwargs", default="{}", metavar="JSON",
                     help="extra keyword arguments for Unsloth's from_pretrained, as JSON")
    src.add_argument("--offline", action="store_true", help="make no network calls (HF_HUB_OFFLINE=1)")
    src.add_argument("--dequantize-fp8", action="store_true",
                     help="load a block-FP8 checkpoint (GLM-5.3-Flash's official release) as bf16 while loading, with "
                     "transformers' FineGrainedFP8Config(dequantize=True) (not verified on GLM)")
    data = ap.add_argument_group("data")
    data.add_argument("--data", help="training conversations, JSONL of {messages: [...]}")
    data.add_argument("--val", help="validation conversations (default: a slice of --data, see --val-frac)")
    data.add_argument("--val-frac", type=float, default=0.05, help="share of conversations held out when there is "
                      "no --val (default 0.05; none below 20 conversations)")
    data.add_argument("--prefs", help="preference pairs for a DPO stage after training, JSONL")
    data.add_argument("--train-on", choices=("last", "all"), default="last",
                      help="last: the final assistant answer of each conversation (default); all: every answer")
    data.add_argument("--thinking", choices=("off", "on", "template"), default="off",
                      help="off: pass enable_thinking=False when the template supports it (default); on: True; "
                      "template: pass nothing")
    tg = ap.add_argument_group("what to train")
    tg.add_argument("--targets", default="attention", help="attention (default) | attention+shared | regex:PATTERN")
    tg.add_argument("--allow-experts", action="store_true",
                    help="let --targets regex: reach routed experts (llama.cpp can't convert those adapters)")
    tg.add_argument("--r", type=int, default=16, help="LoRA rank (default 16)")
    tg.add_argument("--alpha", type=float, default=16, help="LoRA alpha (default 16, = r: scale 1)")
    tg.add_argument("--dropout", type=float, default=0.0, help="LoRA dropout (default 0)")
    tr = ap.add_argument_group("training")
    tr.add_argument("--lr", type=float, default=2e-4, help="learning rate (default 2e-4)")
    tr.add_argument("--epochs", type=float, default=2, help="epochs (default 2)")
    tr.add_argument("--max-steps", type=int, default=-1, help="stop after this many optimizer steps (overrides --epochs)")
    tr.add_argument("--max-seq", type=int, default=1024, help="longest example in tokens (default 1024)")
    tr.add_argument("--batch", type=int, default=1, help="examples per device per step (default 1)")
    tr.add_argument("--grad-accum", type=int, default=4, help="gradient accumulation steps (default 4)")
    tr.add_argument("--warmup", type=int, default=5, help="warmup steps (default 5)")
    tr.add_argument("--optim", default="adamw_torch", help="optimizer name for transformers (default adamw_torch)")
    tr.add_argument("--seed", type=int, default=0, help="seed for data order, split and LoRA init (default 0)")
    prec = tr.add_mutually_exclusive_group()
    prec.add_argument("--bf16", dest="precision", action="store_const", const="bf16", help="train in bf16")
    prec.add_argument("--fp32", dest="precision", action="store_const", const="fp32", help="train in fp32")
    tr.add_argument("--grad-ckpt", choices=("auto", "on", "off"), default="auto",
                    help="gradient checkpointing (auto: on with a GPU)")
    tr.add_argument("--dpo-beta", type=float, default=0.1, help="DPO beta (default 0.1)")
    tr.add_argument("--dpo-lr", type=float, help="DPO learning rate (default: --lr / 4)")
    tr.add_argument("--dpo-epochs", type=float, default=1, help="DPO epochs (default 1)")
    out = ap.add_argument_group("output and checks")
    out.add_argument("--out", help="folder for the adapter, its chat template and train_manifest.json")
    out.add_argument("--check", type=int, default=2, help="after training, answer this many training prompts with "
                     "and without the adapter (default 2; 0: none)")
    out.add_argument("--check-prompt", action="append", default=[], help="another prompt to answer both ways")
    out.add_argument("--check-tokens", type=int, default=48, help="new tokens per check answer (default 48)")
    mode = ap.add_argument_group("modes")
    mode.add_argument("--list-modules", action="store_true", help="print the model's linear layers and which would "
                      "be trained (config only, no weights), then stop")
    mode.add_argument("--dry-run", action="store_true", help="check the data against the tokenizer and template, then stop")
    args = ap.parse_args(argv)
    if args.gguf and args.engine != "unsloth":
        ap.error("--gguf needs --engine unsloth (only Unsloth trains on a GGUF base)")
    if args.gguf and args.base:
        ap.error("give --base or --gguf, not both")
    if not (args.base or args.gguf):
        ap.error("give the base model: --base DIR_OR_ID (or --gguf FILE with --engine unsloth)")
    if args.list_modules and not args.base:
        ap.error("--list-modules reads a config.json: pass --base (for a GGUF, the Hugging Face folder or id it came from)")
    if not args.list_modules and not args.data:
        ap.error("--data is needed (JSONL of {messages: [...]})")
    if not (args.list_modules or args.dry_run) and not args.out:
        ap.error("--out is needed: where to save the adapter")
    if args.r < 1 or args.max_seq < 8 or args.batch < 1 or args.grad_accum < 1:
        ap.error("--r, --batch and --grad-accum must be at least 1, --max-seq at least 8")
    try:
        args.unsloth_extra = json.loads(args.unsloth_kwargs or "{}")
    except json.JSONDecodeError as e:
        ap.error(f"--unsloth-kwargs must be a JSON object: {e}")
    if not isinstance(args.unsloth_extra, dict):
        ap.error("--unsloth-kwargs must be a JSON object, e.g. '{\"gguf_packed\": true}'")
    return args


def plan(args) -> list[str]:
    src = args.gguf or args.base
    kind = "GGUF file" if args.gguf else ("local folder" if Path(src).exists() else "Hugging Face id (downloaded)")
    lines = ["Periscope LoRA training plan",
             f"  mode        {'list modules' if args.list_modules else 'dry run (no training)' if args.dry_run else 'train'}",
             f"  engine      {args.engine}" + ("" if args.engine == "peft" else " (needs a GPU; see Unsloth's guide)"),
             f"  base        {src} ({kind})"]
    if args.tokenizer:
        lines.append(f"  tokenizer   {args.tokenizer}")
    if args.gguf:
        v = gguf_package_version()
        lines.append(f"  gguf pkg    {v}" if v else f"  gguf pkg    not installed: training needs it (pip install "
                     f"\"gguf>={GGUF_MIN}\"); a dry run doesn't")
    if not args.list_modules:
        lines += [f"  data        {args.data}" + (f"; validation {args.val}" if args.val else f"; val-frac {args.val_frac}"),
                  f"  prefs       {args.prefs or 'none (no DPO stage)'}",
                  f"  answers     {'every assistant answer' if args.train_on == 'all' else 'the last assistant answer'} "
                  f"of each conversation; loss on answer tokens only",
                  f"  thinking    {args.thinking}"]
    lines += [f"  targets     {args.targets}" + (" (routed experts allowed)" if args.allow_experts else
                                                 "; experts, router, vision, embeddings/engram, lm_head stay frozen")]
    if not (args.list_modules or args.dry_run):
        steps = f"max {args.max_steps} steps" if args.max_steps > 0 else f"{args.epochs:g} epochs"
        lines += [f"  LoRA        r {args.r}, alpha {args.alpha:g}, dropout {args.dropout:g}",
                  f"  training    lr {args.lr:g}, {steps}, batch {args.batch} x grad-accum {args.grad_accum}, "
                  f"max {args.max_seq} tokens, seed {args.seed}, precision {args.precision or 'auto'}",
                  f"  output      {args.out}/ (adapter_model.safetensors, adapter_config.json, chat_template.jinja, "
                  f"train_manifest.json)"]
    lines.append("  privacy     data read from local files only; no hub pushes, no trackers (report_to=none)")
    return lines


def _quiet_env(offline: bool):
    import warnings
    warnings.filterwarnings("ignore", message=r".*gradient_checkpointing.*deprecated.*")
    os.environ.setdefault("WANDB_DISABLED", "true")
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


def import_unsloth():
    """Unsloth has to be imported before transformers, peft and trl (it patches them), so a training run imports
    it first; a dry run doesn't import it at all (it needs only the tokenizer)."""
    try:
        from unsloth import FastLanguageModel
        try:
            from unsloth import FastModel
        except ImportError:
            FastModel = None
        return FastModel, FastLanguageModel
    except ImportError as e:
        raise SystemExit(f"--engine unsloth: Unsloth isn't importable ({e}). Install it as Unsloth's Qwen4 guide says "
                         f"(https://unsloth.ai/docs/models/qwen4/train), with `pip install \"gguf>={GGUF_MIN}\"` too for "
                         f"--gguf, or use --engine peft with --base.") from None


GGUF_MIN = "0.10.0"     # transformers' floor for reading GGUF files (unsloth/_gguf_load.py GGUF_MIN_VERSION)


def gguf_package_version() -> str | None:
    """The installed `gguf` package's version, or None."""
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:
        return None
    try:
        return version("gguf")
    except PackageNotFoundError:
        return None


def require_gguf_package() -> str:
    """Unsloth reads a GGUF through transformers, which needs the `gguf` package (>= 0.10.0), and Unsloth doesn't
    install it by default (unsloth/_gguf_load.py, require_gguf_package). Stop before anything loads."""
    v = gguf_package_version()
    nums = tuple(int(x) for x in re.findall(r"\d+", v or "")[:3])
    if v is None or nums < tuple(int(x) for x in GGUF_MIN.split(".")):
        found = "isn't installed" if v is None else f"is {v}, older than {GGUF_MIN}"
        raise SystemExit(f"--gguf needs the `gguf` package (>= {GGUF_MIN}) to read the file, and it {found}. "
                         f"Install it with: pip install \"gguf>={GGUF_MIN}\"")
    return v


def unsloth_load_kwargs(args, extra: dict) -> dict:
    """Keyword arguments for Unsloth's from_pretrained. A GGUF goes in the form Unsloth documents
    (unsloth/_gguf_load.py, 2026.12): the folder that holds it as `model_name` and the file's name as `gguf_file`,
    so the other parts of a split model are found next to it. Unsloth reads the model's config from the GGUF, and
    for architectures only its packed loader knows (qwen4exp) it retries there itself. `extra` (--unsloth-kwargs,
    e.g. {"gguf_packed": true}) is added last and wins."""
    if args.gguf:
        g = Path(args.gguf).expanduser().resolve()
        kw = {"model_name": str(g.parent), "gguf_file": g.name}
    else:
        kw = {"model_name": args.base}
    kw.update(max_seq_length=args.max_seq, dtype=None, load_in_4bit=False, full_finetuning=False,
              trust_remote_code=args.trust_remote_code)
    kw.update(extra)
    return kw


def unsloth_peft_kwargs(FastModel, selected: list[str]) -> dict:
    """Unsloth's get_peft_model arguments for train_lora's selection, as full module names.

    FastModel's finetune_vision/language/attention/mlp switches are all left on. With any of them off, Unsloth sends
    an explicit list through unsloth_zoo's get_peft_regex, which reads every entry as a leaf name and rejects full
    names ("No layers to finetune?"); with all of them on, the list reaches PEFT as given (unsloth/models/vision.py
    get_peft_model, 2026.12: "Full paths carry the family choice; get_peft_regex would reject them"). Full names
    rather than leaf names, because bare gate_proj/up_proj/down_proj leaves would also make Unsloth add an MoE's
    routed experts (its target_parameters auto-detection). The scoping the switches would do is already in the
    selection (vision tower, experts, router, embeddings stay out), and check_attached() confirms the result."""
    kw = {"target_modules": list(selected)}
    if FastModel is not None:
        kw.update(finetune_vision_layers=True, finetune_language_layers=True, finetune_attention_modules=True,
                  finetune_mlp_modules=True)
    return kw


def _base_name(name: str) -> str:
    for prefix in ("base_model.model.",):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def lora_attached(model) -> list[str]:
    """The layers that carry a LoRA adapter after PEFT (or Unsloth) wrapped `model`, named as in the base model."""
    return sorted({_base_name(n) for n, m in model.named_modules() if hasattr(m, "lora_A") and hasattr(m, "base_layer")})


def check_attached(model, selected: list[str], allow_experts: bool = False) -> dict:
    """Check that the adapter sits exactly on the selected layers, and that no routed-expert weight trains (unless
    --allow-experts). Raises TargetError when not: an engine that attached LoRA elsewhere (an MoE's experts, which
    llama.cpp can't convert) must not train unnoticed."""
    attached = lora_attached(model)
    sel = set(selected)
    extra = [n for n in attached if n not in sel]
    missing = sorted(sel - set(attached))
    trainable = [_base_name(n) for n, p in model.named_parameters() if p.requires_grad]
    experts = sorted({n for n in trainable if exclusion_reason(n) == "routed experts"})
    # Anything else that trains outside the LoRA matrices (an engine adding embeddings to modules_to_save, say):
    # allowed, but recorded and printed.
    other = sorted({n for n in trainable if not any(s.startswith("lora_") for s in n.split(".")) and n not in experts})
    rep = {"attached": len(attached), "selected": len(sel), "matches_selection": not extra and not missing,
           "extra": extra, "missing": missing, "trainable_expert_parameters": experts,
           "other_trainable_parameters": other}
    if experts and not allow_experts:
        raise TargetError(f"{len(experts)} routed-expert weights would train (e.g. {experts[0]}): {EXPERT_ISSUE}. "
                          f"The engine added them on its own; nothing was trained.")
    if extra or missing:
        raise TargetError(f"the adapter isn't on the layers train_lora selected: {len(extra)} extra "
                          f"(e.g. {extra[:3]}), {len(missing)} missing (e.g. {missing[:3]}). Nothing was trained.")
    return rep


def empty_model(config, trust_remote_code: bool = False):
    """The model for `config` with every tensor on PyTorch's meta device: names and shapes, no memory, whatever its
    size. torch.device("meta") catches tensors a model makes itself (fused expert parameters built with torch.empty),
    which accelerate.init_empty_weights alone lets through to real memory."""
    import torch
    from accelerate import init_empty_weights
    with init_empty_weights(), torch.device("meta"):
        return model_from_config(config, trust_remote_code)


def list_modules(args) -> int:
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(args.base, trust_remote_code=args.trust_remote_code)
    model, cls = empty_model(config, args.trust_remote_code)
    n_layers = _n_layers(config)
    rep = select_targets(model, args.targets, args.allow_experts, n_layers, strict=False)
    print_module_list(model, rep, cls, n_layers)
    return 0


def load_tokenizer(src: str, trust_remote_code: bool):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(src, trust_remote_code=trust_remote_code)
    if not template_text(tok):
        raise SystemExit(f"The tokenizer at {src} has no chat template; this script trains chat answers and needs one.")
    return tok


def gather_data(args, tokenizer, kw) -> tuple[list, list, list, dict]:
    """Train / val / prefs examples after every check, and the data part of the manifest."""
    info = {"files": {}, "dropped": []}
    train_ex, dropped, counts = chat_examples(args.data, args.train_on)
    info["files"]["train"] = {"path": args.data, "sha256": sha256_file(args.data), **counts}
    info["dropped"] += dropped
    if args.val:
        val_ex, vdropped, vcounts = chat_examples(args.val, args.train_on)
        info["files"]["val"] = {"path": args.val, "sha256": sha256_file(args.val), **vcounts}
        info["dropped"] += vdropped
        info["split"] = f"validation from {args.val}"
        overlap = val_overlap(train_ex, val_ex)
        if overlap:
            info["val_overlap"] = overlap
            info["val_overlap_note"] = (f"{overlap} validation examples repeat a training conversation word for word: "
                                        f"their validation loss measures memorisation")
    else:
        train_ex, val_ex, info["split"] = split_train_val(train_ex, args.val_frac, args.seed)
    prefs = []
    if args.prefs:
        prefs, pdropped, pcounts = pref_examples(args.prefs)
        info["files"]["prefs"] = {"path": args.prefs, "sha256": sha256_file(args.prefs), **pcounts}
        info["dropped"] += pdropped
    train_ex, info["train_tokens"] = measure(tokenizer, train_ex, args.max_seq, kw)
    info["dropped"] += [{"file": args.data, **d} for d in info["train_tokens"]["dropped_prompt_too_long"]]
    if val_ex:
        val_ex, info["val_tokens"] = measure(tokenizer, val_ex, args.max_seq, kw)
        info["dropped"] += [{"file": args.val or args.data, **d} for d in info["val_tokens"]["dropped_prompt_too_long"]]
    info["sizes"] = {"train": len(train_ex), "val": len(val_ex), "prefs": len(prefs)}
    info["dropped_by_reason"] = dict(Counter(d["kind"] for d in info["dropped"]))
    return train_ex, val_ex, prefs, info


def print_data(info: dict):
    t = info["train_tokens"]
    say(f"  examples    train {info['sizes']['train']}, validation {info['sizes']['val']} ({info['split']}), "
        f"preference pairs {info['sizes']['prefs']}")
    say(f"  tokens      min {t['tokens']['min']}, median {t['tokens']['median']}, p95 {t['tokens']['p95']}, "
        f"max {t['tokens']['max']} (limit {t['max_seq']}); {t['over_max_seq']} over the limit, {t['truncated']} "
        f"would be cut at the end, {len(t['dropped_prompt_too_long'])} dropped (prompt alone too long)")
    if t["prompt_not_prefix"]:
        say(f"  note        {t['prompt_not_prefix']} examples: {t['prompt_not_prefix_note']}")
    if info["dropped"]:
        say(f"  dropped     {len(info['dropped'])} rows: " +
            "; ".join(f"{k} ({v})" for k, v in info["dropped_by_reason"].items()))
    if info.get("val_overlap"):
        say(f"  warning     {info['val_overlap_note']}")


def _dataset(rows: list[dict], kw: dict, keys=("prompt", "completion")):
    from datasets import Dataset
    recs = []
    for r in rows:
        rec = {k: r[k] for k in keys}
        if kw:
            rec["chat_template_kwargs"] = dict(kw)
        recs.append(rec)
    return Dataset.from_list(recs)


def _precision(args):
    import torch
    cuda = torch.cuda.is_available()
    if args.precision == "bf16" or (args.precision is None and cuda and torch.cuda.is_bf16_supported()):
        return "bf16", torch.bfloat16, cuda
    return "fp32", torch.float32, cuda


def mask_check(trainer, tokenizer) -> dict:
    """Decode the tokens the first training example is trained on (labels != -100)."""
    ds = trainer.train_dataset
    row = ds[0]
    ids, labels = row["input_ids"], row.get("labels")
    if labels is None:
        cm = row.get("completion_mask")
        labels = [t if m else -100 for t, m in zip(ids, cm)] if cm is not None else ids
    trained = [t for t, l in zip(ids, labels) if l != -100]
    zero = 0
    for r in ds:
        lab = r.get("labels")
        if lab is not None and all(x == -100 for x in lab):
            zero += 1
    return {"example": 0, "tokens": len(ids), "trained_tokens": len(trained), "masked_tokens": len(ids) - len(trained),
            "trained_text": tokenizer.decode(trained), "full_text": tokenizer.decode(list(ids)),
            "examples_with_no_trained_tokens": zero}


def greedy(model, tokenizer, prompt: list, kw: dict, n: int) -> str:
    import torch
    enc = tokenizer.apply_chat_template(prompt, tokenize=True, return_dict=True, add_generation_prompt=True, **kw)
    ids = torch.tensor([list(enc["input_ids"])], device=next(model.parameters()).device)
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def run_checks(model, tokenizer, args, train_ex, kw) -> list[dict]:
    prompts = [(e["prompt"], e["completion"][0]["content"]) for e in train_ex[:max(0, args.check)]]
    prompts += [([{"role": "user", "content": p}], None) for p in args.check_prompt]
    if not prompts:
        return []
    model.eval()
    out = []
    for prompt, expected in prompts:
        with_adapter = greedy(model, tokenizer, prompt, kw, args.check_tokens)
        try:
            with model.disable_adapter():
                without = greedy(model, tokenizer, prompt, kw, args.check_tokens)
        except (AttributeError, ValueError):
            without = None
        out.append({"prompt": prompt[-1]["content"], "expected": expected, "with_adapter": with_adapter,
                    "without_adapter": without})
    return out


def save_adapter(model, out: Path):
    """Save the trained adapter only (not TRL's frozen 'ref' copy), without PEFT's empty model card, and drop the
    trainer's scratch folders when they are empty (checkpoints are never saved)."""
    names = list(getattr(model, "peft_config", {}) or [])
    kw = {"selected_adapters": ["default"]} if "default" in names and len(names) > 1 else {}
    model.save_pretrained(str(out), **kw)
    card = out / "README.md"
    if card.exists() and "Model Card for Model ID" in card.read_text(encoding="utf-8", errors="replace"):
        card.unlink()
    for scratch in ("trainer", "trainer-dpo"):
        d = out / scratch
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()


def loss_curve(history: list[dict]) -> list[dict]:
    keep = ("step", "epoch", "loss", "learning_rate", "grad_norm")
    return [{k: h[k] for k in keep if k in h} for h in history if "loss" in h]


def train(args) -> int:
    started = time.time()
    FastModel = FastLanguageModel = None
    if args.engine == "unsloth" and not args.dry_run:
        if args.gguf:
            if not Path(args.gguf).expanduser().is_file():
                raise SystemExit(f"--gguf {args.gguf}: no such file (for a split model, give its first part)")
            require_gguf_package()
        FastModel, FastLanguageModel = import_unsloth()      # before transformers, peft and trl
    import torch
    import transformers
    from transformers import set_seed
    set_seed(args.seed)
    tok_src = args.tokenizer or args.base
    if args.engine == "unsloth" and not tok_src:
        tok_src = None    # Unsloth returns its own tokenizer from the GGUF; checked below
    tokenizer = load_tokenizer(tok_src, args.trust_remote_code) if tok_src else None
    if tokenizer is None and args.dry_run:
        raise SystemExit("--dry-run with --gguf needs --tokenizer (the base's Hugging Face folder or id)")
    manifest = {"format": MANIFEST_FORMAT, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "argv": sys.argv[1:], "private": True, "uploaded": "nothing (report_to=none, no hub pushes)"}
    kw, think = thinking_kwargs(tokenizer, args.thinking) if tokenizer else ({}, {"asked": args.thinking})
    manifest["thinking"] = think
    if tokenizer is not None:
        say(f"  thinking    {args.thinking}: template supports enable_thinking: "
            f"{'yes' if think['template_supports_enable_thinking'] else 'no'}; passed {think['passed'] or 'nothing'}")
        train_ex, val_ex, prefs, info = gather_data(args, tokenizer, kw)
        manifest["data"] = info
        print_data(info)
    if args.dry_run:
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            (Path(args.out) / "dry_run.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
        say("Dry run: stopping before loading the model.")
        return 0

    precision, dtype, cuda = _precision(args)
    n_gpu = torch.cuda.device_count() if cuda else 0
    device_map = "auto" if n_gpu > 1 and "WORLD_SIZE" not in os.environ else None
    if args.engine == "unsloth":
        loader = FastModel or FastLanguageModel
        load_kw = unsloth_load_kwargs(args, args.unsloth_extra)
        manifest["unsloth_load"] = {k: v for k, v in load_kw.items() if v is None or isinstance(v, (str, int, float, bool))}
        say(f"  unsloth     {loader.__name__}.from_pretrained(model_name={load_kw['model_name']!r}" +
            (f", gguf_file={load_kw['gguf_file']!r}" if load_kw.get("gguf_file") else "") + ", ...)")
        try:
            model, utok = loader.from_pretrained(**load_kw)
        except Exception as e:  # noqa: BLE001 — explained, then re-raised
            if args.gguf:
                raise SystemExit(f"Unsloth couldn't load {args.gguf} ({type(e).__name__}: {e}).\nCheck that the "
                                 f"Unsloth you installed trains on GGUF files of this architecture (Unsloth's Qwen4 "
                                 f"guide), and that a split model's other parts sit next to this file. Options for "
                                 f"from_pretrained go in --unsloth-kwargs (JSON). The fallback is the 16-bit route: "
                                 f"--base with the Hugging Face checkpoint and --engine peft (README step 3)."
                                 ) from e
            raise
        if tokenizer is None:
            tokenizer = getattr(utok, "tokenizer", utok)
            kw, think = thinking_kwargs(tokenizer, args.thinking)
            manifest["thinking"] = think
            train_ex, val_ex, prefs, info = gather_data(args, tokenizer, kw)
            manifest["data"] = info
            print_data(info)
        model_cls = type(model).__name__
    else:
        base = str(Path(args.base).resolve()) if Path(args.base).exists() else args.base
        qc = None
        if args.dequantize_fp8:
            from transformers import FineGrainedFP8Config
            qc = FineGrainedFP8Config(dequantize=True)
            manifest["dequantize_fp8"] = "the FP8 checkpoint was dequantized to bf16 while loading"
        model, model_cls = load_model(base, dtype, device_map, args.trust_remote_code, qc)
    if not train_ex:
        raise SystemExit("No training examples left after the checks (see 'dropped' above).")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        manifest["pad_token_note"] = "the tokenizer had no pad token: set to its eos token"
    n_layers = _n_layers(model.config)
    rep = select_targets(model, args.targets, args.allow_experts, n_layers, strict=True)
    print_targets(rep)
    gc = cuda if args.grad_ckpt == "auto" else args.grad_ckpt == "on"
    from peft import LoraConfig
    lora_kw = dict(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none")
    attached = None
    if args.engine == "unsloth":
        get_peft = (FastModel or FastLanguageModel).get_peft_model
        model = get_peft(model, use_gradient_checkpointing="unsloth" if gc else False, random_state=args.seed,
                         **lora_kw, **unsloth_peft_kwargs(FastModel, rep["selected"]))
        attached = check_attached(model, rep["selected"], args.allow_experts)
        peft_config = None
    else:
        peft_config = LoraConfig(task_type="CAUSAL_LM", target_modules=rep["selected"], **lora_kw)

    from trl import SFTConfig, SFTTrainer
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = SFTConfig(output_dir=str(out / "trainer"), num_train_epochs=args.epochs, max_steps=args.max_steps,
                    per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
                    gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, warmup_steps=args.warmup,
                    lr_scheduler_type="linear", optim=args.optim, weight_decay=0.0, logging_steps=1,
                    save_strategy="no", eval_strategy="no", report_to="none", push_to_hub=False, seed=args.seed,
                    data_seed=args.seed, max_length=args.max_seq, packing=False, completion_only_loss=True,
                    bf16=precision == "bf16", fp16=False, gradient_checkpointing=gc, use_cpu=not cuda,
                    dataloader_num_workers=0, disable_tqdm=True)
    train_ds = _dataset(train_ex, kw)
    eval_ds = _dataset(val_ex, kw) if val_ex else None
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds, eval_dataset=eval_ds,
                         processing_class=tokenizer, peft_config=peft_config)
    if attached is None:
        attached = check_attached(trainer.model, rep["selected"], args.allow_experts)
    say(f"  attached    LoRA on {attached['attached']} layers: the {attached['selected']} selected, nothing else")
    if attached["other_trainable_parameters"]:
        say(f"  note        {len(attached['other_trainable_parameters'])} weights outside the LoRA matrices train too "
            f"(e.g. {attached['other_trainable_parameters'][0]}); all listed in train_manifest.json")
    mc = mask_check(trainer, tokenizer)
    manifest["mask_check"] = mc
    say(f"  mask check  example 0: {mc['trained_tokens']} of {mc['tokens']} tokens trained: {mc['trained_text']!r}")
    if mc["examples_with_no_trained_tokens"]:
        raise SystemExit(f"{mc['examples_with_no_trained_tokens']} examples have no answer tokens after tokenizing; "
                         f"check the chat template.")
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())
    say(f"  loaded      {model_cls}; {trainable:,} trainable of {total:,} parameters ({100 * trainable / max(1, total):.3f}%);"
        f" {precision} on {'%d GPU(s)' % n_gpu if cuda else 'CPU'}" + (" (naive model parallel)" if device_map else ""))
    eval_before = trainer.evaluate()["eval_loss"] if eval_ds is not None else None
    t0 = time.time()
    result = trainer.train()
    sft_seconds = time.time() - t0
    eval_after = trainer.evaluate()["eval_loss"] if eval_ds is not None else None
    curve = loss_curve(trainer.state.log_history)
    first, last = (curve[0]["loss"], curve[-1]["loss"]) if curve else (None, None)
    say(f"  trained     {trainer.state.global_step} steps in {sft_seconds:.0f}s; loss {first} -> {last}" +
        (f"; validation loss {eval_before:.4f} -> {eval_after:.4f}" if eval_before is not None else ""))
    stages = [{"stage": "sft", "steps": trainer.state.global_step, "seconds": round(sft_seconds, 1),
               "train_loss": result.training_loss, "loss_curve": curve, "loss_first": first, "loss_last": last,
               "val_loss_before": eval_before, "val_loss_after": eval_after}]
    model = trainer.model

    if prefs:
        from trl import DPOConfig, DPOTrainer
        dcfg = DPOConfig(output_dir=str(out / "trainer-dpo"), num_train_epochs=args.dpo_epochs,
                         per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.grad_accum,
                         learning_rate=args.dpo_lr or args.lr / 4, beta=args.dpo_beta, max_length=args.max_seq,
                         logging_steps=1, save_strategy="no", report_to="none", push_to_hub=False, seed=args.seed,
                         data_seed=args.seed, bf16=precision == "bf16", fp16=False, gradient_checkpointing=gc,
                         use_cpu=not cuda, dataloader_num_workers=0, disable_tqdm=True, warmup_steps=0)
        dtrainer = DPOTrainer(model=model, ref_model=None, args=dcfg,
                              train_dataset=_dataset(prefs, kw, keys=("prompt", "chosen", "rejected")),
                              processing_class=tokenizer)
        t0 = time.time()
        dres = dtrainer.train()
        dcurve = loss_curve(dtrainer.state.log_history)
        stages.append({"stage": "dpo", "steps": dtrainer.state.global_step, "seconds": round(time.time() - t0, 1),
                       "train_loss": dres.training_loss, "loss_curve": dcurve, "beta": args.dpo_beta,
                       "reference": "a frozen copy of the adapter as it stood after the supervised stage (TRL's "
                                    "'ref' adapter); only the trained 'default' adapter is saved"})
        say(f"  DPO         {dtrainer.state.global_step} steps; loss {dcurve[0]['loss'] if dcurve else None} -> "
            f"{dcurve[-1]['loss'] if dcurve else None}")
        model = dtrainer.model

    checks = run_checks(model, tokenizer, args, train_ex, kw)
    for c in checks:
        say(f"  check       {c['prompt'][:60]!r}\n                with adapter:    {c['with_adapter'][:100]!r}\n"
            f"                without adapter: {(c['without_adapter'] or '')[:100]!r}")
    save_adapter(model, out)
    (out / "chat_template.jinja").write_text(template_text(tokenizer), encoding="utf-8")
    manifest.update({
        "engine": args.engine, "model_class": model_cls,
        "base": {"source": args.gguf or args.base, "kind": "gguf" if args.gguf else
                 ("local" if Path(args.base).exists() else "hub"),
                 **({"config_sha256": sha256_file(Path(args.base) / "config.json")}
                    if args.base and (Path(args.base) / "config.json").exists() else {}),
                 **({"gguf_bytes": Path(args.gguf).stat().st_size} if args.gguf else {})},
        "tokenizer": tok_src or "from the GGUF (Unsloth)",
        "chat_template_sha256": hashlib.sha256(template_text(tokenizer).encode()).hexdigest(),
        "targets": {"mode": args.targets, "allow_experts": args.allow_experts, "count": len(rep["selected"]),
                    "by_pattern": rep["by_pattern"], "excluded": rep["excluded"],
                    "excluded_patterns": rep["excluded_patterns"], "not_targeted": rep["not_targeted"],
                    "modules": rep["selected"], "attached": attached},
        "hyperparameters": {"r": args.r, "alpha": args.alpha, "dropout": args.dropout, "lr": args.lr,
                            "epochs": args.epochs, "max_steps": args.max_steps, "max_seq": args.max_seq,
                            "batch": args.batch, "grad_accum": args.grad_accum, "warmup": args.warmup,
                            "optim": args.optim, "scheduler": "linear", "seed": args.seed, "precision": precision,
                            "gradient_checkpointing": gc, "train_on": args.train_on,
                            "dpo": {"beta": args.dpo_beta, "lr": args.dpo_lr or args.lr / 4,
                                    "epochs": args.dpo_epochs} if prefs else None},
        "loss": "answer tokens only (TRL prompt-completion, completion_only_loss)",
        "stages": stages, "checks": checks,
        "devices": {"cuda": cuda, "gpus": n_gpu, "device_map": device_map},
        "libraries": library_versions(("unsloth",) if args.engine == "unsloth" else ()),
        "transformers_version": transformers.__version__,
        "seconds": round(time.time() - started, 1),
        "files": sorted(p.name for p in out.iterdir() if p.is_file()) + ["train_manifest.json"],
    })
    (out / "train_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False, default=str))
    say(f"Saved the adapter in {out}/ (adapter_model.safetensors, adapter_config.json, chat_template.jinja, "
        f"train_manifest.json).")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    _quiet_env(args.offline)
    for line in plan(args):
        say(line)
    try:
        if args.list_modules:
            return list_modules(args)
        return train(args)
    except TargetError as e:
        say(f"error: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
