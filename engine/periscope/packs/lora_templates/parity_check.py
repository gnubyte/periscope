#!/usr/bin/env python3
r"""parity_check.py - Hugging Face transformers vs llama-server parity check for Qwen4 (llama.cpp arch "qwen4exp").

What it does
------------
For ~20 fixed prompts (chat-templated and raw) it compares the model served by a running llama-server
(any GGUF of Qwen/Qwen4-35B-A3B: BF16, Q8_0, Q6_K, Q4_K_M, ...) with the transformers reference:

  1. Chat template: the string HF's tokenizer renders vs the server's /apply-template   (informational)
  2. Tokenization:  HF token ids vs the server's /tokenize of the same text              (PASS/FAIL)
  3. Model:         the server generates N greedy tokens from the *HF token ids* (so a tokenizer
                    difference cannot leak into the model comparison), with "cache_prompt": false and
                    the top-K logprobs of every step. The same prompt + the server's tokens are then run
                    through HF in one teacher-forced forward pass, which gives HF's log-softmax at every
                    step on the identical context. Compared per step:
                      - top-1 agreement (HF argmax == server argmax); a top-1 flip where either side's
                        top-2 gap is below --tie-eps nats is counted as a near-tie, not an error
                      - |logprob_server - logprob_HF| for the server's top-1 token (median) and for every
                        top-K token the server gives >= 1 % (p95); rarer tail tokens are noisy under any
                        quantization and do not change what is generated
                      - greedy prefix: how many leading generated tokens both sides would pick
                    Teacher forcing means a single early flip does not cascade into the rest of the
                    sequence, and "HF argmax == server token at every step" is exactly "greedy outputs
                    are identical".

PASS/FAIL thresholds depend on the GGUF type (from the server's /props model_ftype, else the file name,
or --quant). A structural bug - e.g. the wrong output-gate activation, a mis-ordered tensor - gives
top-1 agreement far below 90 % and median logprob errors of tenths of a nat to whole nats;
quantization noise gives a few near-tie flips and errors of a few hundredths of a nat. Thresholds can
be overridden on the command line.

Interpreting a FAIL
-------------------
* tokenizer FAIL only: the GGUF's tokenizer (pre-tokenizer type, special tokens) differs from HF; the
  model comparison still used HF ids. Production text prompts would be tokenized differently.
* model FAIL with top-1 agreement well under ~0.8 and median |dlogprob| >= ~0.3: the computation differs
  (conversion or runtime). Note the build (printed) and the GGUF's origin, and rerun with a BF16 or Q8_0
  GGUF to rule out the quantization.
* model FAIL just outside the band for a 4-bit or lower GGUF: most likely quantization; rerun with Q8_0.

Memory: run it in two phases on a 128 GB DGX Spark
--------------------------------------------------
Qwen4-35B-A3B has ~35B trunk parameters plus ~20.5B PLE n-gram embedding parameters (~56B total,
HF blog), i.e. ~110 GB in bf16. That does not fit next to a running llama-server in 128 GB of unified
memory, so the script runs in two phases (the default, --phase all, does both in one process when
everything fits, e.g. on a bigger box or a tiny test model):

  # phase 1: llama-server running, no HF weights loaded (only the tokenizer, a few MB)
  python parity_check.py --phase server --server http://127.0.0.1:8080 --hf-model Qwen/Qwen4-35B-A3B \
         --out parity_server.json
  # stop llama-server, free the memory, then
  # phase 2: HF bf16 on the GPU
  python parity_check.py --phase hf --hf-model Qwen/Qwen4-35B-A3B --in parity_server.json \
         --report parity_report.json

Phase 2 needs ~110-115 GB: stop llama-server and other GPU processes first. CPU and GPU share the
Spark's memory, so --device cpu does not shrink the footprint (it only runs slower). --device-map is
passed through to from_pretrained for other setups.

Requirements: python >= 3.10, torch, transformers >= 5.27 (has qwen4_moe / qwen4_exp), numpy.
No other packages (HTTP via urllib). The server must be a llama.cpp build with the qwen4exp arch;
start it as you normally do. Speculative decoding (MTP / --spec-type) and the prompt cache do not
change greedy results in principle, but for a clean measurement start the server without
--spec-type and leave -np 1; the script always sends "cache_prompt": false and checks that the
server evaluated exactly the prompt tokens it was sent.

llama-server returns no logprobs for a generated token after which the text ends inside a multi-byte
UTF-8 character (CJK, emoji with byte-level BPE); the script realigns completion_probabilities with
the full "tokens" list and checks only top-1 agreement on those steps.

Known, expected differences (not bugs)
--------------------------------------
* QSA block selection ties: once a query sees more than 512 complete 4-token blocks (prompt
  > 2048 tokens), both sides pick the top 512 blocks by indexer score. Scores are sums of ReLUs, so
  exact zeros tie; torch.topk and ggml_top_k break ties differently. --long adds one ~3000-token
  prompt to exercise this path; it is reported separately and is not part of the verdict.
* bf16 (HF) vs f32 accumulation (ggml) and the GGUF quantization: covered by the tolerances.

Exit code: 0 = PASS, 1 = FAIL, 2 = INCONCLUSIVE / error.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_PROMPTS = [
    {"type": "chat", "messages": [{"role": "user", "content": "What is the capital of Australia? Answer in one word."}]},
    {"type": "chat", "messages": [{"role": "user", "content": "Write a haiku about the ocean."}]},
    {"type": "chat", "messages": [{"role": "user", "content": "Explain what a hash table is in two sentences."}]},
    {"type": "chat", "messages": [{"role": "user", "content": "Translate to French: The weather is nice today and I want to go for a walk."}]},
    {"type": "chat", "messages": [{"role": "user", "content": "用一句话介绍长城。"}]},
    {"type": "chat", "messages": [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number."}]},
    {"type": "chat", "messages": [{"role": "user", "content": "What is 17 * 23? Show the steps."}]},
    {"type": "chat", "messages": [{"role": "user", "content": "List the three primary colors as a JSON array."}]},
    {"type": "chat", "messages": [{"role": "system", "content": "You are a terse assistant."},
                                  {"role": "user", "content": "Why is the sky blue?"}]},
    {"type": "chat", "messages": [{"role": "user", "content": "My name is Ada."},
                                  {"role": "assistant", "content": "Nice to meet you, Ada!"},
                                  {"role": "user", "content": "What is my name?"}]},
    {"type": "raw", "text": "The quick brown fox jumps over the lazy dog. The quick brown fox"},
    {"type": "raw", "text": "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n"},
    {"type": "raw", "text": "Once upon a time, in a small village by the sea,"},
    {"type": "raw", "text": "1, 2, 3, 5, 8, 13, 21,"},
    {"type": "raw", "text": "<html>\n<head>\n<title>"},
    {"type": "raw", "text": "Albert Einstein was born in"},
    {"type": "raw", "text": "La capitale de l'Italie est"},
    {"type": "raw", "text": "Emoji test 🙂🚀 and   multiple   spaces\n\n\tand tabs:"},
    {"type": "raw", "text": "SELECT name, COUNT(*) FROM users WHERE"},
    {"type": "raw", "text": (
        "The history of the printing press begins in the fifteenth century, when Johannes Gutenberg combined "
        "movable metal type, oil-based inks and a wooden press adapted from wine and olive presses. Before him, "
        "books in Europe were copied by hand, which made them rare and expensive. Within fifty years presses "
        "were running in more than two hundred cities, and millions of volumes had been printed. The spread of "
        "printed books changed science, religion and politics: scholars could compare identical copies, errors "
        "could be corrected in later editions, and ideas travelled faster than ever before. Historians still "
        "debate how quickly literacy rose as a result, but most agree that the press was one of the most "
        "important inventions of the second millennium. In the following centuries,")},
]

# (min top-1 agreement excluding near-ties, max median |dlogprob top-1|, max p95 |dlogprob| over top-K,
#  min fraction of prompts whose first generated token agrees)
THRESHOLDS = {
    "bf16": (0.99, 0.03, 0.15, 0.95),
    "f16":  (0.99, 0.03, 0.15, 0.95),
    "f32":  (0.99, 0.03, 0.15, 0.95),
    "q8_0": (0.98, 0.05, 0.25, 0.90),
    "q6_k": (0.97, 0.08, 0.40, 0.90),
    "q5_k": (0.96, 0.10, 0.50, 0.85),
    "q4_k": (0.93, 0.15, 0.80, 0.85),
    "low":  (0.88, 0.25, 1.20, 0.80),   # Q3 / IQ / unknown
}


def detect_quant(model_path: str, ftype: str = "") -> str:
    # llama-server /props "model_ftype" (llama_ftype_name, e.g. "Q4_K - Medium", "BF16") when present, else the file name
    p = (ftype or "").lower().replace(" - ", "_").replace(" ", "_") or model_path.lower()
    if p.startswith("all_f32"):
        return "f32"
    for pat, q in ((r"bf16", "bf16"), (r"(?<![a-z])f16", "f16"), (r"f32", "f32"), (r"q8_0", "q8_0"),
                   (r"q6_k", "q6_k"), (r"q5_k|q5_0|q5_1", "q5_k"), (r"q4_k|q4_0|q4_1|mxfp4|nvfp4", "q4_k")):
        if re.search(pat, p):
            return q
    return "low"


# ----------------------------------------------------------------------------------------------- HTTP

# The llama-server API key, when it runs with --api-key (Spark Swapper's cards do). Read from the environment variable
# --api-key-env names, never from the command line, and sent only as a bearer header.
API_KEY: str | None = None


def http_json(url: str, body: dict | None = None, timeout: float = 600.0) -> dict:
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    req = urllib.request.Request(url, data=data, headers=headers, method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{url}: HTTP {e.code}: {e.read().decode(errors='replace')[:500]}") from None


# ----------------------------------------------------------------------------------------------- prompts

def load_prompts(args) -> list[dict]:
    prompts = list(DEFAULT_PROMPTS)
    if args.prompts:
        p = Path(args.prompts)
        if p.suffix == ".json":
            prompts = json.loads(p.read_text())
        else:
            prompts = [{"type": "raw", "text": line} for line in p.read_text().splitlines() if line.strip()]
    for i, pr in enumerate(prompts):
        pr.setdefault("name", f"p{i:02d}-{pr['type']}")
        pr["in_verdict"] = True
    if args.long:
        base = DEFAULT_PROMPTS[-1]["text"] + " "
        prompts.append({"type": "raw", "name": "long-qsa-selection", "text": base * 30, "in_verdict": False,
                        "target_tokens": args.long})
    return prompts


def load_tokenizer(args):
    from transformers import AutoTokenizer

    src = args.tokenizer or args.hf_model
    try:
        return AutoTokenizer.from_pretrained(src, trust_remote_code=args.trust_remote_code)
    except Exception as e:  # noqa: BLE001
        # some Qwen4 repos keep the tokenizer in tokenizer-compat/ (llama.cpp's converter looks there too)
        try:
            return AutoTokenizer.from_pretrained(src, subfolder="tokenizer-compat", trust_remote_code=args.trust_remote_code)
        except Exception:  # noqa: BLE001
            raise e from None


def render(tok, pr: dict, template_kwargs: dict) -> str:
    if pr["type"] == "chat":
        return tok.apply_chat_template(pr["messages"], add_generation_prompt=True, tokenize=False, **template_kwargs)
    return pr["text"]


def hf_ids(tok, text: str) -> list[int]:
    return list(tok(text, add_special_tokens=False)["input_ids"])


# llama-server attaches no logprobs to a generated token after which the generated text ends inside a
# multi-byte UTF-8 character (server-context.cpp process_token: slot.add_token is skipped while
# validate_utf8() reports a cut-off character); the probs entry of the token that completes the
# character carries on. Byte-level BPE (Qwen) splits CJK characters and emoji across tokens, so
# completion_probabilities can be shorter than "tokens". Align them by replaying that rule.

def _gpt2_byte_decoder() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class TokenBytes:
    def __init__(self, tok):
        self.tok = tok
        vocab = tok.get_vocab()
        self.byte_level = "\u0120" in vocab or "\u010a" in vocab  # "Ġ" / "Ċ": GPT-2 style byte-level BPE
        self.bd = _gpt2_byte_decoder()
        # control tokens render as "" in llama-server (no --special); user-defined added tokens render as text
        self.special = set(getattr(tok, "all_special_ids", []) or [])
        for tid, at in (getattr(tok, "added_tokens_decoder", {}) or {}).items():
            if getattr(at, "special", False):
                self.special.add(int(tid))
        self.control_re = re.compile(r"<\|[^|]*\|>|</?s>|<unk>|<pad>")

    def __call__(self, tid: int) -> bytes:
        s = self.tok.convert_ids_to_tokens(int(tid))
        if s is None:
            return b""
        if tid in self.special or self.control_re.fullmatch(s):
            return b""
        m = re.fullmatch(r"<0x([0-9A-Fa-f]{2})>", s)
        if m:
            return bytes([int(m.group(1), 16)])
        if self.byte_level and all(ch in self.bd for ch in s):
            return bytes(self.bd[ch] for ch in s)
        return s.replace("\u2581", " ").encode()


def utf8_cut(buf: bytes) -> bool:
    """llama.cpp validate_utf8(text) < text.size(): the text ends inside a multi-byte character."""
    n = len(buf)
    for i in range(1, min(4, n) + 1):
        c = buf[n - i]
        if (c & 0xE0) == 0xC0 and i < 2:
            return True
        if (c & 0xF0) == 0xE0 and i < 3:
            return True
        if (c & 0xF8) == 0xF0 and i < 4:
            return True
    return False


def align_probs(tokens: list[int], probs: list[dict], tb: TokenBytes) -> tuple[list, str]:
    """Return one top-logprob list (or None) per generated token, and how the alignment was made."""
    out: list = [None] * len(tokens)
    buf = b""
    j = 0
    ok = True
    for i, t in enumerate(tokens):
        buf += tb(t)
        if utf8_cut(buf):
            continue
        if j < len(probs) and int(probs[j]["id"]) == t:
            out[i] = probs[j]
            j += 1
        else:
            ok = False
            break
    if ok and j == len(probs):
        return out, "utf8-replay"
    # fallback: in-order matching of ids (can misplace an entry when a dropped token repeats the next id)
    out = [None] * len(tokens)
    j = 0
    for i, t in enumerate(tokens):
        if j < len(probs) and int(probs[j]["id"]) == t:
            out[i] = probs[j]
            j += 1
    return out, "id-order-fallback"


# ----------------------------------------------------------------------------------------------- phase 1

def phase_server(args) -> dict:
    tok = load_tokenizer(args)
    base = args.server.rstrip("/")
    for attempt in range(60):  # wait for a server that is still loading (503) or not yet listening
        try:
            if http_json(base + "/health", timeout=10).get("status") == "ok":
                break
        except Exception as e:  # noqa: BLE001
            if attempt == 59:
                raise RuntimeError(f"llama-server at {base} is not healthy: {e}") from None
        time.sleep(2)
    props = {}
    try:
        props = http_json(base + "/props", timeout=30)
    except Exception as e:  # noqa: BLE001
        print(f"warning: GET /props failed: {e}", file=sys.stderr)
    model_path = props.get("model_path", "")
    print(f"server: {base}  model_path={model_path!r}  ftype={props.get('model_ftype')!r}  "
          f"build={props.get('build_info', '?')}")
    gen = props.get("default_generation_settings") or {}
    spec = (gen.get("params") or gen).get("speculative.types")
    if spec not in (None, "none", [], ["none"]):
        print(f"  note: the server runs speculative decoding ({spec}); greedy tokens are unaffected in principle, "
              "but for a clean measurement restart it without --spec-type")
    n_ctx = gen.get("n_ctx")
    if args.long and n_ctx and n_ctx < args.long + args.n_predict:
        raise RuntimeError(f"--long {args.long} needs a server context of at least {args.long + args.n_predict} "
                           f"tokens per slot, the server has {n_ctx} (restart it with a larger -c)")
    if props.get("total_slots", 1) and props.get("total_slots", 1) > 1:
        print(f"  note: {props['total_slots']} slots; requests are sent one at a time with cache_prompt=false")

    template_kwargs = json.loads(args.template_kwargs) if args.template_kwargs else {}
    tb = TokenBytes(tok)
    records = []
    for pr in load_prompts(args):
        text = render(tok, pr, template_kwargs)
        ids = hf_ids(tok, text)
        if pr.get("target_tokens"):
            ids = ids[: pr["target_tokens"]]
            text = tok.decode(ids)
        rec = {"name": pr["name"], "type": pr["type"], "in_verdict": pr["in_verdict"], "text": text, "hf_ids": ids}
        if pr["type"] == "chat":
            try:
                srv_t = http_json(base + "/apply-template", {"messages": pr["messages"],
                                                             "chat_template_kwargs": template_kwargs})
                rec["server_template"] = srv_t.get("prompt")
            except Exception as e:  # noqa: BLE001
                rec["server_template_error"] = str(e)
        if not pr.get("target_tokens"):
            rec["server_ids"] = http_json(base + "/tokenize", {"content": text, "add_special": False,
                                                                "parse_special": True})["tokens"]
        t0 = time.time()
        res = http_json(base + "/completion", {
            "prompt": ids, "n_predict": args.n_predict, "temperature": 0.0, "n_probs": args.top_k,
            "cache_prompt": False, "return_tokens": True, "seed": 0, "stream": False,
        })
        rec["seconds"] = round(time.time() - t0, 2)
        n_eval = res.get("tokens_evaluated")
        if n_eval is not None and n_eval != len(ids):
            print(f"  WARNING {pr['name']}: the server evaluated {n_eval} prompt tokens for {len(ids)} sent "
                  "(a BOS added, or a cached prefix?); the contexts may differ", file=sys.stderr)
            rec["tokens_evaluated_mismatch"] = [n_eval, len(ids)]
        probs = res.get("completion_probabilities") or []
        if not probs:
            raise RuntimeError(f"{pr['name']}: no completion_probabilities in the response; keys={list(res)}")
        if res.get("tokens"):
            tokens = [int(t) for t in res["tokens"]]
            aligned, how = align_probs(tokens, probs, tb)
        else:  # old server without return_tokens: only the tokens that carry probs are known
            tokens, aligned, how = [int(p["id"]) for p in probs], list(probs), "no-tokens-field"
        rec["gen_ids"] = tokens
        rec["gen_top"] = [None if p is None else [(int(t["id"]), float(t["logprob"])) for t in p.get("top_logprobs", [])]
                          for p in aligned]
        rec["align"] = how
        rec["gen_text"] = res.get("content", "")
        records.append(rec)
        n_missing = sum(p is None for p in aligned)
        print(f"  {pr['name']:24s} prompt {len(ids):5d} tok  -> {len(tokens)} tok ({n_missing} without logprobs, {how})"
              f"  {rec['seconds']}s  {rec['gen_text'][:50]!r}")
    return {"server": base, "props": {k: props.get(k) for k in ("model_path", "model_ftype", "build_info", "chat_template")},
            "model_path": model_path, "hf_model": args.hf_model, "template_kwargs": template_kwargs,
            "n_predict": args.n_predict, "top_k": args.top_k, "records": records}


# ----------------------------------------------------------------------------------------------- phase 2

def phase_hf(args, data: dict) -> dict:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM

    tok = load_tokenizer(args)
    dtype = {"bf16": torch.bfloat16, "f32": torch.float32, "f16": torch.float16}[args.dtype]
    kw = {"dtype": dtype, "trust_remote_code": args.trust_remote_code}
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device_map:
        kw["device_map"] = args.device_map
        if args.max_gpu_memory:
            kw["max_memory"] = {0: args.max_gpu_memory, "cpu": "512GiB"}
    if args.hf_config_override:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(args.hf_model, trust_remote_code=args.trust_remote_code)
        tgt = getattr(cfg, "text_config", None) or cfg
        for ov in args.hf_config_override:
            k, v = ov.split("=", 1)
            setattr(tgt, k, json.loads(v))
        kw["config"] = cfg
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.hf_model, **kw)
    if not args.device_map:
        model = model.to(device)
    model.eval()
    in_dev = next(model.parameters()).device
    print(f"HF: loaded {type(model).__name__} ({args.dtype}) on {in_dev} in {time.time() - t0:.0f}s")
    tcfg = getattr(model.config, "text_config", None) or model.config
    gate = getattr(tcfg, "output_gate_type", None)
    print(f"HF: output_gate_type={gate!r} hidden_act={getattr(tcfg, 'hidden_act', None)!r} "
          f"(llama.cpp qwen4exp always uses sigmoid)")
    if (gate or getattr(tcfg, "hidden_act", "silu")) != "sigmoid":
        print("HF: WARNING - this config resolves the Gated DeltaNet output gate to "
              f"{gate or getattr(tcfg, 'hidden_act', 'silu')!r}; llama.cpp computes sigmoid, expect a FAIL")

    out = []
    for rec in data["records"]:
        r = {"name": rec["name"], "in_verdict": rec["in_verdict"], "type": rec["type"]}
        # 1. template and tokenization
        text = rec["text"]
        if rec["type"] == "chat":
            r["template_match"] = rec.get("server_template") == text if "server_template" in rec else None
        ids = rec["hf_ids"]
        if "server_ids" in rec:
            ids_now = hf_ids(tok, text)
            r["tokenizer_match"] = rec["server_ids"] == ids_now
            if not r["tokenizer_match"]:
                n = next((i for i, (a, b) in enumerate(zip(rec["server_ids"], ids_now)) if a != b),
                         min(len(rec["server_ids"]), len(ids_now)))
                r["tokenizer_first_diff"] = {"index": n, "hf": ids_now[n:n + 5], "server": rec["server_ids"][n:n + 5],
                                             "hf_len": len(ids_now), "server_len": len(rec["server_ids"])}
        # 2. teacher-forced HF pass over prompt + server tokens
        gen = rec["gen_ids"]
        seq = torch.tensor([ids + gen], device=in_dev)
        with torch.no_grad():
            logits = model(input_ids=seq, use_cache=False, logits_to_keep=len(gen) + 1).logits[0]
        lp = torch.log_softmax(logits.float(), dim=-1)[: len(gen)].cpu().numpy()  # lp[i] predicts gen[i]
        steps = []
        for i, top in enumerate(rec["gen_top"]):
            h_order = np.argsort(-lp[i])[:2]
            h1 = int(h_order[0])
            hf_gap = float(lp[i][h_order[0]] - lp[i][h_order[1]])
            if top:
                srv_sorted = sorted(top, key=lambda t: -t[1])
                s1 = srv_sorted[0][0]
                srv_gap = float(srv_sorted[0][1] - srv_sorted[1][1]) if len(srv_sorted) > 1 else math.inf
                # tail tokens (p < 1 %) carry large relative errors under any quantization and do not
                # change what is generated, so the logprob metric looks at the top-1 and every top-K
                # token the server gives at least 1 %
                d_top = [abs(l_s - float(lp[i][t])) for k, (t, l_s) in enumerate(srv_sorted)
                         if k == 0 or l_s >= args.min_logprob]
                d_top1 = abs(srv_sorted[0][1] - float(lp[i][s1]))
            else:
                # no logprobs for this step (see align_probs): at temperature 0 the token the server
                # appended is its argmax, so top-1 agreement can still be checked
                s1, srv_gap, d_top, d_top1 = gen[i], math.inf, None, None
            steps.append({"agree": h1 == s1, "near_tie": min(hf_gap, srv_gap) < args.tie_eps,
                          "d_top1": d_top1, "d_topk": d_top,
                          "hf_top1": h1, "srv_top1": s1, "hf_gap": hf_gap, "srv_gap": srv_gap})
        prefix = 0
        for s in steps:
            if not s["agree"]:
                break
            prefix += 1
        r["n_steps"] = len(steps)
        r["greedy_prefix"] = prefix
        r["first_token_agree"] = bool(steps and steps[0]["agree"])
        r["top1_agree"] = sum(s["agree"] for s in steps)
        r["top1_flips_non_tie"] = sum((not s["agree"]) and (not s["near_tie"]) for s in steps)
        with_lp = [s for s in steps if s["d_topk"]]
        r["steps_without_logprobs"] = len(steps) - len(with_lp)
        r["median_d_top1"] = float(np.median([s["d_top1"] for s in with_lp])) if with_lp else float("nan")
        r["max_d_topk"] = float(max(max(s["d_topk"]) for s in with_lp)) if with_lp else float("nan")
        if prefix < len(steps):
            s = steps[prefix]
            r["first_divergence"] = {"step": prefix, "hf_token": tok.decode([s["hf_top1"]]),
                                     "server_token": tok.decode([s["srv_top1"]]),
                                     "hf_gap": round(s["hf_gap"], 4), "server_gap": round(s["srv_gap"], 4),
                                     "near_tie": s["near_tie"]}
        r["_steps"] = steps
        out.append(r)
        print(f"  {r['name']:24s} steps {r['n_steps']:3d}  top1 {r['top1_agree']:3d}/{r['n_steps']:<3d} "
              f"non-tie flips {r['top1_flips_non_tie']:2d}  greedy prefix {prefix:3d}  "
              f"median|dlp1| {r['median_d_top1']:.4f}  max|dlp| {r['max_d_topk']:.3f}"
              + ("" if r.get("tokenizer_match", True) else "  TOKENIZER MISMATCH"))
    return {"records": out}


# ----------------------------------------------------------------------------------------------- verdict

def verdict(args, data: dict, hf: dict) -> tuple[str, dict]:
    import numpy as np

    quant = args.quant or detect_quant(data.get("model_path", ""), (data.get("props") or {}).get("model_ftype") or "")
    t_top1, t_med, t_p95, t_first = THRESHOLDS[quant]
    if args.min_top1 is not None:
        t_top1 = args.min_top1
    if args.max_median_dlp is not None:
        t_med = args.max_median_dlp
    if args.max_p95_dlp is not None:
        t_p95 = args.max_p95_dlp
    if args.min_first_token is not None:
        t_first = args.min_first_token

    recs = [r for r in hf["records"] if r["in_verdict"]]
    steps = [s for r in recs for s in r["_steps"]]
    if len(steps) < 50:
        return "INCONCLUSIVE", {"reason": f"only {len(steps)} compared steps"}
    non_tie = [s for s in steps if not s["near_tie"]]
    top1 = sum(s["agree"] for s in non_tie) / max(len(non_tie), 1)
    top1_all = sum(s["agree"] for s in steps) / len(steps)
    with_lp = [s for s in steps if s["d_topk"]]
    if len(with_lp) < 50:
        return "INCONCLUSIVE", {"reason": f"only {len(with_lp)} steps with server logprobs"}
    med = float(np.median([s["d_top1"] for s in with_lp]))
    p95 = float(np.percentile([d for s in with_lp for d in s["d_topk"]], 95))
    first = sum(r["first_token_agree"] for r in recs) / len(recs)
    tok_checked = [r for r in recs if "tokenizer_match" in r]
    tok_ok = all(r["tokenizer_match"] for r in tok_checked)
    tmpl = [r["template_match"] for r in recs if r.get("template_match") is not None]

    checks = {
        "top1_agree_excl_near_ties": (top1, ">=", t_top1, top1 >= t_top1),
        "median_abs_dlogprob_top1": (med, "<=", t_med, med <= t_med),
        "p95_abs_dlogprob_topk_p>1%": (p95, "<=", t_p95, p95 <= t_p95),
        "first_token_agree_frac": (first, ">=", t_first, first >= t_first),
    }
    model_ok = all(c[3] for c in checks.values())
    status = "PASS" if model_ok and tok_ok else "FAIL"
    summary = {
        "quant_profile": quant, "n_prompts": len(recs), "n_steps": len(steps), "n_near_tie_steps": len(steps) - len(non_tie),
        "top1_agree_all_steps": top1_all,
        "full_greedy_match_prompts": sum(r["greedy_prefix"] == r["n_steps"] for r in recs),
        "checks": {k: {"value": v[0], "op": v[1], "threshold": v[2], "ok": v[3]} for k, v in checks.items()},
        "tokenizer_match": f"{sum(r['tokenizer_match'] for r in tok_checked)}/{len(tok_checked)}",
        "template_match": f"{sum(tmpl)}/{len(tmpl)}" if tmpl else "n/a",
        "model_verdict": "PASS" if model_ok else "FAIL",
        "tokenizer_verdict": "PASS" if tok_ok else "FAIL",
    }
    extra = [r for r in hf["records"] if not r["in_verdict"]]
    if extra:
        summary["informational"] = {r["name"]: {k: r.get(k) for k in ("n_steps", "top1_agree", "top1_flips_non_tie",
                                                                       "greedy_prefix", "median_d_top1", "max_d_topk")}
                                    for r in extra}
    return status, summary


def print_summary(status: str, summary: dict, hf: dict) -> None:
    print("\n" + "=" * 78)
    if "checks" not in summary:
        print(f"RESULT: {status}  ({summary})")
        return
    print(f"profile: {summary['quant_profile']}   prompts: {summary['n_prompts']}   steps: {summary['n_steps']} "
          f"(near-ties: {summary['n_near_tie_steps']})   prompts with identical greedy output: "
          f"{summary['full_greedy_match_prompts']}/{summary['n_prompts']}")
    for k, c in summary["checks"].items():
        print(f"  [{'ok' if c['ok'] else 'XX'}] {k:28s} {c['value']:.4f} {c['op']} {c['threshold']}")
    print(f"  [{'ok' if summary['tokenizer_verdict'] == 'PASS' else 'XX'}] tokenizer ids identical       "
          f"{summary['tokenizer_match']}")
    print(f"  [--] chat template string identical {summary['template_match']} (informational)")
    for r in hf["records"]:
        if r.get("first_divergence") and r["in_verdict"]:
            fd = r["first_divergence"]
            print(f"     {r['name']}: first greedy divergence at step {fd['step']}: HF {fd['hf_token']!r} vs server "
                  f"{fd['server_token']!r} (gaps hf {fd['hf_gap']}, server {fd['server_gap']}"
                  f"{', near-tie' if fd['near_tie'] else ''})")
        if r.get("tokenizer_match") is False:
            print(f"     {r['name']}: tokenizer differs: {r['tokenizer_first_diff']}")
    if summary.get("informational"):
        print(f"  informational (not in verdict): {json.dumps(summary['informational'])}")
    print(f"RESULT: {status}   (model: {summary['model_verdict']}, tokenizer: {summary['tokenizer_verdict']})")
    print("=" * 78)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--phase", choices=["all", "server", "hf"], default="all")
    ap.add_argument("--server", default="http://127.0.0.1:8080", help="llama-server base URL")
    ap.add_argument("--api-key-env", metavar="VAR",
                    help="environment variable holding llama-server's --api-key (sent as a bearer header)")
    ap.add_argument("--hf-model", default="Qwen/Qwen4-35B-A3B", help="HF repo id or local directory")
    ap.add_argument("--tokenizer", default=None, help="tokenizer repo/dir if not the --hf-model one")
    ap.add_argument("--out", default="parity_server.json", help="phase server: where to write the server results")
    ap.add_argument("--in", dest="inp", default="parity_server.json", help="phase hf: server results to read")
    ap.add_argument("--report", default="parity_report.json")
    ap.add_argument("--prompts", help=".json list of {type: chat|raw, messages|text} or a text file (one raw prompt per line)")
    ap.add_argument("--template-kwargs", default="", help='JSON passed to apply_chat_template, e.g. \'{"reasoning_effort": "off"}\'')
    ap.add_argument("--n-predict", type=int, default=24)
    ap.add_argument("--top-k", type=int, default=10, help="logprobs per step requested from the server")
    ap.add_argument("--long", type=int, default=0, metavar="N",
                    help="add one N-token raw prompt (e.g. 3000) to exercise QSA block selection (informational)")
    ap.add_argument("--dtype", choices=["bf16", "f16", "f32"], default="bf16")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu (ignored with --device-map)")
    ap.add_argument("--device-map", default=None, help='passed to from_pretrained, e.g. "auto"')
    ap.add_argument("--max-gpu-memory", default=None, help='with --device-map auto, e.g. "100GiB"')
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--hf-config-override", action="append", default=[],
                    help="key=json set on the HF text config before loading (testing only)")
    ap.add_argument("--quant", choices=sorted(THRESHOLDS), help="tolerance profile; default: from the server's model path")
    ap.add_argument("--min-logprob", type=float, default=math.log(0.01),
                    help="top-K tokens below this server logprob are left out of the logprob-error metric (default log 0.01)")
    ap.add_argument("--tie-eps", type=float, default=0.15, help="top-2 logprob gap (nats) under which a top-1 flip is a near-tie")
    ap.add_argument("--min-top1", type=float)
    ap.add_argument("--max-median-dlp", type=float)
    ap.add_argument("--max-p95-dlp", type=float)
    ap.add_argument("--min-first-token", type=float)
    args = ap.parse_args()
    global API_KEY
    if args.api_key_env:
        API_KEY = os.environ.get(args.api_key_env) or None
        if API_KEY is None:
            print(f"--api-key-env {args.api_key_env}: that environment variable is empty or not set", file=sys.stderr)
            return 2

    try:
        if args.phase in ("all", "server"):
            data = phase_server(args)
            if args.phase == "server":
                Path(args.out).write_text(json.dumps(data, ensure_ascii=False, indent=1))
                print(f"wrote {args.out}; now stop llama-server and run --phase hf --in {args.out}")
                return 0
        else:
            data = json.loads(Path(args.inp).read_text())
            if data.get("hf_model") and data["hf_model"] != args.hf_model:
                print(f"note: server phase used --hf-model {data['hf_model']!r}, this run uses {args.hf_model!r}")
        hf = phase_hf(args, data)
        status, summary = verdict(args, data, hf)
        print_summary(status, summary, hf)
        report = {"status": status, "summary": summary, "server": data.get("server"), "props": data.get("props"),
                  "hf_model": args.hf_model, "records": [{k: v for k, v in r.items() if k != "_steps"} for r in hf["records"]]}
        Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str))
        print(f"report: {args.report}")
        return {"PASS": 0, "FAIL": 1}.get(status, 2)
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
