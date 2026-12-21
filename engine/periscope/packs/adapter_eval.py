"""Is an adapter you trained somewhere else worth keeping? Base model against model+adapter, on the packs' held-out
tests and on Godot tasks, with a plain-English verdict.

    from periscope.packs import adapter_eval as ae

    # Two endpoints: the base model, and the same model with the adapter (merged, or a second server)
    res = ae.evaluate_adapter(["godot-4-8-official-docs"],
                              base=ae.TargetSpec("http://spark.local:8080/v1", "qwen4-35b-a3b"),
                              adapter=ae.TargetSpec("http://spark.local:8081/v1", "qwen4-godot"))

    # One llama-server started with --lora ADAPTER.gguf: the adapter is switched off for the base side and on for
    # the adapter side (POST /lora-adapters), then put back the way it was
    res = ae.evaluate_adapter(["godot-4-8-official-docs"],
                              base=ae.TargetSpec("http://spark.local:8080/v1", "qwen4-35b-a3b", kind="llama-server"),
                              toggle_lora=True)
    print(ae.summary_text(res))
    res["verdict"]      # {"keep": False, "reasons": ["closed-book accuracy on the packs' tests rose 40% → 43% ..."]}

    # One endpoint that serves one checkpoint at a time (GLM on one Spark): the stock model now, saved ...
    ref = ae.evaluate_adapter(["godot-4-8-official-docs"], base=ae.TargetSpec(URL, "GLM-5.3-Flash", kind="tensorfold"),
                              save_base_report=True, recipe_dir="~/KnowledgePacks/_lora/glm-godot")
    # ... and your model later, against it (the same command line: --save-base-report, then --against-report latest)
    res = ae.evaluate_adapter(["godot-4-8-official-docs"], adapter=ae.TargetSpec(URL, "GLM-5.3-Flash-mine",
                              kind="tensorfold"), against_report=ref["id"], recipe_dir="~/KnowledgePacks/_lora/glm-godot")

What is measured, on each side (base, then adapter):

- Every pack's tests/probes.jsonl through evaluate.score (closed-book and with retrieval, by default), and the two
  scorecards paired probe by probe. `closed` and `retrieval` are the probes about what the adapter was trained on
  (the pack's facts that are not held out). `controls` are the answers the adapter must not break, closed-book, in
  parts: `held_out` (control facts, never trained on: tests_build), `locality` (answers about nearby things that must
  not change; with no expect phrase, the base model's own answer is the reference) and `abstain` (made-up things it
  must still say it doesn't know).
- `regression`: general questions no pack should change (arithmetic, general knowledge, a little code): the packs'
  tests/regression.jsonl, or tests_build.default_regression() when none has one; asked once, closed-book.
- `godot`: godot_bench.run on both sides (default conditions closed and rules, godot_n tries per task), Godot as the
  judge. If godot_bench or a Godot 4 program can't be found, it is recorded as skipped with the reason. The two
  reports are paired try by try (same task, condition and try number, so the same seed) and only tries answered on
  both sides are compared: godot_bench leaves a try that errored (a failed request, a Godot that couldn't judge) out
  of its own rate, so a side that lost most of its tries to errors could otherwise show a higher rate while passing
  fewer scripts. Reports that keep no tries are compared on their totals only when both sides answered the same
  number of tries; otherwise that condition is marked unmeasured, with the reason.

Deltas are adapter - base, on the items both sides got a verdict for. An item with no verdict on one side (a failed
request, an answer nothing could settle) is left out of that comparison and counted under `left_out`; nothing is
dropped without a count. In every mode the two sides' answers are also compared word for word
(settings.answer_check): when every answer came out the same, a warning asks whether the adapter took effect (a
server that never applied it, the same endpoint given twice, a swap that didn't happen). In toggle mode an
adapter_scale of 0 is refused, since the adapter side would be the base model again.

Which probes count as held out, with `recipe_dir`: the recipe's data/heldout.json (written by train_export when the
training set was made) says which control facts were kept out of training and which probe questions the training
data was checked against. Its control facts are the held-out set, whatever the pack's tests say now. A probe whose
status or question changed since that export goes to a separate `drift` group of the pack's section, is left out of
both `closed` and `controls`, and is named in the notes: one now marked as a control whose fact wasn't held out (the
adapter may have trained on it), one added since, one reworded since. An export made with holdout=False (examples
that overlap the tests were kept) is said so in the notes and the verdict, and then closed-book accuracy on the packs
can't carry the verdict. Without recipe_dir, or with no data/heldout.json, the pack's current tests are used as they
are (and a note says the held-out set couldn't be checked against the export). `heldout` in the report says which.

The verdict (`verdict`) reuses compile_lora's thresholds. Keep the adapter only if all of these hold:

1. It helps: closed-book accuracy on the packs' tests rises by at least compile_lora.PROMOTE_MARGIN (5 points), OR
   the Godot closed-book pass rate rises by at least GODOT_MARGIN (10 points). A rise counts only on at least
   MIN_CARRY_N paired items with at least MIN_CARRY_GAIN more right answers (or passing scripts) on the adapter
   side, and with no more than MAX_LEFT_OUT of its items left out, so one changed answer can't carry the decision.
   Neither number may fall by more than its tolerance either, whichever one rose: the packs' closed-book by
   compile_lora.LOCALITY_TOLERANCE, Godot closed-book by GODOT_RULES_TOLERANCE (5 points each).
2. It breaks nothing it wasn't trained on: each part of the controls (held-out facts, locality, abstain) drops by no
   more than LOCALITY_TOLERANCE (5 points), the way compile_lora checks each family on its own; so do all the
   controls together, counting every part's loss (in every pack) without letting a gain elsewhere make up for it;
   and so does the regression set. At least one of the two (controls or regression) must have been measured, on
   at least one item the base model got right: with no check for collateral damage at all, or only items the base
   got wrong (none of which could fall, whatever the adapter did), the adapter isn't kept. A controls part or a
   regression set the base got none of right is reported as unable to show damage (checks[...]["blind"]), not as
   "held".
3. With the pack's facts in front of it (retrieval) it gets no worse than compile_lora.RETRIEVAL_TOLERANCE (2
   points).
4. The Godot pass rate with the rules (GODOT_RULES as a system message) doesn't drop by more than
   GODOT_RULES_TOLERANCE (5 points, the same as the controls; Godot tries are sampled, so one try is noise).

Every check compares exact counts ((adapter right - base right) / n); the rounded rates in the report and the
reasons (points to one decimal, rounded toward the side the check came down on) are for reading. A check that
couldn't be measured (no closed condition, Godot skipped) is said so in the reasons and doesn't count for or
against, except as above. If nothing at all could be measured, evaluate_adapter raises instead of writing a "don't
keep" verdict that measured nothing.

One endpoint, two checkpoints (`between_sides`): when only one copy of the model fits in memory, both sides use the
same URL and `between_sides` swaps what it serves after the base side. For GLM-5.3-Flash on one Spark the adapter
side is then the merged bf16 weights requantized to EXL3 (lora merge, then the exllamav3 convert command from lora
exl3-command). If the base side is the stock checkpoint (the GLM repo's default QUANT=2.5bpw, Mia-AiLab's EXL3),
the delta measures the adapter AND the difference between two quantizations made by different people with possibly
different settings. For a fair comparison serve, as the base side, the unmerged bf16 weights requantized with the
same exllamav3 settings you used for the merged ones (bits, head bits, codebook); otherwise read the delta as
"adapter + requantization". The report records that between_sides ran (settings.between_sides) but can't verify
that the swap happened; when every answer came out the same on both sides it says so. (Reasoned from how the two
checkpoints are made; to check on the Spark.)

One endpoint, one checkpoint at a time, with a saved base report (`save_base_report`, `against_report`): when
the two sides can't be up together and no Python function can swap them (GLM-5.3-Flash on one Spark, from the
command line), score the stock model alone while it is served and save that as a base report
(save_base_report=True, `--save-base-report`; format "adapter-eval-base/1", saved beside recipe.json as
base-<UTC time>.json, else in <periscope data>/lora-evals/ as <model>-base-<UTC time>.json; its id is the file name
without .json). Later, while your model is served, score it alone against that report (against_report=<path, id or
"latest">, `--against-report`). The report keeps the base side's scorecards, its regression scorecard and its Godot
report, so the saved side stands in for a live base side everywhere: the same pairing, the same thresholds, the
same damage checks, the same locality references (the base's closed-book answers), and Godot is compared when both
the report and this run have Godot results (judged by the same Godot version). It also keeps hashes of what was
asked (`hashes`, from evaluate.prompt_plan and godot_bench.plan, worked out before any request): per pack the exact
prompts (questions, retrieval blocks, token cap) and the held-out set (each probe's group, its expect/reject
phrases and aliases, the export's holdout flag), the regression set's, and the Godot suite's (prompts, seeds, n,
temperature). A run against the report is refused before any request when its conditions, thinking or limit
differ, when a pack it scores isn't in the report, or when a pack's prompts or held-out set, the regression set or
the Godot tasks would be asked differently: a base report is only good for the pack versions it was made from.
from_request takes the settings the request leaves out (packs, conditions, limit, Godot, regression, recipe_dir)
from the report. Mind the same fairness caveat as between_sides: against the stock checkpoint the delta is the
adapter plus the difference between two quantizations. The report says which mode ran (`mode`: "two_targets",
"toggle_lora" or "against_report", with `base_report` naming the report used).

The prompt cache: every request to a "llama-server" side carries "cache_prompt": false (evaluate.Target), so its
answers can't depend on what the server cached from earlier requests. On Qwen4's hybrid layers (Gated DeltaNet +
attention) llama-server's default, cache on, was seen to change greedy output: prompt A, then B, then A again
restored a cache checkpoint and gave different tokens from the first A (a tiny Qwen4-Exp on llama.cpp d0a75b3; to
check on the Spark with b12973). Other kinds get the field only when asked (cache_prompt=..., `--cache-prompt
on|off`): some OpenAI-compatible servers refuse fields they don't know. settings.prompt_cache records, per side,
whether it was sent and with what value, the notes say the cache was off, and a warning says when the two sides
differed (a saved base report made with the cache on, say).

toggle_lora=True (one llama-server serves both sides). Read in llama.cpp's server source (ggml-org/llama.cpp
tools/server at master d0a75b3, 2026-12-20: server.cpp registers the routes, server-context.cpp and server-common.cpp
implement them, README.md documents them), and verified here against a llama-server built from that commit, on a
tiny random Llama with two tiny LoRA adapters (tests/adapter_eval_test.py ▸ LlamaServerIntegrationTest):

- `GET <root>/lora-adapters` returns a JSON list of {"id", "path", "scale", "task_name", "prompt_prefix"}, ids
  being positions in the --lora list. `POST <root>/lora-adapters` takes a JSON list of {"id", "scale"} and answers
  {"success": true}; every adapter NOT in the list is set to scale 0 (construct_lora_list), so this module always
  posts the whole list: the adapter under test at 0.0 or `adapter_scale`, every other adapter at the scale it had.
- A slot's prompt cache is cleared when the adapter scales differ from the ones it was computed with
  (launch_slot_with_task / lora_should_clear_cache), so the base side doesn't reuse cache from the adapter side: on
  the tiny model, the same question at temperature 0 gives one answer at scale 0, another at 1, and the first again
  back at 0.
- The root is the OpenAI base URL without its trailing /v1 (`server_root`); `lora_url` overrides it. With
  --api-key, /lora-adapters needs the same key (only /health is public; without it the server answers 401), so
  the target's key or basic-auth credentials are sent with every request.
- In router mode (one llama-server serving several models) GET /lora-adapters needs ?model= and the router reads
  POST's model from the body, which must be a list: it can't name one, so toggle mode needs a single-model server
  (read in the source, not run).
- The scale is global: other clients of that server see the adapter off (or on) while the eval runs. The original
  scales are put back afterwards, also when the eval fails (`lora.restored` says whether it worked; a warning is
  logged and a note written if it didn't). llama.cpp's per-request "lora" field (README: POST /completion
  options) would avoid the global switch, but evaluate.Target sends no such field.

To check on the Spark: that the llama.cpp build you serve with (Spark Swapper pins b12973) has these endpoints in
this shape, that whatever sits in front of llama-server passes /lora-adapters through, and that the adapter loads at
all (Qwen4: `lora fuse` first; see the recipe's README). Nothing here was run against Qwen4, GLM or a Spark: the
tests drive a stand-in server.

Where the result goes: with `recipe_dir` (a recipe folder made by `lora recipe`, holding recipe.json), the report is
saved beside recipe.json as eval-<UTC time>.json (Godot reports as eval-<time>.godot-base.json and
.godot-adapter.json) and a short entry is appended to recipe.json's "history" list, naming the packs evaluated (slug
and version) and whether the report is private; a note says when those packs differ from the ones recipe.json was
made from. Otherwise it goes to <periscope data>/lora-evals/ ($PERISCOPE_DATA or ~/.periscope). Reports hold model
answers about the packs, and the Godot reports hold pack text when a retrieval condition ran: when a pack, in `packs`
or in `godot_packs`, holds personal copies of books, the report, its Godot reports and the history entry are marked
"private" and are for you alone. Nothing is uploaded.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import logging
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from . import evaluate as ev
from .compile_lora import LOCALITY_TOLERANCE, PROMOTE_MARGIN, RETRIEVAL_TOLERANCE
from .extract import _error, _note, _report
from .pack import Pack, PackStore, _atomic_write, holds_personal_copies, now_iso, slugify

logger = logging.getLogger(__name__)

FORMAT = "adapter-eval/1"
BASE_FORMAT = "adapter-eval-base/1"   # a saved base report (save_base_report=True), compared against later
GODOT_MARGIN = 0.10             # the Godot closed-book pass rate must rise by at least this much (if the packs don't)
GODOT_RULES_TOLERANCE = LOCALITY_TOLERANCE   # ... and the pass rate with the rules may drop by no more than this
CONTROL_FAMILIES = ("locality", "abstain", "regression")
CONTROL_PARTS = ("held_out", "locality", "abstain", "regression")   # each checked on its own (see the verdict)
MIN_CARRY_N = 4                 # a rise carries the verdict only on at least this many paired items,
MIN_CARRY_GAIN = 2              # ... with at least this many more right answers / passing scripts on the adapter side,
MAX_LEFT_OUT = 0.5              # ... and no more than this share of its items left out (no verdict on one side)
LORA_TIMEOUT = 60.0            # seconds for one /lora-adapters request
SCALE_EPS = 1e-4                # a confirmed scale may differ from the one asked for by this much (float32 on the server)
_EPS = 1e-9
PRIVATE_NOTE = ("holds model answers about, and text from, packs built from personal copies of books: for your private "
                "use only; nothing was uploaded")


class AdapterEvalError(RuntimeError):
    """The evaluation couldn't run: bad arguments, a llama-server that won't switch its adapter, or nothing that
    could be measured. `status` is the HTTP status when a server answered with one."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


# ---------------------------------------------------------------------------------------------------- the two sides


@dataclass
class TargetSpec:
    """One side of the comparison: an OpenAI-compatible endpoint (`url`, ending in /v1) and the model name to ask.

    `kind` ("openai", "llama-server", "tensorfold") is recorded; `api_key_env` names the environment variable that
    holds the key (better than `api_key`, which is never written down or shown either). `thinking_param`,
    `timeout`, `cache_prompt` and `extra_body` are passed to evaluate.Target: a "llama-server" side is asked with
    "cache_prompt": false unless `cache_prompt` says otherwise (so its answers don't depend on what the server
    cached from earlier requests), any other kind only when `cache_prompt` is set."""
    url: str
    model: str = ""
    kind: str = "openai"
    api_key_env: str = ""
    api_key: str = field(default="", repr=False)
    thinking_param: str | None = "chat_template_kwargs"
    timeout: float = 300
    cache_prompt: bool | None = None
    extra_body: dict = field(default_factory=dict)

    @classmethod
    def of(cls, x) -> "TargetSpec":
        """A TargetSpec from a TargetSpec, an evaluate.Target, a dict ({"url" or "base_url", "model", ...}), a
        (url, model) pair or a bare URL."""
        if isinstance(x, TargetSpec):
            return x
        if isinstance(x, ev.Target):
            return cls(url=x.base_url if not x._basic else _with_basic(x.base_url, x._basic), model=x.model,
                       kind=x.kind, api_key_env=x.api_key_env, api_key=x.api_key, thinking_param=x.thinking_param,
                       timeout=x.timeout, cache_prompt=x.cache_prompt, extra_body=dict(x.extra_body))
        if isinstance(x, dict):
            d = dict(x)
            url = d.pop("url", None) or d.pop("base_url", None)
            if not url:
                raise ValueError(f"a target needs a url: {sorted(d)}")
            keys = {f.name for f in dataclasses.fields(cls)} - {"url"}
            return cls(url=str(url), **{k: v for k, v in d.items() if k in keys
                                        and not (k == "extra_body" and v is None)})
        if isinstance(x, (tuple, list)) and 1 <= len(x) <= 2:
            return cls(url=str(x[0]), model=str(x[1]) if len(x) > 1 else "")
        if isinstance(x, str) and x.strip():
            return cls(url=x.strip())
        raise ValueError(f"not a target: {x!r}")

    def target(self) -> ev.Target:
        """The evaluate.Target for this side."""
        return ev.Target(base_url=self.url, model=self.model, api_key=self.api_key, api_key_env=self.api_key_env,
                         kind=self.kind, thinking_param=self.thinking_param, timeout=self.timeout,
                         cache_prompt=self.cache_prompt, extra_body=dict(self.extra_body or {}))

    def public(self) -> dict:
        """What a report records: no key, no credentials or query in the URL."""
        return self.target().public()


def _with_basic(url: str, basic: tuple) -> str:
    parts = urllib.parse.urlsplit(url)
    user = urllib.parse.quote(basic[0], safe="")
    pw = urllib.parse.quote(basic[1], safe="")
    return urllib.parse.urlunsplit((parts.scheme, f"{user}:{pw}@{parts.netloc}", parts.path, parts.query,
                                    parts.fragment))


def server_root(url: str) -> str:
    """The llama-server root for an OpenAI base URL: its path without a trailing "/v1" (and trailing slashes), the
    query dropped. "http://spark:8080/v1" → "http://spark:8080"; "http://host/qwen/v1/" → "http://host/qwen"; a URL
    with no /v1 is kept as it is. Credentials in the URL are kept (evaluate.Target takes them out again)."""
    parts = urllib.parse.urlsplit(str(url or "").strip())
    if not parts.scheme or not parts.netloc:
        raise ValueError(f"not an http(s) URL: {public_url_safe(url)!r}")
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3].rstrip("/")
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def public_url_safe(url) -> str:
    try:
        return ev.public_url(str(url or ""))
    except Exception:  # noqa: BLE001 - only used in messages
        return "?"


# ---------------------------------------------------------------------------------------------------- llama-server LoRA switch


class LoraSwitch:
    """Switch one LoRA adapter of a running llama-server on and off through its /lora-adapters endpoint.

    `target` is the evaluate.Target the requests authenticate as (its key, or the basic-auth credentials from its
    URL); `root` the server root (default: server_root of the target's URL); `lora_id` the adapter's id (its place
    in the --lora list, 0 for the first). Every change posts the whole list (llama-server sets any adapter left out
    to 0) and is confirmed with a GET."""

    def __init__(self, target: ev.Target, root: str | None = None, lora_id: int = 0, timeout: float = LORA_TIMEOUT):
        self.target = target
        self.root = (root or server_root(target.base_url)).rstrip("/")
        self.lora_id = int(lora_id)
        self.timeout = float(timeout)
        self.original: list[dict] | None = None
        self.steps: list[dict] = []

    @property
    def url(self) -> str:
        return self.root + "/lora-adapters"

    def public_url(self) -> str:
        return ev.public_url(self.url)

    def _request(self, method: str, body=None):
        data = None if body is None else json.dumps(body).encode()
        headers = self.target._headers()
        if body is None:
            headers.pop("Content-Type", None)
        req = urllib.request.Request(_strip_userinfo(self.url), data=data, method=method, headers=headers)
        shown = self.public_url()
        last = None
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    raw = r.read()
                break
            except urllib.error.HTTPError as e:
                detail = _error_text(e.read())
                if e.code == 404:
                    raise AdapterEvalError(f"{method} {shown} → 404: this server has no /lora-adapters endpoint "
                                           f"(is it llama-server? set lora_url if its root isn't the base URL "
                                           f"without /v1)", status=404) from None
                raise AdapterEvalError(f"{method} {shown} → HTTP {e.code}: {detail}", status=e.code) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                last = e
                if attempt == 0:
                    time.sleep(0.5)
                    continue
                raise AdapterEvalError(f"{method} {shown} failed: {getattr(e, 'reason', e)}") from None
        else:  # pragma: no cover - the loop always breaks or raises
            raise AdapterEvalError(f"{method} {shown} failed: {last}")
        try:
            return json.loads(raw.decode("utf-8") or "null")
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise AdapterEvalError(f"{method} {shown} answered with something that isn't JSON: "
                                   f"{raw[:200]!r}") from None

    def adapters(self) -> list[dict]:
        """GET /lora-adapters: [{"id", "path", "scale", ...}]."""
        out = self._request("GET")
        if not isinstance(out, list) or not all(isinstance(a, dict) and isinstance(a.get("id"), int) for a in out):
            raise AdapterEvalError(f"GET {self.public_url()} didn't return a list of adapters with ids: "
                                   f"{json.dumps(out)[:200]} (is this llama-server?)")
        return out

    def _scales(self, adapters: list[dict]) -> dict[int, float]:
        return {int(a["id"]): float(a.get("scale") or 0.0) for a in adapters}

    def start(self) -> dict:
        """Read and remember the adapters' scales; the adapter under test must be there. Returns its entry."""
        adapters = self.adapters()
        if not adapters:
            raise AdapterEvalError(f"the llama-server at {self.public_url()} has no LoRA adapter loaded (GET "
                                   f"/lora-adapters returned []): start it with --lora ADAPTER.gguf (add "
                                   f"--lora-init-without-apply to start with the adapter off)")
        mine = [a for a in adapters if a["id"] == self.lora_id]
        if not mine:
            raise AdapterEvalError(f"the llama-server at {self.public_url()} has no adapter with id {self.lora_id} "
                                   f"(it has {', '.join(str(a['id']) for a in adapters)}): pass lora_id")
        self.original = [{"id": int(a["id"]), "scale": float(a.get("scale") or 0.0), "path": a.get("path")}
                         for a in adapters]
        self.steps.append({"at": now_iso(), "what": "read", "scales": self._scales(adapters)})
        return mine[0]

    def set_scale(self, scale: float) -> None:
        """Set the adapter under test to `scale` (every other adapter at its original scale) and confirm it."""
        if self.original is None:
            self.start()
        wanted = {a["id"]: a["scale"] for a in self.original}
        wanted[self.lora_id] = float(scale)
        self._post_and_confirm(wanted, f"set adapter {self.lora_id} to scale {scale:g}")

    def restore(self) -> None:
        """Put every adapter back at the scale it had when start() read it, and confirm it."""
        if self.original is None:
            return
        self._post_and_confirm({a["id"]: a["scale"] for a in self.original}, "restore the original scales")

    def _post_and_confirm(self, wanted: dict[int, float], what: str) -> None:
        body = [{"id": i, "scale": s} for i, s in sorted(wanted.items())]
        self._request("POST", body)
        got = self._scales(self.adapters())
        wrong = {i: got.get(i) for i, s in wanted.items() if got.get(i) is None or abs(got[i] - s) > SCALE_EPS}
        self.steps.append({"at": now_iso(), "what": what, "asked": {str(i): s for i, s in wanted.items()},
                           "confirmed": not wrong})
        if wrong:
            raise AdapterEvalError(f"asked the llama-server at {self.public_url()} to {what}, but GET /lora-adapters "
                                   f"reports " + ", ".join(f"adapter {i} at {v}" for i, v in wrong.items()) +
                                   " (another client changing it? a server that ignores POST /lora-adapters?)")


def _strip_userinfo(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, parts.query,
                                    parts.fragment))


def _error_text(raw: bytes) -> str:
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return raw[:200].decode("utf-8", "replace")
    if isinstance(obj, dict):
        err = obj.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])[:300]
        if isinstance(err, str):
            return err[:300]
    return json.dumps(obj)[:300]


# ---------------------------------------------------------------------------------------------------- pairing two scorecards


PART_NAMES = {"held_out": "held-out facts", "locality": "locality", "abstain": "abstain", "regression": "regression",
              "controls": "controls"}


def default_part(it: dict) -> str:
    """Which group a probe (or a scorecard item) belongs to when nothing says otherwise: "held_out" (a control fact),
    "locality", "abstain", "regression" (a pack probe of that family), or "taught" (about a fact the adapter was
    trained on)."""
    if it.get("control"):
        return "held_out"
    if it.get("family") in CONTROL_FAMILIES:
        return str(it["family"])
    return "taught"


def _items(card: dict, condition: str, thinking: bool, keep) -> dict:
    out = {}
    for it in card.get("items") or []:
        if not isinstance(it, dict) or it.get("condition") != condition or bool(it.get("thinking")) != thinking:
            continue
        if it.get("probe") and keep(it):
            out[it["probe"]] = it
    return out


def _rate(k: int, n: int):
    return round(k / n, 4) if n else None


def paired(base_card: dict, adapter_card: dict, condition: str, keep=lambda it: True, thinking: bool = False) -> dict:
    """Accuracy of both sides on the items (of `condition`, chosen by `keep`) that both got a verdict for:
    {"base", "adapter", "delta" (adapter - base), "n", "base_correct", "adapter_correct", "gained" (probe ids wrong
    → right), "lost" (right → wrong), "left_out" (items with no verdict on one side or both)}. base/adapter/delta
    are None when n is 0. The rates are rounded to 4 places for reading; delta is worked out from the counts, so it
    is exact up to that rounding (the verdict uses the counts themselves)."""
    b = _items(base_card, condition, thinking, keep)
    a = _items(adapter_card, condition, thinking, keep)
    keys = [k for k in b if k in a and b[k].get("correct") is not None and a[k].get("correct") is not None]
    nb = sum(1 for k in keys if b[k]["correct"])
    na = sum(1 for k in keys if a[k]["correct"])
    n = len(keys)
    return {"base": _rate(nb, n), "adapter": _rate(na, n), "delta": _rate(na - nb, n),
            "n": n, "base_correct": nb, "adapter_correct": na,
            "gained": [k for k in keys if a[k]["correct"] and not b[k]["correct"]],
            "lost": [k for k in keys if b[k]["correct"] and not a[k]["correct"]],
            "left_out": len(set(b) | set(a)) - n}


def pooled(rows: list[dict]) -> dict:
    """Several paired() results (one per pack) as one: correct answers, n and left_out summed; "loss" is the share
    lost when each row's net loss is counted and no row's gain makes up for another row's loss."""
    rows = [r for r in rows if r and (r.get("n") or r.get("left_out"))]
    counted = [r for r in rows if r.get("n")]
    n = sum(r["n"] for r in counted)
    nb = sum(r["base_correct"] for r in counted)
    na = sum(r["adapter_correct"] for r in counted)
    lost = sum(min(0, r["adapter_correct"] - r["base_correct"]) for r in counted)
    return {"base": _rate(nb, n), "adapter": _rate(na, n), "delta": _rate(na - nb, n), "n": n,
            "base_correct": nb, "adapter_correct": na, "left_out": sum(int(r.get("left_out") or 0) for r in rows),
            "loss": _rate(lost, n)}


def _cond_acc(card: dict, key: str):
    return ((card.get("conditions") or {}).get(key) or {}).get("accuracy")


def _delta(a, b):
    return round(b - a, 4) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None


def compare_pack(base_card: dict, adapter_card: dict, conditions, thinking: bool = False, parts: dict | None = None
                 ) -> dict:
    """One pack's section of the report from its two scorecards (see the module docstring). `parts` maps probe ids
    to their group ("taught", "held_out", "locality", "abstain", "regression", or "drift": changed since the
    training export, left out of both); a probe it doesn't name gets default_part()."""
    parts = parts or {}

    def part_of(it):
        return parts.get(it.get("probe")) or default_part(it)

    out: dict = {}
    for cond in conditions:
        out[cond] = paired(base_card, adapter_card, cond, lambda it: part_of(it) == "taught", thinking)
    ctl_cond = "closed" if "closed" in conditions else conditions[0]
    controls = paired(base_card, adapter_card, ctl_cond, lambda it: part_of(it) in CONTROL_PARTS, thinking)
    by_part = {}
    for part in CONTROL_PARTS:
        row = paired(base_card, adapter_card, ctl_cond, lambda it, p=part: part_of(it) == p, thinking)
        if row["n"] or row["left_out"]:
            by_part[part] = row
    controls["parts"] = by_part
    controls["condition"] = ctl_cond
    out["controls"] = controls
    drift = {cond: paired(base_card, adapter_card, cond, lambda it: part_of(it) == "drift", thinking)
             for cond in conditions}
    if any(r["n"] or r["left_out"] for r in drift.values()):
        out["drift"] = drift
    out["overall"] = {}
    for cond in conditions:
        key = ev.condition_key(cond, thinking)
        out["overall"][key] = {"base": _cond_acc(base_card, key), "adapter": _cond_acc(adapter_card, key),
                               "delta": _delta(_cond_acc(base_card, key), _cond_acc(adapter_card, key))}
    out["probes"] = {"scored": (base_card.get("probes") or {}).get("scored"),
                     "skipped": {k: v for k, v in (base_card.get("skipped") or {}).items() if v}}
    errors = {side: sum(c.get("errors", 0) for c in (card.get("conditions") or {}).values())
              for side, card in (("base", base_card), ("adapter", adapter_card))}
    out["errors"] = errors
    return out


# ---------------------------------------------------------------------------------------------------- held out at export


def _norm_q(q) -> str:
    return " ".join(str(q or "").split()).casefold()


def read_heldout(recipe_dir) -> tuple[dict | None, str | None]:
    """The recipe's data/heldout.json (train_export's record of what was kept out of training) and, when it can't
    be used, why: (doc, None), (None, reason)."""
    path = Path(recipe_dir).expanduser() / "data" / "heldout.json"
    if not path.is_file():
        return None, f"{path} doesn't exist"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        return None, f"{path} can't be read as JSON: {e}"
    if not isinstance(doc, dict) or not isinstance(doc.get("probes"), list) or \
            not isinstance(doc.get("controls"), list):
        return None, f"{path} isn't a training-export heldout file (no probes/controls lists)"
    return doc, None


def heldout_parts(pack: Pack, doc: dict) -> dict | None:
    """{"parts": every current probe's group (see compare_pack) according to heldout.json `doc`, "drift": the probes
    that changed since the export ([{"id", "why"}]), "relabelled": the probes no longer marked as controls whose
    facts were held out (scored as held-out facts), "notes"}; None when the pack isn't in the export at all.

    The export's control facts are held out whatever the probes say now. A probe now marked as a control whose fact
    wasn't held out, a probe the export didn't have, and a question reworded since (a control fact's probe aside:
    that fact was never trained on, however it's asked) go to "drift"."""
    exported = {str(r.get("id")): r for r in doc.get("probes") or [] if isinstance(r, dict) and r.get("pack") == pack.slug}
    held = {str(c.get("fact_id")) for c in doc.get("controls") or []
            if isinstance(c, dict) and c.get("pack") == pack.slug and c.get("fact_id")}
    if not exported and not held:
        return None
    parts: dict = {}
    drift: list[dict] = []
    notes: list[str] = []
    relabelled = []
    for p in pack.probes():
        pid = p.get("id")
        if not isinstance(pid, str):
            continue
        fid = str(p.get("fact_id") or "")      # the probe's own fact, as tests_build.control_fact_ids reads it
        exp = exported.get(pid)
        same_q = exp is not None and _norm_q(exp.get("question")) == _norm_q(p.get("question"))
        family = p.get("family")
        if fid and fid in held:
            parts[pid] = "held_out"
            if not p.get("control"):
                relabelled.append(pid)
        elif p.get("control"):
            parts[pid] = "drift"
            drift.append({"id": pid, "why": "marked as a control now, but its fact wasn't held out at the export "
                                            "(the adapter may have been trained on it)"})
        elif exp is None:
            parts[pid] = "drift"
            drift.append({"id": pid, "why": "added after the export: the training data wasn't checked against it"})
        elif not same_q:
            parts[pid] = "drift"
            drift.append({"id": pid, "why": "reworded since the export: the training data was checked against the "
                                            "old question"})
        else:
            parts[pid] = str(family) if family in CONTROL_FAMILIES else "taught"
    if relabelled:
        notes.append(f"{pack.slug}: {len(relabelled)} probe(s) ({', '.join(relabelled[:5])}"
                     f"{f' and {len(relabelled) - 5} more, listed under heldout.relabelled' if len(relabelled) > 5 else ''})"
                     f" aren't marked as controls in the tests now, but their facts were held out of training at the "
                     f"export, so they are scored as held-out facts")
    return {"parts": parts, "drift": drift, "relabelled": relabelled, "notes": notes}


# ---------------------------------------------------------------------------------------------------- Godot


def _load_godot_bench():
    """godot_bench, imported only when Godot tasks are asked for (it may be missing in a trimmed build)."""
    from . import godot_bench
    return godot_bench


def _godot_pairs(rb: dict, ra: dict):
    """One task and condition's tries paired by try number: ([(base ok, adapter ok)] for the tries answered on both
    sides, how many were left out, how many pairs were asked with different seeds), or None when a side's report
    keeps no tries."""
    sb, sa = (rb or {}).get("samples"), (ra or {}).get("samples")
    if not isinstance(sb, list) or not isinstance(sa, list):
        return None
    bi = {s.get("i"): s for s in sb if isinstance(s, dict)}
    ai = {s.get("i"): s for s in sa if isinstance(s, dict)}
    pairs, left, seeds = [], 0, 0
    for k in sorted(set(bi) | set(ai), key=str):
        b, a = bi.get(k), ai.get(k)
        if b is None or a is None or b.get("error") or a.get("error"):
            left += 1
            continue
        if b.get("seed") != a.get("seed"):
            seeds += 1
        pairs.append((bool(b.get("ok")), bool(a.get("ok"))))
    return pairs, left, seeds


def _counted_row(nb: int, na: int, n: int, left: int, **extra) -> dict:
    return {"base": _rate(nb, n), "adapter": _rate(na, n), "delta": _rate(na - nb, n),
            "base_passed": f"{nb}/{n}", "adapter_passed": f"{na}/{n}", "n": n, "base_correct": nb,
            "adapter_correct": na, "left_out": left, **extra}


def compare_godot(base_rep: dict, adapter_rep: dict) -> dict:
    """{"overall": {condition: {"base", "adapter", "delta", "base_passed", "adapter_passed", "n", "base_correct",
    "adapter_correct", "left_out", "paired", "report"}}, "tasks": {task: {condition: {"base", "adapter", "delta",
    ...}}}, "only_base"/"only_adapter": conditions run on one side only, "tasks_only_base"/"tasks_only_adapter"}.

    Tries are paired by (task, condition, try number) and only those answered on both sides count (`paired`: True);
    `left_out` counts the rest. godot_bench's own rates (passed / answered, errors left out, so their denominators
    can differ between the sides) are kept under "report". Reports that keep no tries are compared on their passed /
    answered counts only when both sides answered the same number of tries (`paired`: False); otherwise base,
    adapter and delta are None and "unmeasured" says why."""
    cb, ca = list(base_rep.get("conditions") or []), list(adapter_rep.get("conditions") or [])
    conds = [c for c in cb if c in ca]
    tb, ta = base_rep.get("totals") or {}, adapter_rep.get("totals") or {}
    bt, at = base_rep.get("tasks") or {}, adapter_rep.get("tasks") or {}
    shared = [t for t in bt if t in at]

    def passed(tot):
        return f"{tot['passed']}/{tot['answered']}" if tot and "passed" in tot else None

    overall: dict = {}
    tasks: dict = {t: {} for t in shared}
    for c in conds:
        report = {"base": (base_rep.get("overall") or {}).get(c), "adapter": (adapter_rep.get("overall") or {}).get(c),
                  "base_passed": passed(tb.get(c)), "adapter_passed": passed(ta.get(c)),
                  "base_errors": (tb.get(c) or {}).get("errors"), "adapter_errors": (ta.get(c) or {}).get("errors")}
        per_task = {t: _godot_pairs(bt[t].get(c) or {}, at[t].get(c) or {}) for t in shared}
        if shared and all(v is not None for v in per_task.values()):
            n = nb = na = left = seeds = 0
            for t, (pairs, lo, sd) in per_task.items():
                tb_ok, ta_ok = sum(1 for b, _ in pairs if b), sum(1 for _, a in pairs if a)
                tasks[t][c] = _counted_row(tb_ok, ta_ok, len(pairs), lo)
                n, nb, na, left, seeds = n + len(pairs), nb + tb_ok, na + ta_ok, left + lo, seeds + sd
            row = _counted_row(nb, na, n, left, paired=True, report=report)
            if seeds:
                row["seeds_differ"] = seeds
            if not n:
                row["unmeasured"] = "no try was answered on both sides"
            overall[c] = row
            continue
        # no tries to pair: passed / answered, and only when both sides answered as many tries
        for t in shared:
            rb_, ra_ = bt[t].get(c) or {}, at[t].get(c) or {}
            tasks[t][c] = {"base": rb_.get("rate"), "adapter": ra_.get("rate"), "delta": _delta(rb_.get("rate"),
                                                                                                 ra_.get("rate"))}
        rows_b = [bt[t].get(c) or {} for t in shared]
        rows_a = [at[t].get(c) or {} for t in shared]
        if shared and all("answered" in r and "passed" in r for r in rows_b + rows_a):
            cnt_b = (sum(int(r["passed"]) for r in rows_b), sum(int(r["answered"]) for r in rows_b))
            cnt_a = (sum(int(r["passed"]) for r in rows_a), sum(int(r["answered"]) for r in rows_a))
            asked = max(sum(int(r.get("n") or r["answered"]) for r in rows_b),
                        sum(int(r.get("n") or r["answered"]) for r in rows_a))
        elif not (bt.keys() ^ at.keys()) and tb.get(c) and ta.get(c) and "answered" in tb[c] and "answered" in ta[c]:
            cnt_b = (int(tb[c]["passed"]), int(tb[c]["answered"]))
            cnt_a = (int(ta[c]["passed"]), int(ta[c]["answered"]))
            asked = max(int(tb[c].get("n") or cnt_b[1]), int(ta[c].get("n") or cnt_a[1]))
        else:
            overall[c] = {"base": report["base"], "adapter": report["adapter"], "delta": None,
                          "base_passed": report["base_passed"], "adapter_passed": report["adapter_passed"],
                          "paired": False, "report": report,
                          "unmeasured": "the reports keep neither the tries nor the passed/answered counts"}
            continue
        if cnt_b[1] == cnt_a[1] and cnt_b[1]:
            overall[c] = _counted_row(cnt_b[0], cnt_a[0], cnt_b[1], max(0, asked - cnt_b[1]), paired=False,
                                      report=report)
        else:
            overall[c] = {"base": report["base"], "adapter": report["adapter"], "delta": None,
                          "base_passed": f"{cnt_b[0]}/{cnt_b[1]}", "adapter_passed": f"{cnt_a[0]}/{cnt_a[1]}",
                          "paired": False, "report": report,
                          "unmeasured": (f"the two sides answered different numbers of tries ({cnt_b[1]} and "
                                         f"{cnt_a[1]}: the rest were errors) and the reports keep no tries to "
                                         f"pair, so their pass rates have different denominators")}
    return {"overall": overall, "tasks": {t: v for t, v in tasks.items() if v},
            "only_base": [c for c in cb if c not in ca], "only_adapter": [c for c in ca if c not in cb],
            "tasks_only_base": [t for t in bt if t not in at], "tasks_only_adapter": [t for t in at if t not in bt]}


# ---------------------------------------------------------------------------------------------------- the verdict


def _pct(v) -> str:
    """A share as a percentage: whole when it is one, else with one decimal (18/19 → "94.7%")."""
    if v is None:
        return "-"
    x = round(v * 100, 1)
    return f"{x:.0f}%" if x == int(x) else f"{x:.1f}%"


def _pts(d, ok=None) -> str:
    """A change (a share) as points with one decimal. When the check it belongs to failed (`ok` False) it is
    rounded down, toward the failing side, so the text never reads as if the check had passed (+4.99 → "+4.9")."""
    if d is None:
        return "?"
    x = d * 100
    x = math.floor(x * 10 + 1e-6) / 10 if ok is False else round(x, 1)
    return f"{x + 0.0:+.1f} points"


def _counts(row) -> tuple[int, int, int] | None:
    """(n, base right, adapter right) of a row, or None when it has no counts."""
    if not isinstance(row, dict):
        return None
    vals = (row.get("n"), row.get("base_correct"), row.get("adapter_correct"))
    if all(isinstance(v, int) and not isinstance(v, bool) for v in vals) and vals[0] > 0:
        return vals
    return None


def _exact(row):
    """A row's change worked out from its counts ((adapter right - base right) / n), not from rounded rates; its
    delta when it has no counts."""
    c = _counts(row)
    if c:
        return (c[2] - c[1]) / c[0]
    d = (row or {}).get("delta")
    return float(d) if isinstance(d, (int, float)) and not isinstance(d, bool) else None


def _loss(rows: list[dict]) -> float:
    """The share lost over `rows` when each row's net loss counts and no row's gain makes up for another's."""
    n = sum(r["n"] for r in rows)
    return sum(min(0, r["adapter_correct"] - r["base_correct"]) for r in rows) / n if n else 0.0


def _too_thin(row: dict, unit: str, right: str) -> str | None:
    """Why a rise on `row` can't carry the verdict (too few paired items, too few more right, too many left out),
    or None when it can."""
    c = _counts(row)
    if c is None:
        return f"there are no {unit} counts to check it against"
    n, nb, na = c
    if n < MIN_CARRY_N:
        return f"only {n} paired {unit} (at least {MIN_CARRY_N} are needed)"
    if na - nb < MIN_CARRY_GAIN:
        return f"only {na - nb} more {right} on the adapter side (at least {MIN_CARRY_GAIN} are needed)"
    left = int(row.get("left_out") or 0)
    if left and left / (n + left) > MAX_LEFT_OUT + _EPS:
        return f"{left} of {n + left} {unit} had no verdict on one side and were left out (more than {MAX_LEFT_OUT:.0%})"
    return None


def _base_right(row) -> int:
    """How many of a row's items the base side got right (0 when it has no counts and no positive base rate): the
    items that could fall. A row with no counts but a base rate above 0 counts as 1, so a hand-made row isn't
    mistaken for one that couldn't fall."""
    c = _counts(row)
    if c:
        return c[1]
    b = (row or {}).get("base") if isinstance(row, dict) else None
    return 1 if isinstance(b, (int, float)) and not isinstance(b, bool) and b > 0 else 0


def _word(d) -> str:
    return "rose" if d > _EPS else ("fell" if d < -_EPS else "stayed at")


def _span(row: dict, d: float, ok) -> str:
    """"40% → 50% (+10.0 points" or, with no change, "40% (+0.0 points"."""
    if abs(d) <= _EPS:
        return f"{_pct(row.get('base'))} ({_pts(0.0)}"
    return f"{_pct(row.get('base'))} → {_pct(row.get('adapter'))} ({_pts(d, ok)}"


def verdict(result: dict) -> dict:
    """Whether to keep the adapter, and why, from a result's packs / regression / godot / heldout sections (see the
    module docstring for the rule). Returns {"keep", "reasons" (plain English, with numbers), "checks": {name: {"ok"
    (True/False, None when not measured), ...numbers}}}. Every check uses exact counts; the numbers in the reasons
    are rounded for reading only."""
    reasons: list[str] = []
    checks: dict = {}
    sections = result.get("packs") or {}
    packs = {k: v for k, v in sections.items() if isinstance(v, dict) and "skipped" not in v}
    skipped = {k: v["skipped"] for k, v in sections.items() if isinstance(v, dict) and "skipped" in v}
    godot = result.get("godot") or {}
    g_over = (godot.get("overall") or {}) if "skipped" not in godot else {}
    held = result.get("heldout") or {}
    unfair = held.get("holdout") is False
    tol = LOCALITY_TOLERANCE

    # 1. it has to help: the packs' closed-book tests, or Godot closed-book; and neither may fall
    closed = pooled([p.get("closed") for p in packs.values()])
    closed_ok, closed_fell = None, False
    if closed["n"]:
        d = _exact(closed)
        rises = d >= PROMOTE_MARGIN - _EPS
        closed_fell = d < -tol - _EPS
        why_not = None
        if rises:
            why_not = _too_thin(closed, "probes", "right answer(s)") or (
                "the training export kept examples that overlap the tests (holdout=False), so these questions may "
                "have been trained on" if unfair else None)
        closed_ok = rises and why_not is None
        checks["closed"] = {"ok": closed_ok, **closed, "needs": PROMOTE_MARGIN, "may_fall": tol}
        if why_not:
            checks["closed"]["cannot_carry"] = why_not
        if closed_fell:
            checks["closed"]["fell"] = True
        per = "" if len(packs) < 2 else " (" + "; ".join(
            f"{k}: {_pct(p['closed']['base'])} → {_pct(p['closed']['adapter'])}" for k, p in packs.items()
            if (p.get("closed") or {}).get("n")) + ")"
        text = (f"closed-book accuracy on the packs' tests {_word(d)} {_span(closed, d, closed_ok)}, n={closed['n']}; "
                f"needs +{PROMOTE_MARGIN * 100:.0f}){per}")
        if closed_fell:
            text += f": it fell by more than the {tol * 100:.0f} points it may, so it can't be kept whatever else rose"
        elif why_not:
            text += f", but that can't carry the verdict: {why_not}"
        elif not closed_ok:
            text += ": not enough on its own"
        reasons.append(text)
    else:
        checks["closed"] = {"ok": None}
        reasons.append("closed-book accuracy on the packs' tests wasn't measured"
                       + (" (no closed condition was run, or no taught probe got a verdict on both sides)" if packs
                          else " (no pack could be scored)"))
    g_closed = g_over.get("closed")
    gd_ = _exact(g_closed) if g_closed and g_closed.get("delta") is not None else None
    godot_ok, godot_fell = None, False
    if gd_ is not None:
        rises = gd_ >= GODOT_MARGIN - _EPS
        godot_fell = gd_ < -GODOT_RULES_TOLERANCE - _EPS
        why_not = _too_thin(g_closed, "tries", "passing script(s)") if rises else None
        godot_ok = rises and why_not is None
        checks["godot_closed"] = {"ok": godot_ok, **{k: v for k, v in g_closed.items() if k != "report"},
                                  "needs": GODOT_MARGIN, "may_fall": GODOT_RULES_TOLERANCE}
        if why_not:
            checks["godot_closed"]["cannot_carry"] = why_not
        if godot_fell:
            checks["godot_closed"]["fell"] = True
        how = "; tries answered on both sides" if g_closed.get("paired") else ""
        if g_closed.get("left_out"):
            how += f"; {g_closed['left_out']} left out"
        text = (f"Godot closed-book pass rate {_word(gd_)} {_span(g_closed, gd_, godot_ok)}, "
                f"{g_closed.get('base_passed')} → {g_closed.get('adapter_passed')} scripts passed{how}; needs "
                f"+{GODOT_MARGIN * 100:.0f})")
        if godot_fell:
            text += (f": it fell by more than the {GODOT_RULES_TOLERANCE * 100:.0f} points it may, so it can't be "
                     f"kept whatever else rose")
        elif why_not:
            text += f", but that can't carry the verdict: {why_not}"
        elif not godot_ok:
            text += ": not enough on its own"
        reasons.append(text)
    else:
        checks["godot_closed"] = {"ok": None}
        why = godot.get("skipped") or (g_closed or {}).get("unmeasured") or "the closed condition wasn't run"
        reasons.append(f"Godot closed-book pass rate wasn't measured: {why}")
    helps = (bool(closed_ok) or bool(godot_ok)) and not closed_fell and not godot_fell
    if closed_ok is None and godot_ok is None:
        reasons.append("nothing measured whether the adapter helps, so it can't be kept")

    # 2. it must not break what it wasn't trained on: every part of the controls, all of them, the regression set
    reg = result.get("regression") or {}
    reg_measured = bool(reg.get("n"))
    cells = []                      # (pack, part, row): each part of each pack's controls, with a verdict on both sides
    ctl_left = 0
    for k, p in packs.items():
        c = p.get("controls") or {}
        ctl_left += int(c.get("left_out") or 0)
        prts = {name: row for name, row in (c.get("parts") or {}).items() if row.get("n")}
        if prts:
            cells += [(k, name, row) for name, row in prts.items()]
        elif c.get("n"):
            cells.append((k, "controls", c))
    controls_ok = True
    ctl_right = sum(_base_right(r) for _, _, r in cells)   # control items the base got right: the ones that could fall
    if cells:
        allc = pooled([r for _, _, r in cells])
        all_loss = _loss([r for _, _, r in cells])
        part_rows = {}
        for name in dict.fromkeys(nm for _, nm, _ in cells):
            rows = [r for _, nm, r in cells if nm == name]
            pr = pooled(rows)
            ploss = _loss(rows)
            part_rows[name] = {"ok": ploss >= -tol - _EPS, **{k: pr[k] for k in ("base", "adapter", "delta", "n",
                                                                                    "base_correct", "adapter_correct")},
                               "loss": round(ploss, 4), "_d": _exact(pr), "_loss": ploss}
        bad = [nm for nm, r in part_rows.items() if not r["ok"]]
        pooled_ok = all_loss >= -tol - _EPS
        controls_ok = pooled_ok and not bad
        checks["controls"] = {"ok": controls_ok, **{k: allc[k] for k in ("base", "adapter", "delta", "n",
                                                                        "base_correct", "adapter_correct")},
                              "left_out": ctl_left, "loss": round(all_loss, 4), "tolerance": tol,
                              "parts": {nm: {k: v for k, v in r.items() if not k.startswith("_")}
                                        for nm, r in part_rows.items()}}
        detail = "; ".join(f"{PART_NAMES.get(nm, nm)} {_pct(r['base'])} → {_pct(r['adapter'])} (n={r['n']})"
                           for nm, r in part_rows.items())
        net = _exact(allc)
        if not ctl_right:
            # nothing could fall: "held" would claim a check that couldn't fail
            checks["controls"]["ok"] = None
            checks["controls"]["blind"] = (f"the base got none of the {allc['n']} control item(s) right, so none "
                                           f"could fall")
            reasons.append(f"the controls couldn't show damage: the base got none of their {allc['n']} item(s) right "
                           f"({_pct(allc['base'])} → {_pct(allc['adapter'])}), so none could fall"
                           + (f" [{detail}]" if len(part_rows) > 1 or "controls" not in part_rows else ""))
        elif controls_ok:
            reasons.append(f"controls held: {_span(allc, net, True)}, n={allc['n']}; each part may drop at most "
                           f"{tol * 100:.0f} points)" + (f" [{detail}]" if len(part_rows) > 1 or
                                                          "controls" not in part_rows else ""))
        else:
            fell = []
            for nm in bad:
                r = part_rows[nm]
                if r["_d"] < -tol - _EPS:
                    fell.append(f"{PART_NAMES.get(nm, nm)} fell {_pct(r['base'])} → {_pct(r['adapter'])} "
                                f"({_pts(r['_d'], False)}, n={r['n']})")
                else:
                    fell.append(f"{PART_NAMES.get(nm, nm)}: {_pts(r['_loss'], False)} in some pack(s), which gains "
                                f"in another pack don't make up for (n={r['n']})")
            if not fell:
                fell.append(f"controls lost {_pts(all_loss, False)} counting each part's loss on its own "
                            f"(n={allc['n']})")
            context = "" if list(part_rows) == ["controls"] else (
                f" [all controls {_pct(allc['base'])} → {_pct(allc['adapter'])}, n={allc['n']}: a gain in one part "
                f"doesn't make up for a loss in another; {detail}]")
            reasons.append("the adapter broke answers it wasn't trained on: " + "; ".join(fell)
                           + f"; at most -{tol * 100:.0f} points allowed" + context)
        for k, p in packs.items():
            rows = [r for kk, _, r in cells if kk == k]
            if len(packs) > 1 and rows and _loss(rows) < -tol - _EPS:
                own = pooled(rows)
                reasons.append(f"warning: in {k} alone the controls fell {_pct(own['base'])} → {_pct(own['adapter'])} "
                               f"(n={own['n']})")
    else:
        checks["controls"] = {"ok": None, "left_out": ctl_left}
        if not packs:
            what = "no pack was scored, so damage to what the adapter wasn't trained on wasn't checked on packs"
        elif ctl_left:
            what = (f"none of the packs' {ctl_left} control item(s) got a verdict on both sides, so they say nothing "
                    f"about damage to what the adapter wasn't trained on")
        else:
            what = "the packs have no control items (held-out facts, locality, abstain)"
        if packs and reg_measured and _base_right(reg):
            what += ("; damage to what the adapter wasn't trained on was only checked by the regression set"
                     if not ctl_left else "; only the regression set checked it")
        reasons.append(what)
    regression_ok = True
    reg_right = _base_right(reg) if reg_measured else 0    # regression questions the base got right
    if reg_measured:
        d = _exact(reg)
        ok = d >= -tol - _EPS
        regression_ok = ok
        checks["regression"] = {"ok": ok, **{k: reg.get(k) for k in ("base", "adapter", "delta", "n", "base_correct",
                                                                     "adapter_correct", "left_out") if k in reg},
                                "tolerance": tol}
        if not reg_right:
            checks["regression"]["ok"] = None
            checks["regression"]["blind"] = (f"the base got none of the {reg['n']} regression question(s) right, so "
                                             f"none could fall")
            reasons.append(f"the regression set couldn't show damage: the base got none of its {reg['n']} "
                           f"question(s) right ({_pct(reg.get('base'))} → {_pct(reg.get('adapter'))}), so none "
                           f"could fall")
        else:
            reasons.append(("general questions held" if ok else "the adapter broke general questions")
                           + f": regression set {_span(reg, d, ok)}, n={reg['n']}; at most -{tol * 100:.0f} "
                             f"allowed)")
    else:
        checks["regression"] = {"ok": None}
        reasons.append(f"the regression set wasn't checked: {reg.get('skipped') or 'no item got a verdict'}")
    # A damage check counts only when something could fall: a control part or the regression set the base got at
    # least one item of right. A base that got every one of them wrong can't lose any, whatever the adapter does.
    damage_measured = bool(cells) or reg_measured
    damage_checked = bool(ctl_right) or bool(reg_right)
    if not damage_measured:
        reasons.append("no check for collateral damage ran (no control item and no regression question got a "
                       "verdict on both sides), so it can't be kept: build the packs' tests or keep the regression "
                       "set on")
    elif not damage_checked:
        seen = (sum(int(r.get("n") or 0) for _, _, r in cells) if cells else 0) + (int(reg.get("n") or 0)
                                                                                    if reg_measured else 0)
        reasons.append(f"collateral damage couldn't be seen: the base got none of the {seen} control/regression "
                       f"item(s) right, so none could fall whatever the adapter did, and it can't be kept: add items "
                       f"the base model answers correctly (locality items with no expect phrase use the base's own "
                       f"answer as the reference) or keep the regression set on")

    # 3. retrieval must not get worse
    retrieval = pooled([p.get("retrieval") for p in packs.values()])
    retrieval_ok = True
    if retrieval["n"]:
        d = _exact(retrieval)
        ok = d >= -RETRIEVAL_TOLERANCE - _EPS
        retrieval_ok = ok
        checks["retrieval"] = {"ok": ok, **retrieval, "tolerance": RETRIEVAL_TOLERANCE}
        reasons.append(("with the facts in front of it" if ok else "with the facts in front of it, it got worse")
                       + f": {_span(retrieval, d, ok)}, n={retrieval['n']}; at most "
                         f"-{RETRIEVAL_TOLERANCE * 100:.0f} allowed)")
    else:
        checks["retrieval"] = {"ok": None}

    # 4. Godot with the rules must not regress
    g_rules = g_over.get("rules")
    rd = _exact(g_rules) if g_rules and g_rules.get("delta") is not None else None
    rules_ok = True
    if rd is not None:
        ok = rd >= -GODOT_RULES_TOLERANCE - _EPS
        rules_ok = ok
        checks["godot_rules"] = {"ok": ok, **{k: v for k, v in g_rules.items() if k != "report"},
                                 "tolerance": GODOT_RULES_TOLERANCE}
        how = f"; {g_rules['left_out']} left out" if g_rules.get("left_out") else ""
        reasons.append(("Godot with the rules held" if ok else "Godot with the rules got worse")
                       + f": {_span(g_rules, rd, ok)}, {g_rules.get('base_passed')} → {g_rules.get('adapter_passed')}"
                         f"{how}; at most -{GODOT_RULES_TOLERANCE * 100:.0f} allowed)")
    else:
        checks["godot_rules"] = {"ok": None}
        if "skipped" not in godot:
            why = (g_rules or {}).get("unmeasured") or "the rules condition wasn't run"
            reasons.append(f"Godot with the rules wasn't checked: {why}")

    # what the held-out set rests on
    if unfair:
        reasons.append("warning: the training export was made with holdout=False, so examples that overlap the tests "
                       "were trained on: closed-book accuracy on the packs can't carry the verdict, and controls that "
                       "held may have been seen in training")
    drift = sum(len(v) for v in (held.get("drift") or {}).values())
    if drift:
        reasons.append(f"{drift} probe(s) changed since the training export and were left out of the comparison "
                       f"(each pack's drift section and the notes say which and why)")
    if skipped:
        reasons.append("not scored: " + "; ".join(f"{k} ({why})" for k, why in skipped.items()))
    keep = helps and controls_ok and regression_ok and retrieval_ok and rules_ok and damage_checked
    reasons.insert(0, "keep it" if keep else "don't keep it")
    return {"keep": keep, "reasons": reasons, "checks": checks}


# ---------------------------------------------------------------------------------------------------- running


def _resolve_packs(packs, store) -> list[Pack]:
    if packs is None:
        return []
    if isinstance(packs, str):
        packs = [p.strip() for p in packs.split(",") if p.strip()]
    elif isinstance(packs, Pack):
        packs = [packs]
    out, seen = [], set()
    for p in packs:
        if not isinstance(p, Pack):
            st = store or PackStore()
            try:
                p = st.get(str(p))
            except KeyError:
                named = [q for q in st.list() if q.name.strip().lower() == str(p).strip().lower()]
                if not named:
                    raise
                p = named[0]
        if p.id not in seen:
            seen.add(p.id)
            out.append(p)
    return out


def data_dir() -> Path:
    """Periscope's data folder: $PERISCOPE_DATA, else ~/.periscope."""
    return Path(os.environ.get("PERISCOPE_DATA") or Path.home() / ".periscope").expanduser()


def evals_dir() -> Path:
    """Where reports go when no recipe folder is given: <periscope data>/lora-evals/."""
    return data_dir() / "lora-evals"


def _read_recipe(recipe_dir: Path) -> dict:
    path = recipe_dir / "recipe.json"
    if not path.is_file():
        raise AdapterEvalError(f"{recipe_dir} has no recipe.json: make the recipe first (lora recipe ...) or leave "
                               f"recipe_dir out to save the report in {evals_dir()}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise AdapterEvalError(f"{path} can't be read as JSON: {e}") from None
    if not isinstance(data, dict):
        raise AdapterEvalError(f"{path} isn't a JSON object")
    if "history" in data and not isinstance(data["history"], list):
        raise AdapterEvalError(f"{path} has a \"history\" that isn't a list; fix it before evaluating")
    return data


@contextmanager
def _locked(path: Path):
    """An exclusive lock on `path` (a lock file) where the platform has fcntl; nothing elsewhere."""
    try:
        import fcntl
    except ImportError:  # pragma: no cover - Windows
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _stamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _free(folder: Path, stem: str) -> str:
    """`stem`, or stem-2, stem-3 … so that no <stem>*.json in `folder` is overwritten."""
    k, cand = 2, stem
    while any(folder.glob(f"{cand}.json")) or any(folder.glob(f"{cand}.*.json")):
        cand, k = f"{stem}-{k}", k + 1
    return cand


def _packs_differ(recipe: dict, pack_objs: list[Pack]) -> str | None:
    """How the packs being evaluated differ from the ones recipe.json was made from (its "packs" list), in words;
    None when they are the same (or the recipe doesn't list any)."""
    made = {str(e.get("slug")): e for e in recipe.get("packs") or [] if isinstance(e, dict) and e.get("slug")}
    if not made:
        return None
    now = {p.slug: p for p in pack_objs}
    bits = []
    for slug, p in now.items():
        if slug not in made:
            bits.append(f"{slug} isn't in the recipe")
        elif made[slug].get("version") is not None and made[slug].get("version") != p.version:
            bits.append(f"{slug} is v{p.version} now, the recipe was made from v{made[slug].get('version')}")
    missing = [slug for slug in made if slug not in now]
    if missing:
        bits.append(f"not evaluated: {', '.join(missing)}")
    return "; ".join(bits) or None


def _same_answers(cards: dict, reg_cards: dict) -> tuple[int, int]:
    """(answers compared, answers identical) over every item both sides answered: a swap between the sides that
    didn't happen shows as every answer the same."""
    pairs = [(v.get("base"), v.get("adapter")) for v in cards.values()]
    pairs.append((reg_cards.get("base"), reg_cards.get("adapter")))
    seen = same = 0
    for b, a in pairs:
        if not isinstance(b, dict) or not isinstance(a, dict) or "items" not in b or "items" not in a:
            continue
        ans = {(i.get("probe"), i.get("condition"), bool(i.get("thinking"))): i.get("answer")
               for i in b.get("items") or [] if isinstance(i, dict) and not i.get("error") and i.get("answer")}
        for i in a.get("items") or []:
            if not isinstance(i, dict) or i.get("error") or not i.get("answer"):
                continue
            k = (i.get("probe"), i.get("condition"), bool(i.get("thinking")))
            if k in ans:
                seen += 1
                same += ans[k] == i["answer"]
    return seen, same


def _regression_items(pack_objs: list[Pack], regression, rep: dict) -> tuple[list[dict], str]:
    if isinstance(regression, (list, tuple)):
        return [dict(r) for r in regression if isinstance(r, dict)], "given"
    items, seen = [], {}
    for p in pack_objs:
        for r in p.regression():
            if not isinstance(r, dict) or not r.get("id"):
                continue
            if r["id"] in seen:
                if seen[r["id"]] != r.get("question"):
                    _note(rep, f"regression item {r['id']} of {p.slug} has the same id as one of an earlier pack "
                               f"with a different question; the earlier one was used")
                continue
            seen[r["id"]] = r.get("question")
            items.append({**r, "family": "regression"})
    if items:
        return items, "packs"
    from .tests_build import default_regression
    return default_regression(), "built-in"


_REGRESSION_PACK = SimpleNamespace(id="regression", slug="regression", name="regression set", version=0,
                                   facts=lambda: [], probes=lambda: [], save_scorecard=None)


def evaluate_adapter(packs, base=None, adapter=None, toggle_lora: bool = False, *, store=None,
                     conditions=("closed", "retrieval"), godot: bool = True, godot_n: int = 3,
                     godot_conditions=("closed", "rules"), limit: int | None = None, report: dict | None = None,
                     recipe_dir=None, judge=None, thinking: bool = False, parallel: int = 2, regression=True,
                     godot_tasks=None, godot_packs=None, godot_bin: str | None = None, lora_id: int = 0,
                     adapter_scale: float = 1.0, lora_url: str | None = None, between_sides=None, out_dir=None,
                     save_base_report: bool = False, against_report=None, save: bool = True, log=None) -> dict:
    """Base model against model+adapter on `packs` (Pack objects, keys, or "a,b") and, with `godot`, on the Godot
    suite. Returns the report (format "adapter-eval/1"; see the module docstring) and saves it unless save=False.

    - `base`: a TargetSpec (or what TargetSpec.of takes). Give either `adapter` (a second endpoint: the merged model,
      or another server with the adapter), or `toggle_lora=True` (base's llama-server has the adapter loaded:
      `lora_id`, set to 0.0 for the base side and `adapter_scale` for the adapter side; `lora_url` if its root
      isn't the base URL without /v1).
    - `save_base_report=True`: score `base` alone (no adapter, no toggle) and save it as a base report (format
      "adapter-eval-base/1", see the module docstring) to compare a variant against later. Returns that report.
    - `against_report`: a saved base report (its path, its id, "latest", or the dict load_base_report returns);
      `adapter` is then the one endpoint to score (the variant served now) and `base` is left out: the saved side
      stands in for a live base side in every check. Refused, before any request, when the settings, the held-out
      set or the prompts differ from the report's (see the module docstring).
    - `conditions`: evaluate.score's ("closed", "retrieval"); `limit`: at most this many probes per pack (round-robin
      across families; what was left out is in each pack's `probes.skipped`); `judge`: a Teacher for answers
      strings can't settle; `thinking`: ask with thinking on; `parallel`: requests in flight.
    - `regression`: True (the packs' tests/regression.jsonl, else the built-in set), False, or a list of items.
    - `godot`, `godot_n`, `godot_conditions`, `godot_tasks` (default: the whole suite), `godot_packs` (for retrieval
      conditions; default `packs`), `godot_bin`: passed to godot_bench.run.
    - `between_sides`: called with no arguments after the base side and before the adapter side. For a model only
      one copy of which fits in memory (GLM-5.3-Flash on one Spark: ~100 GiB as EXL3), give both sides the same
      URL and swap the served checkpoint here (e.g. restart the server with MODEL_DIR=<merged, requantized dir>).
      Mind what the base side is: against the stock checkpoint (another quantization of the original weights),
      the delta is the adapter plus the difference between the two quantizations. For a fair comparison, serve the
      unmerged bf16 weights requantized with the same exllamav3 settings as the base side (see the module
      docstring). settings.between_sides records that it ran; nothing here can verify that the swap happened.
    - `recipe_dir`: a recipe folder with recipe.json: the report is saved there and recorded in its history, and
      its data/heldout.json (the training export's record of what was held out) decides which probes count as
      held out (see the module docstring). Otherwise `out_dir` (default <periscope data>/lora-evals/). `report`: a
      dict filled in place with counts, errors and notes. `log`: called with progress lines.

    Raises ValueError for bad arguments, AdapterEvalError when the adapter can't be switched, a saved base report
    doesn't match, or nothing could be measured. A pack that can't be scored (no probes, every request failed) is
    listed with the reason, not fatal."""
    log = log or logger.info
    rep = _report(report)
    t0, started = time.time(), now_iso()
    saved_base, saved_path = None, None
    if save_base_report and against_report is not None:
        raise ValueError("give save_base_report=True (score the base model and save it) or against_report=... "
                         "(compare a variant with a saved base report), not both")
    if save_base_report:
        if toggle_lora or adapter is not None or between_sides is not None:
            raise ValueError("save_base_report scores one endpoint, base=...: leave adapter, toggle_lora and "
                             "between_sides out")
        if base is None:
            raise ValueError("save_base_report needs base=TargetSpec(url, model): the stock model's endpoint")
        mode = "base_report"
    elif against_report is not None:
        if toggle_lora or base is not None or between_sides is not None:
            raise ValueError("against_report compares adapter=TargetSpec(...) (the one endpoint serving your model "
                             "now) with a saved base report: leave base, toggle_lora and between_sides out")
        if adapter is None:
            raise ValueError("against_report needs adapter=TargetSpec(url, model): the endpoint serving your model "
                             "now")
        saved_base, saved_path = load_base_report(against_report, recipe_dir=recipe_dir, out_dir=out_dir)
        mode = "against_report"
    else:
        if base is None:
            raise ValueError("give base=TargetSpec(url, model): the base model's endpoint")
        if toggle_lora and adapter is not None:
            raise ValueError("give either adapter=TargetSpec(...) or toggle_lora=True, not both")
        if not toggle_lora and adapter is None:
            raise ValueError("give adapter=TargetSpec(url, model) (a second endpoint) or toggle_lora=True (one "
                             "llama-server with the adapter loaded)")
        mode = "toggle_lora" if toggle_lora else "two_targets"
    base_spec = TargetSpec.of(base) if base is not None else None
    kind_was = None
    if toggle_lora and base_spec.kind != "llama-server":
        # only a llama-server has /lora-adapters: treat the side as one (cache_prompt false included)
        kind_was = base_spec.kind
        base_spec = dataclasses.replace(base_spec, kind="llama-server")
    adapter_spec = None if mode == "base_report" else (base_spec if toggle_lora else TargetSpec.of(adapter))
    if toggle_lora and "lora" in (base_spec.extra_body or {}):
        raise ValueError("extra_body has a per-request \"lora\" field: llama-server would use it instead of the scale "
                         "toggle mode sets, so the base side wouldn't be the base model; leave it out")
    if toggle_lora and float(adapter_scale) == 0.0:
        raise ValueError("adapter_scale is 0: the adapter side would be the base model again (toggle mode sets the "
                         "adapter to 0.0 for the base side and adapter_scale for the adapter side)")
    if isinstance(conditions, str):
        conditions = tuple(c.strip() for c in conditions.split(",") if c.strip())
    conditions = tuple(dict.fromkeys(conditions or ()))
    bad = [c for c in conditions if c not in ev.CONDITIONS]
    if bad or not conditions:
        raise ValueError(f"conditions must be some of {ev.CONDITIONS}, not {bad or list(conditions)}")
    if isinstance(godot_conditions, str):
        godot_conditions = [c.strip() for c in godot_conditions.split(",") if c.strip()]
    godot_conditions = tuple(dict.fromkeys(godot_conditions or ()))
    if isinstance(godot_tasks, str):
        godot_tasks = [t.strip() for t in godot_tasks.split(",") if t.strip()]
    if int(godot_n) < 1:
        raise ValueError("godot_n must be at least 1")
    pack_objs = _resolve_packs(packs, store)
    if not pack_objs and not godot:
        raise ValueError("nothing to evaluate: give some packs, or godot=True")
    g_packs = pack_objs if godot_packs is None else _resolve_packs(godot_packs, store)
    recipe_path = Path(recipe_dir).expanduser() if recipe_dir else None
    recipe_data = None
    if recipe_path is not None:
        if save:
            recipe_data = _read_recipe(recipe_path)          # fail now, not after hours of requests
        elif (recipe_path / "recipe.json").is_file():
            try:
                recipe_data = _read_recipe(recipe_path)
            except AdapterEvalError:
                recipe_data = None
    base_t = base_spec.target() if base_spec is not None else None
    adapter_t = adapter_spec.target() if adapter_spec is not None else None
    notes: list[str] = []
    if kind_was not in (None, "openai"):
        notes.append(f"toggle mode needs a llama-server (it switches the adapter through /lora-adapters), so the "
                     f"target is recorded and asked as kind llama-server, not {kind_was}")
    same_endpoint = mode == "two_targets" and base_spec.public() == adapter_spec.public()
    if same_endpoint and between_sides is None:
        notes.append("base and adapter are the same endpoint and model: the comparison only measures noise")
    elif same_endpoint:
        notes.append("base and adapter are the same endpoint and model, and between_sides was called in between to "
                     "swap what it serves: nothing here can verify that the swap happened (compare the two sides' "
                     "answers under `cards`)")
    if between_sides is not None:
        notes.append("between_sides swapped the served model between the sides: if the adapter side is the merged "
                     "weights requantized (GLM-5.3-Flash on one Spark) and the base side is the stock checkpoint, the "
                     "delta is the adapter plus the difference between the two quantizations; for a fair comparison "
                     "the base side should be the unmerged bf16 weights requantized with the same exllamav3 settings")
    saved_endpoint = False
    if saved_base is not None:
        sb = saved_base.get("base") or {}
        ap = adapter_spec.public()
        saved_endpoint = all(sb.get(k) == ap.get(k) for k in ("base_url", "model", "kind"))
        notes.append(f"the base side is the saved base report {saved_base.get('id') or saved_path.stem} "
                     f"({sb.get('model') or 'model'} at {sb.get('base_url')}, made {saved_base.get('at')}); only the "
                     f"adapter side was asked now"
                     + (": the same endpoint and model name as the report, as expected when one machine serves one "
                        "checkpoint at a time; nothing here can verify that a different checkpoint is served now "
                        "(see answer_check)" if saved_endpoint else ""))
    personal = [p.slug for p in pack_objs if holds_personal_copies(p.meta)]
    if godot:
        personal += [p.slug for p in g_packs if holds_personal_copies(p.meta) and p.slug not in personal]
    private = bool(personal) or bool((saved_base or {}).get("private"))
    if personal:
        notes.append(f"{', '.join(personal)} hold(s) personal copies of books: this report (and its Godot reports, "
                     f"which keep the facts shown under retrieval conditions) has model answers about them and text "
                     f"from them, for your private use only; nothing was uploaded")
    elif private:
        notes.append("the saved base report is private (it holds answers about packs built from personal copies of "
                     "books), so this report is too: for your private use only; nothing was uploaded")

    # Which probes are held out: the training export's record when the recipe has one, else the tests as they are.
    heldout_info: dict = {"file": None, "checked": False, "holdout": None, "packs": {}, "drift": {}}
    part_maps: dict = {}
    if recipe_path is not None:
        doc, why = read_heldout(recipe_path)
        heldout_info["file"] = str(recipe_path / "data" / "heldout.json")
        if doc is None:
            heldout_info["why"] = why
            notes.append(f"the held-out set couldn't be checked against the training export ({why}): the packs' "
                         f"current tests were used as they are")
        else:
            heldout_info["checked"] = True
            heldout_info["holdout"] = doc.get("holdout") if isinstance(doc.get("holdout"), bool) else None
            if heldout_info["holdout"] is False:
                notes.append("WARNING: the training export (data/heldout.json) was made with holdout=False: examples "
                             "that overlap the tests were trained on, so closed-book accuracy on the packs isn't a "
                             "fair test and can't carry the verdict")
            for p in pack_objs:
                plan = heldout_parts(p, doc)
                if plan is None:
                    heldout_info["packs"][p.slug] = "not in the training export: its current tests were used as they are"
                    notes.append(f"{p.slug} wasn't in this recipe's training export (data/heldout.json): its current "
                                 f"tests were used as they are")
                    continue
                part_maps[p.slug], drift = plan["parts"], plan["drift"]
                heldout_info["packs"][p.slug] = "from the training export"
                notes.extend(plan["notes"])
                if plan["relabelled"]:
                    heldout_info.setdefault("relabelled", {})[p.slug] = plan["relabelled"]
                if drift:
                    heldout_info["drift"][p.slug] = drift
                    shown = "; ".join(f"{d['id']} ({d['why']})" for d in drift[:5])
                    notes.append(f"{p.slug}: {len(drift)} probe(s) changed since the training export and were left out "
                                 f"of the comparison (the pack section's `drift` scores them on their own): {shown}"
                                 + (f"; and {len(drift) - 5} more (heldout.drift)" if len(drift) > 5 else "")
                                 + ". Re-export and retrain, or rebuild the tests from the exported ones, to score "
                                   "them fairly")
    elif pack_objs:
        heldout_info["why"] = "no recipe_dir"
    if recipe_data is not None and pack_objs:
        diff = _packs_differ(recipe_data, pack_objs)
        if diff:
            heldout_info["packs_differ"] = diff
            notes.append(f"the packs evaluated differ from the ones recipe.json was made from: {diff}")

    gb = None
    godot_skip = None
    godot_reps: dict = {}           # the reports asked for now, by side
    if godot:
        try:
            gb = _load_godot_bench()
        except Exception as e:  # noqa: BLE001 - a missing or broken module only skips the Godot part
            godot_skip = f"godot_bench isn't available ({type(e).__name__}: {e})"
        # Find out now, before any request, whether there is a Godot to judge with (godot.godot_info, reached
        # through godot_bench's own import of it so a stand-in godot_bench is left alone).
        info_fn = getattr(getattr(gb, "gd", None), "godot_info", None)
        if godot_skip is None and callable(info_fn):
            try:
                info = info_fn(godot_bin) if godot_bin else info_fn()
            except Exception:  # noqa: BLE001 - run() will say what's wrong
                info = {"available": True}
            if isinstance(info, dict) and not info.get("available", True):
                godot_skip = f"no Godot to judge with: {info.get('error') or 'none found'}"
        known = getattr(gb, "CONDITIONS", None) if gb is not None else None
        if known is not None:
            unknown = [c for c in godot_conditions if c not in known]
            if unknown or not godot_conditions:
                raise ValueError(f"godot_conditions must be some of {tuple(known)}, not "
                                 f"{unknown or list(godot_conditions)}")
    else:
        godot_skip = "not asked for (godot=False)"

    cards: dict = {}            # pack slug → {"base": card, "adapter": card}
    pack_out: dict = {}
    skipped_packs: dict = {}
    for p in pack_objs:
        if not p.probes():
            skipped_packs[p.slug] = "it has no tests/probes.jsonl yet (build its tests first)"
    reg_items, reg_source = ([], None)
    reg_cards: dict = {}
    reg_skip = None
    if regression is False or regression is None:
        reg_skip = "turned off"
    else:
        reg_items, reg_source = _regression_items(pack_objs, regression, rep)
        if not reg_items:
            reg_skip = "no regression items"

    # What each side is asked, hashed (see the module docstring): the held-out set and the exact prompts per pack,
    # the regression set's, and the Godot suite's. Saved with a base report; checked against one.
    hashes = _plan_hashes(pack_objs, skipped_packs, part_maps, heldout_info, conditions, thinking, limit,
                          reg_items if reg_skip is None else None, gb if godot_skip is None else None,
                          dict(tasks=godot_tasks, n=int(godot_n), conditions=godot_conditions, packs=g_packs,
                               store=store, thinking=bool(thinking)))
    godot_saved = None              # the saved base report's Godot report (against_report)
    if saved_base is not None:
        settings_now = {"conditions": list(conditions), "limit": limit, "thinking": bool(thinking),
                        "godot": bool(godot), "godot_n": int(godot_n), "godot_conditions": list(godot_conditions),
                        "godot_tasks": list(godot_tasks) if godot_tasks else None,
                        "regression": reg_source if reg_skip is None else False,
                        "judge": ({"model": getattr(judge, "model", "")} if judge else None)}
        check = check_against(saved_base, hashes, settings_now, [p.slug for p in pack_objs if p.slug not in
                                                                  skipped_packs])
        if check["refuse"]:
            raise AdapterEvalError(f"can't compare with the saved base report {saved_base.get('id') or saved_path.stem}"
                                   f" ({saved_path}): " + "; ".join(check["refuse"]) + ". Ask with the same settings "
                                   "and pack versions as the report, or save a new base report against the stock "
                                   "model (save_base_report / --save-base-report) with the packs as they are now")
        notes.extend(check["notes"])
        for slug, card in (saved_base.get("cards") or {}).items():
            if any(p.slug == slug for p in pack_objs) and isinstance(card, dict):
                cards.setdefault(slug, {})["base"] = card
        for p in pack_objs:
            if p.slug not in skipped_packs and "base" not in (cards.get(p.slug) or {}):
                why = ((saved_base.get("packs") or {}).get(p.slug) or {}).get("skipped") or "no scorecard"
                skipped_packs[p.slug] = f"the saved base report has no scorecard for it ({why})"
        if reg_skip is None:
            if isinstance(saved_base.get("regression_card"), dict):
                reg_cards["base"] = saved_base["regression_card"]
            else:
                reg_skip = ("the saved base report has no regression scorecard ("
                            + str((saved_base.get("regression") or {}).get("skipped") or "it wasn't run") + ")")
        if godot_skip is None:
            if isinstance(saved_base.get("godot_report"), dict):
                godot_saved = saved_base["godot_report"]
            else:
                godot_skip = ("the saved base report has no Godot results ("
                              + str((saved_base.get("godot") or {}).get("skipped") or "it didn't run") + ")")

    switch = None
    lora_info: dict | None = None
    if toggle_lora:
        switch = LoraSwitch(base_t, root=lora_url, lora_id=lora_id)
        entry = switch.start()
        lora_info = {"server": switch.public_url(), "id": switch.lora_id, "path": entry.get("path"),
                     "original": [{k: a[k] for k in ("id", "scale", "path")} for a in switch.original],
                     "base_scale": 0.0, "adapter_scale": float(adapter_scale), "restored": None}
        others = [a for a in switch.original if a["id"] != switch.lora_id and a["scale"]]
        if others:
            notes.append("other adapters on the server stayed at their scales for both sides: "
                         + ", ".join(f"{a['id']} ({a.get('path')}) at {a['scale']:g}" for a in others))
        log(f"toggle mode: adapter {switch.lora_id} ({entry.get('path')}) on {switch.public_url()}, now at scale "
            f"{entry.get('scale')}")

    def run_side(side: str, target: ev.Target):
        nonlocal godot_skip
        for p in pack_objs:
            if p.slug in skipped_packs:
                continue
            log(f"{side}: scoring {p.slug}")
            try:
                card = ev.score(p, target, conditions=conditions, thinking=(bool(thinking),), judge=judge,
                                parallel=parallel, limit=limit, save=False,
                                base_card=(cards.get(p.slug) or {}).get("base") if side == "adapter" else None,
                                log=log)
            except ev.EvalError as e:
                skipped_packs[p.slug] = f"{side} side: {e}"
                _error(rep, f"{side}/{p.slug}", e)
                continue
            cards.setdefault(p.slug, {})[side] = card
        if reg_skip is None:
            log(f"{side}: regression set ({len(reg_items)} items)")
            try:
                reg_cards[side] = ev.score(_REGRESSION_PACK, target, conditions=("closed",),
                                           thinking=(bool(thinking),), judge=judge, parallel=parallel, limit=limit,
                                           save=False, probes=reg_items, log=log)
            except ev.EvalError as e:
                reg_cards[side] = {"error": f"{side} side: {e}"}
                _error(rep, f"{side}/regression", e)
        if gb is not None and godot_skip is None:
            log(f"{side}: Godot tasks")
            sub: dict = {}
            try:
                godot_reps[side] = gb.run(target, target.model, tasks=godot_tasks, n=int(godot_n),
                                          conditions=godot_conditions, packs=g_packs, store=store, godot=godot_bin,
                                          kind=target.kind, thinking=bool(thinking), parallel=parallel, report=sub,
                                          save=False, log=log)
            except Exception as e:  # noqa: BLE001 - GodotNotFound, nothing runnable, every request failed
                godot_skip = f"{side} side: {type(e).__name__}: {e}"
                if side == "adapter" and "base" in godot_reps:
                    godot_skip += " (the base side ran; its report is kept under godot_reports)"
                _error(rep, f"{side}/godot", e)
            for n_ in sub.get("notes") or []:
                notes.append(f"godot ({side}): {n_}")

    try:
        if mode != "against_report":
            if switch is not None:
                switch.set_scale(0.0)
            run_side("base", base_t)
        if mode != "base_report":
            if between_sides is not None:
                log("base side done; calling between_sides")
                between_sides()
            if switch is not None:
                switch.set_scale(float(adapter_scale))
            run_side("adapter", adapter_t)
    finally:
        if switch is not None:
            try:
                switch.restore()
                lora_info["restored"] = True
            except Exception as e:  # noqa: BLE001 - never hide the eval's own error; say so loudly instead
                lora_info["restored"] = False
                was = ", ".join("%s: %g" % (a["id"], a["scale"]) for a in switch.original)
                msg = (f"could not put the adapters on {switch.public_url()} back to their original scales "
                       f"({was}): {e}")
                logger.warning(msg)
                notes.append("WARNING: " + msg)
            lora_info["steps"] = switch.steps

    live = [t for t in (base_t, adapter_t) if t is not None]
    secrets = [s for t in live for s in t._secrets() if s and len(s) >= 4]
    prompt_cache = {"base": (ev.prompt_cache_record(base_t) if base_t is not None else
                             ((saved_base or {}).get("settings") or {}).get("prompt_cache"))}
    if adapter_t is not None:
        prompt_cache["adapter"] = ev.prompt_cache_record(adapter_t)
    notes.extend(_prompt_cache_notes(prompt_cache))
    if mode == "base_report":
        return _finish_base_report(
            started=started, t0=t0, base_spec=base_spec, base_t=base_t, pack_objs=pack_objs, g_packs=g_packs,
            conditions=conditions, limit=limit, thinking=thinking, parallel=parallel, judge=judge, godot=godot,
            godot_n=godot_n, godot_conditions=godot_conditions, godot_tasks=godot_tasks, reg_source=reg_source,
            reg_skip=reg_skip, reg_items=reg_items, reg_cards=reg_cards, cards=cards, skipped_packs=skipped_packs,
            godot_reps=godot_reps, godot_skip=godot_skip, hashes=hashes, heldout_info=heldout_info,
            private=private, notes=notes, rep=rep, prompt_cache=prompt_cache, recipe_path=recipe_path,
            out_dir=out_dir, secrets=secrets, save=save, log=log)

    # --- packs
    for p in pack_objs:
        if p.slug in skipped_packs:
            pack_out[p.slug] = {"skipped": skipped_packs[p.slug]}
            continue
        both = cards.get(p.slug) or {}
        if "base" not in both or "adapter" not in both:
            pack_out[p.slug] = {"skipped": skipped_packs.get(p.slug, "one side wasn't scored")}
            continue
        if saved_base is not None and both["base"].get("prompts_sha256") and both["adapter"].get("prompts_sha256") \
                and both["base"]["prompts_sha256"] != both["adapter"]["prompts_sha256"]:
            # checked before the run (check_against); the pack changed while this side was being asked
            pack_out[p.slug] = {"skipped": "the questions asked now differ from the saved base report's (the pack "
                                           "changed during the run?)"}
            continue
        sec = compare_pack(both["base"], both["adapter"], list(conditions), bool(thinking),
                           parts=part_maps.get(p.slug))
        sec["name"] = p.name
        sec["version"] = p.version
        for side in ("base", "adapter"):
            for n_ in both[side].get("notes") or []:
                notes.append(f"{p.slug} ({side}{', saved report' if side == 'base' and saved_base else ''}): {n_}")
        left = sum((sec[c] or {}).get("left_out", 0) for c in conditions) + sec["controls"].get("left_out", 0)
        if p.slug in heldout_info["drift"]:
            sec["drift_probes"] = heldout_info["drift"][p.slug]
        if left:
            notes.append(f"{p.slug}: {left} item(s) had no verdict on one side (a failed request or an answer "
                         f"nothing could settle) and were left out of the comparison")
        pack_out[p.slug] = sec

    # --- regression
    if reg_skip is not None:
        reg_out = {"skipped": reg_skip}
    elif any("error" in c for c in reg_cards.values()) or len(reg_cards) < 2:
        reg_out = {"skipped": "; ".join(c.get("error", "") for c in reg_cards.values() if "error" in c)
                   or "one side wasn't scored"}
    else:
        row = paired(reg_cards["base"], reg_cards["adapter"], "closed", thinking=bool(thinking))
        reg_out = {**row, "source": reg_source, "items": len(reg_items),
                   "skipped_items": {k: v for k, v in (reg_cards["base"].get("skipped") or {}).items() if v}}
        if row["left_out"]:
            notes.append(f"regression: {row['left_out']} item(s) had no verdict on one side and were left out")
        if reg_source == "built-in":
            notes.append("regression: no pack has tests/regression.jsonl, so the built-in set was used")

    # --- Godot
    g_base = godot_saved if saved_base is not None else godot_reps.get("base")
    g_adapter = godot_reps.get("adapter")
    if godot_skip is None and g_base is not None and g_adapter is not None and saved_base is not None:
        if g_base.get("godot_version") != g_adapter.get("godot_version"):
            godot_skip = (f"the saved base report was judged by Godot {g_base.get('godot_version')} and this run by "
                          f"Godot {g_adapter.get('godot_version')}: a different judge, so the pass rates aren't "
                          f"compared")
        elif g_base.get("prompts_sha256") and g_adapter.get("prompts_sha256") and \
                g_base["prompts_sha256"] != g_adapter["prompts_sha256"]:
            godot_skip = ("the Godot tasks asked now differ from the saved base report's (prompts_sha256): the "
                          "suite, the packs' facts or the settings changed")
        elif not (g_base.get("prompts_sha256") and g_adapter.get("prompts_sha256")):
            notes.append("godot: one of the two Godot reports keeps no prompts_sha256, so nothing confirmed that both "
                         "sides were asked the same tasks the same way")
    if godot_skip is None and gb is not None and g_base is not None and g_adapter is not None:
        godot_out = compare_godot(g_base, g_adapter)
        godot_out["godot_version"] = g_base.get("godot_version")
        godot_out["n"] = int(godot_n)
        godot_out["skipped_conditions"] = {s: (r.get("skipped") or {}).get("conditions") or []
                                           for s, r in (("base", g_base), ("adapter", g_adapter))}
        for c, row in godot_out["overall"].items():
            if row.get("unmeasured"):
                notes.append(f"godot {c}: not compared: {row['unmeasured']}")
            elif row.get("left_out"):
                notes.append(f"godot {c}: {row['left_out']} tr(y/ies) had no verdict on one side (a failed request, "
                             f"a Godot that couldn't judge) and were left out of the comparison"
                             + ("" if row.get("paired") else " (the reports keep no tries to pair; both sides "
                                                             "answered the same number)"))
            if row.get("seeds_differ"):
                notes.append(f"godot {c}: {row['seeds_differ']} paired tr(y/ies) were asked with different seeds on "
                             f"the two sides")
    else:
        godot_out = {"skipped": godot_skip or "it didn't run"}

    if not any(isinstance(v, dict) and "skipped" not in v for v in pack_out.values()) and "skipped" in godot_out:
        # Without a pack or Godot result nothing says whether the adapter helps: no verdict rather than a "don't
        # keep" that measured nothing (a server that was down, packs with no tests, Godot missing).
        why = "; ".join([f"{k}: {v['skipped']}" for k, v in pack_out.items()] + [f"godot: {godot_out['skipped']}"])
        raise AdapterEvalError(f"nothing could be measured, so there is no verdict: {why}")

    # Every answer the same on both sides means the adapter side wasn't the adapter, in any mode: a swap that
    # didn't happen, an adapter the server never applied, the same endpoint given twice.
    seen, same = _same_answers(cards, reg_cards)
    answer_check = {"answers_compared": seen, "answers_same": same}
    swap = answer_check if between_sides is not None and same_endpoint else None
    if seen and same == seen:
        if swap is not None:
            why = "did between_sides really swap the served model?"
        elif toggle_lora:
            why = (f"did the adapter take effect? (check that the server loaded it, GET /lora-adapters, and that "
                   f"scale {float(adapter_scale):g} changes its answers)")
        elif saved_base is not None:
            why = ("is the endpoint really serving your model now, and not the checkpoint the saved base report was "
                   "made against?")
        elif same_endpoint:
            why = "did the adapter take effect? base and adapter are the same endpoint and model"
        else:
            why = "did the adapter take effect? (is the adapter endpoint really serving the model with the adapter?)"
        notes.append(f"WARNING: all {seen} answers compared were the same on both sides: {why}")

    if saved_base is not None:
        base_public = {**(saved_base.get("base") or {}),
                       "saved_report": saved_base.get("id") or saved_path.stem, "saved_at": saved_base.get("at")}
    else:
        base_public = {**base_spec.public(), **({"lora_scale": 0.0} if toggle_lora else {})}
    result = {
        "format": FORMAT, "at": started, "duration_s": None, "mode": mode,
        "base": base_public,
        "adapter": ({**adapter_spec.public(), "lora_id": int(lora_id), "lora_scale": float(adapter_scale),
                     "lora_path": (lora_info or {}).get("path")} if toggle_lora else adapter_spec.public()),
        "settings": {"conditions": list(conditions), "limit": limit, "thinking": bool(thinking),
                     "parallel": parallel, "judge": ({"model": getattr(judge, "model", "")} if judge else None),
                     "godot": bool(godot), "godot_n": int(godot_n), "godot_conditions": list(godot_conditions),
                     "godot_tasks": list(godot_tasks) if godot_tasks else None,
                     "regression": reg_source if reg_skip is None else False,
                     "between_sides": between_sides is not None, **({"swap_check": swap} if swap else {}),
                     "answer_check": answer_check, "prompt_cache": prompt_cache,
                     "packs": [{"slug": p.slug, "version": p.version, "name": p.name} for p in pack_objs],
                     "godot_packs": ([{"slug": p.slug, "version": p.version} for p in g_packs] if godot else []),
                     "thresholds": {"promote_margin": PROMOTE_MARGIN, "locality_tolerance": LOCALITY_TOLERANCE,
                                    "retrieval_tolerance": RETRIEVAL_TOLERANCE, "godot_margin": GODOT_MARGIN,
                                    "godot_rules_tolerance": GODOT_RULES_TOLERANCE, "min_carry_n": MIN_CARRY_N,
                                    "min_carry_gain": MIN_CARRY_GAIN, "max_left_out": MAX_LEFT_OUT}},
        "hashes": hashes,
        "packs": pack_out, "regression": reg_out, "godot": godot_out, "heldout": heldout_info,
        "private": private, "notes": notes, "errors": list(rep["errors"]),
        "cards": {k: v for k, v in cards.items()}, "regression_cards": {k: v for k, v in reg_cards.items()
                                                                        if "error" not in v},
        "godot_reports": {}, "saved": None, "recipe": None,
    }
    if saved_base is not None:
        result["base_report"] = {"id": saved_base.get("id") or saved_path.stem, "path": str(saved_path),
                                 "at": saved_base.get("at"), "private": bool(saved_base.get("private"))}
        if godot_saved is not None:
            result["godot_reports"]["base"] = f"{saved_path} (godot_report)"
    if lora_info is not None:
        result["lora"] = lora_info
    result["verdict"] = verdict(result)
    for n_ in notes:
        if n_ not in rep["notes"]:
            rep["notes"].append(n_)
    result["duration_s"] = round(time.time() - t0, 2)
    result = ev._scrub(result, secrets)

    if save:
        _save(result, recipe_path, Path(out_dir).expanduser() if out_dir else None, godot_reps, secrets, log)
    log(("keep" if result["verdict"]["keep"] else "don't keep") + ": " + "; ".join(result["verdict"]["reasons"][1:3]))
    return result


# ---------------------------------------------------------------------------------------------------- saved base reports


def _plan_hashes(pack_objs, skipped_packs: dict, part_maps: dict, heldout_info: dict, conditions, thinking, limit,
                 reg_items, gb, godot_kw: dict) -> dict:
    """What the sides are asked, as hashes (nothing is asked to work them out): per pack {"version", "probes",
    "requests", "prompts" (evaluate.prompt_plan's prompts_sha256: the exact messages, retrieval blocks included),
    "heldout" (the tests themselves: each probe's group (taught, held_out, locality, abstain, regression, drift),
    family, expect/reject phrases, fact ids and aliases, plus the export's holdout flag)}; the regression set's
    {"items", "prompts", "heldout"} (None when it's off); the Godot suite's {"prompts" (godot_bench.plan's
    prompts_sha256), "conditions", "tasks"} (None when Godot isn't run or godot_bench has no plan())."""
    out: dict = {"packs": {}, "regression": None, "godot": None}
    holdout = heldout_info.get("holdout")
    for p in pack_objs:
        if p.slug in skipped_packs:
            continue
        try:
            plan = ev.prompt_plan(p, conditions=conditions, thinking=(bool(thinking),), limit=limit)
        except Exception as e:  # noqa: BLE001 - recorded; a check against it then refuses
            out["packs"][p.slug] = {"version": p.version, "error": f"{type(e).__name__}: {e}"}
            continue
        parts = part_maps.get(p.slug) or {}
        tests = sorted(({**g, "part": parts.get(g["id"]) or default_part(g)} for g in plan["grading"]),
                       key=lambda r: str(r["id"]))
        out["packs"][p.slug] = {"version": p.version, "probes": len(plan["probes"]),
                                "requests": len(plan["requests"]), "prompts": plan["prompts_sha256"],
                                "heldout": ev.digest({"tests": tests, "holdout": holdout})}
    if reg_items is not None:
        try:
            plan = ev.prompt_plan(_REGRESSION_PACK, conditions=("closed",), thinking=(bool(thinking),), limit=limit,
                                  probes=reg_items)
            out["regression"] = {"items": len(plan["probes"]), "prompts": plan["prompts_sha256"],
                                 "heldout": ev.digest(sorted(plan["grading"], key=lambda r: str(r["id"])))}
        except Exception as e:  # noqa: BLE001
            out["regression"] = {"error": f"{type(e).__name__}: {e}"}
    plan_fn = getattr(gb, "plan", None) if gb is not None else None
    if callable(plan_fn):
        try:
            g = plan_fn(**godot_kw)
            out["godot"] = {"prompts": g["prompts_sha256"], "conditions": list(g.get("conditions") or []),
                            "tasks": len(g.get("tasks") or [])}
        except Exception as e:  # noqa: BLE001 - run() fails the same way and Godot is then skipped
            out["godot"] = {"error": f"{type(e).__name__}: {e}"}
    return out


def check_against(saved: dict, hashes: dict, settings: dict, slugs: list[str]) -> dict:
    """Whether a run with `settings` and `hashes` (see _plan_hashes) asks what the saved base report `saved` asked,
    pack by pack: {"refuse": [reasons], "notes": [...]}. Refused: other conditions, thinking or limit; a pack the
    report has no scorecard for; a pack whose prompts (questions, retrieval blocks, token cap) or held-out set
    (groups, expect/reject phrases, the export's holdout flag) differ; with both on, a regression set or Godot
    tasks asked differently. Noted: packs the report covers that aren't evaluated now, another judge."""
    refuse: list[str] = []
    notes: list[str] = []
    ss = saved.get("settings") or {}
    sh = saved.get("hashes") or {}
    for key in ("conditions", "thinking", "limit"):
        if ss.get(key) != settings.get(key):
            refuse.append(f"{key}: the report was asked with {ss.get(key)!r}, this run with {settings.get(key)!r}")
    saved_cards = {k for k, v in (saved.get("cards") or {}).items() if isinstance(v, dict)}
    saved_versions = {e.get("slug"): e.get("version") for e in ss.get("packs") or [] if isinstance(e, dict)}
    for slug in slugs:
        if slug not in saved_cards:
            why = ((saved.get("packs") or {}).get(slug) or {}).get("skipped")
            refuse.append(f"{slug}: the report has no scorecard for it" + (f" ({why})" if why else "")
                          + (f"; it covers {', '.join(sorted(saved_cards))}" if saved_cards else ""))
            continue
        a, b = (sh.get("packs") or {}).get(slug) or {}, (hashes.get("packs") or {}).get(slug) or {}
        ver = (f" (the report was made from v{saved_versions.get(slug)}, the pack is v{b.get('version')} now)"
               if saved_versions.get(slug) is not None and saved_versions.get(slug) != b.get("version") else "")
        if not a.get("prompts") or not b.get("prompts"):
            refuse.append(f"{slug}: its prompts couldn't be checked ({a.get('error') or b.get('error') or 'no hash'})")
            continue
        if a.get("heldout") != b.get("heldout"):
            refuse.append(f"{slug}: the held-out set differs (which probes count as taught, held out, locality, "
                          f"abstain or drift, or what they expect){ver}")
        if a.get("prompts") != b.get("prompts"):
            refuse.append(f"{slug}: the prompts differ ({a.get('requests')} → {b.get('requests')} questions; a "
                          f"probe, a fact shown under retrieval or the question set changed){ver}")
    others = sorted(saved_cards - set(slugs))
    if others:
        notes.append(f"the saved base report also covers {', '.join(others)}, not evaluated now")
    if settings.get("regression") is not False and ss.get("regression") is not False and \
            isinstance(saved.get("regression_card"), dict):
        a, b = sh.get("regression") or {}, hashes.get("regression") or {}
        if a.get("prompts") != b.get("prompts") or a.get("heldout") != b.get("heldout"):
            refuse.append(f"the regression set differs ({ss.get('regression')} set of {a.get('items')} items in the "
                          f"report, {settings.get('regression')} set of {b.get('items')} now)")
    if settings.get("godot") and ss.get("godot") and isinstance(saved.get("godot_report"), dict):
        for key in ("godot_n", "godot_conditions", "godot_tasks"):
            if ss.get(key) != settings.get(key):
                refuse.append(f"{key}: the report ran Godot with {ss.get(key)!r}, this run with "
                              f"{settings.get(key)!r}")
        a, b = (sh.get("godot") or {}).get("prompts"), (hashes.get("godot") or {}).get("prompts")
        if a and b and a != b:
            refuse.append("the Godot tasks would be asked differently (the suite, the packs' facts shown under "
                          "retrieval, the rules or the seeds changed)")
    jb, jn = (ss.get("judge") or {}).get("model"), (settings.get("judge") or {}).get("model")
    if jb != jn:
        notes.append(f"the saved base side was judged by {jb or 'no judge'}, this side by {jn or 'no judge'}: "
                     f"answers strings couldn't settle may be marked differently")
    return {"refuse": refuse, "notes": notes}


def _prompt_cache_notes(pc: dict) -> list[str]:
    """Notes on the prompt cache of each side ({side: evaluate.prompt_cache_record or None})."""
    out = []
    recs = {side: rec for side, rec in pc.items() if isinstance(rec, dict)}
    off = [side for side, rec in recs.items() if rec.get("state") == "off"]
    if off:
        out.append(f"prompt cache off on the {' and '.join(off)} side{'s' if len(off) > 1 else ''} (\"cache_prompt\": "
                   f"false): the answers don't depend on what the server cached from earlier requests")
    for side, rec in recs.items():
        if rec.get("refused"):
            out.append(f"WARNING: the {side} side's server refused \"cache_prompt\" (HTTP 400: {rec['refused']}), so "
                       f"its own prompt-cache setting applied")
    states = {rec.get("state") for rec in recs.values()}
    if len(recs) > 1 and len(states) > 1:
        out.append("WARNING: the prompt cache differed between the sides (" + ", ".join(
            f"{side}: {rec.get('state')}" for side, rec in recs.items()) + "): on a hybrid model (Qwen4) a cached "
            "prompt can change greedy output, so part of the difference may be the cache")
    return out


def _finish_base_report(*, started, t0, base_spec, base_t, pack_objs, g_packs, conditions, limit, thinking, parallel,
                        judge, godot, godot_n, godot_conditions, godot_tasks, reg_source, reg_skip, reg_items,
                        reg_cards, cards, skipped_packs, godot_reps, godot_skip, hashes, heldout_info, private, notes,
                        rep, prompt_cache, recipe_path, out_dir, secrets, save, log) -> dict:
    """The base report from one side's results (see evaluate_adapter(save_base_report=True)), saved unless not."""
    packs_out: dict = {}
    for p in pack_objs:
        card = (cards.get(p.slug) or {}).get("base")
        if p.slug in skipped_packs or card is None:
            packs_out[p.slug] = {"skipped": skipped_packs.get(p.slug, "it wasn't scored")}
            continue
        packs_out[p.slug] = {"name": p.name, "version": p.version, "probes": (card.get("probes") or {}).get("scored"),
                             "conditions": {k: {kk: v.get(kk) for kk in ("n", "correct", "accuracy", "errors")}
                                            for k, v in (card.get("conditions") or {}).items()}}
        for n_ in card.get("notes") or []:
            notes.append(f"{p.slug}: {n_}")
    reg_card = reg_cards.get("base")
    if reg_skip is not None:
        reg_out = {"skipped": reg_skip}
    elif not isinstance(reg_card, dict) or "error" in reg_card:
        reg_out = {"skipped": (reg_card or {}).get("error") or "it wasn't scored"}
        reg_card = None
    else:
        closed = (reg_card.get("conditions") or {}).get(ev.condition_key("closed", bool(thinking))) or {}
        reg_out = {"source": reg_source, "items": len(reg_items), "n": closed.get("n"),
                   "accuracy": closed.get("accuracy")}
    g_rep = godot_reps.get("base")
    if godot_skip is None and isinstance(g_rep, dict):
        godot_out = {"godot_version": g_rep.get("godot_version"), "overall": g_rep.get("overall"),
                     "conditions": g_rep.get("conditions"), "prompts_sha256": g_rep.get("prompts_sha256")}
    else:
        godot_out = {"skipped": godot_skip or "it didn't run"}
        g_rep = None
    if not any("skipped" not in v for v in packs_out.values()) and g_rep is None:
        why = "; ".join([f"{k}: {v['skipped']}" for k, v in packs_out.items()] + [f"godot: {godot_out['skipped']}"])
        raise AdapterEvalError(f"nothing could be measured, so no base report was saved: {why}")
    result = {
        "format": BASE_FORMAT, "id": None, "at": started, "duration_s": None, "mode": "base_report",
        "base": base_spec.public(),
        "settings": {"conditions": list(conditions), "limit": limit, "thinking": bool(thinking), "parallel": parallel,
                     "judge": ({"model": getattr(judge, "model", "")} if judge else None), "godot": bool(godot),
                     "godot_n": int(godot_n), "godot_conditions": list(godot_conditions),
                     "godot_tasks": list(godot_tasks) if godot_tasks else None,
                     "regression": reg_source if reg_skip is None else False, "prompt_cache": prompt_cache["base"],
                     "packs": [{"slug": p.slug, "version": p.version, "name": p.name} for p in pack_objs],
                     "godot_packs": ([{"slug": p.slug, "version": p.version} for p in g_packs] if godot else []),
                     "recipe_dir": str(recipe_path) if recipe_path is not None else None},
        "hashes": hashes, "packs": packs_out, "regression": reg_out, "godot": godot_out, "heldout": heldout_info,
        "private": private, "notes": notes, "errors": list(rep["errors"]),
        "cards": {k: v["base"] for k, v in cards.items() if isinstance(v, dict) and "base" in v},
        "regression_card": reg_card, "godot_report": g_rep, "saved": None, "recipe": None,
    }
    if private:
        result["privacy"] = PRIVATE_NOTE
    for n_ in notes:
        if n_ not in rep["notes"]:
            rep["notes"].append(n_)
    result["duration_s"] = round(time.time() - t0, 2)
    result = ev._scrub(result, secrets)
    if save:
        _save_base(result, recipe_path, Path(out_dir).expanduser() if out_dir else None, log)
    log(f"base report for {result['base'].get('model') or 'the model'}"
        + (f" saved as {result['id']}" if result.get("id") else " (not saved)"))
    return result


def _save_base(result: dict, recipe_path: Path | None, out_dir: Path | None, log):
    """Write a base report: beside recipe.json as base-<UTC time>.json (and an entry in its history), else in
    out_dir or <periscope data>/lora-evals/ as <model>-base-<UTC time>.json. Its id is the file name without .json."""
    if recipe_path is not None:
        folder, stem = recipe_path, f"base-{_stamp()}"
    else:
        folder = out_dir or evals_dir()
        stem = f"{slugify(result['base'].get('model') or 'model')}-base-{_stamp()}"
    folder.mkdir(parents=True, exist_ok=True)
    with _locked(folder / ".adapter-eval.lock"):
        stem = _free(folder, stem)
        path = folder / f"{stem}.json"
        result["id"], result["saved"] = stem, str(path)
        if recipe_path is not None:
            result["recipe"] = {"dir": str(recipe_path), "updated": False}
        _atomic_write(path, json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    log(f"saved {path}")
    if recipe_path is not None:
        entry = {"at": result.get("at"), "what": "base-report", "format": result.get("format"), "report": path.name,
                 "id": stem, "base": (result.get("base") or {}).get("model"),
                 "packs": [{"slug": e.get("slug"), "version": e.get("version")}
                           for e in (result.get("settings") or {}).get("packs") or []],
                 "private": bool(result.get("private"))}
        if result.get("private"):
            entry["privacy"] = PRIVATE_NOTE
        try:
            append_history(recipe_path, entry)
            result["recipe"]["updated"] = True
        except Exception as e:  # noqa: BLE001 - the report is saved; say the history couldn't be written
            result["recipe"]["why"] = str(e)
            result["notes"].append(f"recipe.json's history couldn't be updated: {e}")
        _atomic_write(path, json.dumps(result, indent=1, ensure_ascii=False) + "\n")


def _base_report_files(folder: Path) -> list[Path]:
    """Files in `folder` named like base reports, newest first (by modification time)."""
    try:
        files = [p for p in folder.glob("*base-*.json") if p.is_file() and ".godot-" not in p.name]
    except OSError:
        return []
    return sorted(files, key=lambda p: (p.stat().st_mtime, p.name), reverse=True)


def _read_base(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise AdapterEvalError(f"{path} can't be read as JSON: {e}") from None
    if not isinstance(data, dict) or data.get("format") != BASE_FORMAT:
        what = data.get("format") if isinstance(data, dict) else type(data).__name__
        raise AdapterEvalError(f"{path} isn't a base report (format {what!r}, not {BASE_FORMAT!r}): save one with "
                               f"save_base_report=True (--save-base-report)")
    return data


def load_base_report(ref, recipe_dir=None, out_dir=None) -> tuple[dict, Path]:
    """A saved base report and its path, from `ref`: a path to it, its id (the file name without .json, looked for
    in `recipe_dir`, then `out_dir`, then <periscope data>/lora-evals/), "latest" (the newest base report in the
    first of those folders that has one), or a report dict already loaded (its "saved" path is used). Raises
    AdapterEvalError when there is none or it isn't a base report."""
    if isinstance(ref, dict):
        if ref.get("format") != BASE_FORMAT:
            raise AdapterEvalError(f"not a base report (format {ref.get('format')!r}, not {BASE_FORMAT!r})")
        return ref, Path(str(ref.get("saved") or ref.get("id") or "base-report"))
    text = str(ref or "").strip()
    if not text:
        raise AdapterEvalError("against_report is empty: give a base report's path or id, or \"latest\"")
    folders = [Path(f).expanduser() for f in (recipe_dir, out_dir) if f] + [evals_dir()]
    direct = Path(text).expanduser()
    if direct.is_file():
        return _read_base(direct), direct.resolve()
    if text == "latest":
        for folder in folders:
            for path in _base_report_files(folder):
                try:
                    return _read_base(path), path.resolve()
                except AdapterEvalError:
                    continue
        raise AdapterEvalError("no saved base report in " + ", ".join(str(f) for f in folders) + ": save one first "
                               "(save_base_report=True / --save-base-report) while the stock model is served")
    name = text[:-5] if text.endswith(".json") else text
    for folder in folders:
        path = folder / f"{name}.json"
        if path.is_file():
            return _read_base(path), path.resolve()
    raise AdapterEvalError(f"no base report {text!r} in " + ", ".join(str(f) for f in folders)
                           + " (give its path, its id or \"latest\")")


def _save(result: dict, recipe_path: Path | None, out_dir: Path | None, godot_reps: dict, secrets: list[str], log):
    if recipe_path is not None:
        folder = recipe_path
        stem = f"eval-{_stamp()}"
    else:
        folder = out_dir or evals_dir()
        model = result["adapter"].get("model") or result["base"].get("model") or "model"
        lora = f"-lora{result['adapter'].get('lora_id')}" if result["mode"] == "toggle_lora" else ""
        stem = f"{slugify(model)}{lora}-{_stamp()}"
    folder.mkdir(parents=True, exist_ok=True)
    with _locked(folder / ".adapter-eval.lock"):
        stem = _free(folder, stem)
        for side, grep in godot_reps.items():
            gpath = folder / f"{stem}.godot-{side}.json"
            extra = {"saved": str(gpath), "private": bool(result.get("private"))}
            if result.get("private"):
                extra["privacy"] = PRIVATE_NOTE
            grep = ev._scrub(dict(grep, **extra), secrets)
            _atomic_write(gpath, json.dumps(grep, indent=1, ensure_ascii=False) + "\n")
            result["godot_reports"][side] = str(gpath)
        path = folder / f"{stem}.json"
        result["saved"] = str(path)
        if recipe_path is not None:
            result["recipe"] = {"dir": str(recipe_path), "updated": False}
        _atomic_write(path, json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    log(f"saved {path}")
    if recipe_path is not None:
        try:
            append_history(recipe_path, history_entry(result))
            result["recipe"]["updated"] = True
        except Exception as e:  # noqa: BLE001 - the report is saved; say the history couldn't be written
            result["recipe"]["why"] = str(e)
            result["notes"].append(f"recipe.json's history couldn't be updated: {e}")
            logger.warning("recipe.json's history couldn't be updated: %s", e)
        _atomic_write(path, json.dumps(result, indent=1, ensure_ascii=False) + "\n")


def base_summary_text(rep: dict) -> str:
    """A few lines about a saved base report (what the CLI prints after --save-base-report)."""
    b = rep.get("base") or {}
    lines = [f"base report for {b.get('model') or 'model'} at {b.get('base_url')}"
             + (f": {rep['id']}" if rep.get("id") else " (not saved)")]
    for key, sec in (rep.get("packs") or {}).items():
        if "skipped" in sec:
            lines.append(f"  {key}: not scored ({sec['skipped']})")
            continue
        lines.append(f"  {key} v{sec.get('version')}: " + ", ".join(
            f"{c} {_pct(r.get('accuracy'))} (n={r.get('n')})" for c, r in (sec.get("conditions") or {}).items()))
    reg = rep.get("regression") or {}
    lines.append("  regression: " + (f"not scored ({reg['skipped']})" if "skipped" in reg else
                                     f"{_pct(reg.get('accuracy'))} (n={reg.get('n')}, {reg.get('source')} set)"))
    g = rep.get("godot") or {}
    lines.append("  godot: " + (f"not run ({g['skipped']})" if "skipped" in g else ", ".join(
        f"{c} {_pct(r)}" for c, r in (g.get("overall") or {}).items())))
    pc = (rep.get("settings") or {}).get("prompt_cache") or {}
    if pc:
        lines.append(f"  prompt cache: {pc.get('state')}" + (" (cache_prompt: false)" if pc.get("state") == "off"
                                                             else ""))
    if rep.get("private"):
        lines.append("  private: this report holds answers about personal-copy material; keep it to yourself")
    if rep.get("saved"):
        lines.append(f"  saved: {rep['saved']}")
        lines.append(f"  next: serve your model, then run the same command with --against-report {rep.get('id')} "
                     f"in place of --save-base-report")
    return "\n".join(lines)


def history_entry(result: dict) -> dict:
    """The short record appended to recipe.json's "history" for one evaluation: when, which report, the two models,
    the packs evaluated (slug and version), whether it is private, the verdict and its main numbers; plus, when they
    apply, between_sides, how the packs differ from the recipe's, holdout=False and how many probes drifted."""
    checks = (result.get("verdict") or {}).get("checks") or {}

    def nums(name):
        c = checks.get(name) or {}
        return {k: c.get(k) for k in ("base", "adapter", "delta", "n") if k in c} or None

    saved = result.get("saved")
    settings = result.get("settings") or {}
    packs = [{"slug": e.get("slug"), "version": e.get("version")} for e in settings.get("packs") or []
             if isinstance(e, dict)]
    if not packs:          # a result made before settings listed the packs: from the pack sections
        packs = [{"slug": k, "version": v.get("version")} for k, v in (result.get("packs") or {}).items()
                 if isinstance(v, dict)]
    held = result.get("heldout") or {}
    entry = {"at": result.get("at"), "what": "eval", "format": result.get("format"), "mode": result.get("mode"),
             "report": Path(saved).name if saved else None,
             "base": (result.get("base") or {}).get("model"), "adapter": (result.get("adapter") or {}).get("model"),
             "packs": packs, "private": bool(result.get("private")),
             "keep": bool((result.get("verdict") or {}).get("keep")),
             "closed": nums("closed"), "controls": nums("controls"), "retrieval": nums("retrieval"),
             "regression": nums("regression"), "godot_closed": nums("godot_closed"),
             "godot_rules": nums("godot_rules"), "reasons": list((result.get("verdict") or {}).get("reasons") or [])}
    if settings.get("between_sides"):
        entry["between_sides"] = True
    if result.get("base_report"):
        entry["against"] = (result.get("base_report") or {}).get("id")
    if held.get("packs_differ"):
        entry["packs_differ"] = held["packs_differ"]
    if held.get("holdout") is False:
        entry["holdout"] = False
    drift = sum(len(v) for v in (held.get("drift") or {}).values())
    if drift:
        entry["drift"] = drift
    if result.get("private"):
        entry["privacy"] = PRIVATE_NOTE
    return entry


def append_history(recipe_dir, entry: dict) -> dict:
    """Append `entry` to recipe.json's "history" list (made if missing) under a lock; returns the new recipe."""
    recipe_dir = Path(recipe_dir).expanduser()
    with _locked(recipe_dir / ".recipe.lock"):
        data = _read_recipe(recipe_dir)
        data.setdefault("history", []).append(entry)
        _atomic_write(recipe_dir / "recipe.json", json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    return data


# ---------------------------------------------------------------------------------------------------- CLI / HTTP glue


def _flag(v, name: str) -> bool | None:
    """A yes/no request field: True/False, or "on"/"off", "true"/"false", "yes"/"no", "1"/"0"; None when missing."""
    if v is None or v == "":
        return None
    if isinstance(v, bool):
        return v
    text = str(v).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be on or off (true/false), not {v!r}")


def _extra_body(v) -> dict:
    """extra_body from a request: a dict, or a JSON object as text."""
    if v in (None, ""):
        return {}
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except json.JSONDecodeError as e:
            raise ValueError(f"extra_body isn't JSON: {e}") from None
    if not isinstance(v, dict):
        raise ValueError("extra_body must be a JSON object of request fields, e.g. {\"top_k\": 1}")
    return v


# Settings a run against a saved base report takes from that report when the request doesn't give them.
_FROM_SAVED = {"packs": None, "conditions": "conditions", "limit": "limit", "thinking": "thinking",
               "godot": "godot", "n": "godot_n", "godot_conditions": "godot_conditions", "godot_tasks": "godot_tasks",
               "regression": "regression", "recipe_dir": "recipe_dir"}


def from_request(d: dict, store=None, log=None, report=None) -> dict:
    """Run evaluate_adapter from the `lora eval` CLI arguments or the POST /lora/eval body: {url, model,
    adapter_url, adapter_model, toggle_lora, packs, godot, n} plus, optionally, kind, adapter_kind, api_key_env,
    adapter_api_key_env, conditions, godot_conditions, godot_tasks, limit, lora_id, lora_url, recipe_dir, thinking,
    regression, out_dir, cache_prompt (on/off, both sides), extra_body (a dict or JSON text, both sides),
    save_base_report and against_report. A field that is missing takes evaluate_adapter's default (godot: True,
    n: 3).

    - save_base_report: score url/model alone and save it as a base report (returns the base report).
    - against_report (a path, an id or "latest"): url/model are the one endpoint serving your model now, compared
      with that saved base report; adapter_url, adapter_model and toggle_lora don't apply. Settings the request
      leaves out (packs, conditions, limit, thinking, godot, n, godot_conditions, godot_tasks, regression,
      recipe_dir) are taken from the report, so a bare `--against-report latest` asks exactly what it asked."""
    d = dict(d or {})
    if not d.get("url"):
        raise ValueError("url is required (the base model's OpenAI-compatible base URL, ending in /v1)")
    cache_prompt = _flag(d.get("cache_prompt"), "cache_prompt")
    extra = _extra_body(d.get("extra_body"))
    save_base = bool(_flag(d.get("save_base_report"), "save_base_report"))
    against = d.get("against_report") or None
    if save_base and against:
        raise ValueError("give save_base_report or against_report, not both")
    if (save_base or against) and (d.get("toggle_lora") or d.get("adapter_url") or d.get("adapter_model")):
        raise ValueError(("save_base_report scores url/model alone" if save_base else
                          "with against_report, url/model are the one endpoint serving your model now")
                         + ": adapter_url, adapter_model and toggle_lora don't apply")
    if against:
        _saved, saved_path = load_base_report(against, recipe_dir=d.get("recipe_dir"), out_dir=d.get("out_dir"))
        ss = _saved.get("settings") or {}
        for key, skey in _FROM_SAVED.items():
            if d.get(key) in (None, ""):
                if key == "packs":
                    d[key] = [e.get("slug") for e in ss.get("packs") or [] if isinstance(e, dict) and e.get("slug")]
                elif key == "regression":
                    d[key] = ss.get("regression") is not False
                elif ss.get(skey) is not None:
                    d[key] = ss[skey]
        against = str(saved_path)
    spec = dict(url=str(d["url"]), model=str(d.get("model") or ""),
                kind=str(d.get("kind") or ("llama-server" if d.get("toggle_lora") else "openai")),
                api_key_env=str(d.get("api_key_env") or ""), cache_prompt=cache_prompt, extra_body=extra)
    base, adapter = TargetSpec(**spec), None
    if against:
        base, adapter = None, TargetSpec(**spec)
    elif not d.get("toggle_lora") and not save_base:
        if not d.get("adapter_url") and not d.get("adapter_model"):
            raise ValueError("give adapter_url/adapter_model (a second endpoint), toggle_lora, save_base_report or "
                             "against_report")
        adapter = TargetSpec(url=str(d.get("adapter_url") or d["url"]),
                             model=str(d.get("adapter_model") or d.get("model") or ""),
                             kind=str(d.get("adapter_kind") or d.get("kind") or "openai"),
                             api_key_env=str(d.get("adapter_api_key_env") or d.get("api_key_env") or ""),
                             cache_prompt=cache_prompt, extra_body=extra)
    kw: dict = {}
    for key in ("conditions", "godot_conditions", "godot_tasks", "limit", "lora_id", "lora_url", "recipe_dir",
                "thinking", "out_dir"):
        if d.get(key) not in (None, ""):
            kw[key] = d[key]
    if isinstance(kw.get("godot_tasks"), str):
        kw["godot_tasks"] = [t.strip() for t in kw["godot_tasks"].split(",") if t.strip()]
    if "limit" in kw:
        kw["limit"] = int(kw["limit"])
    if "lora_id" in kw:
        kw["lora_id"] = int(kw["lora_id"])
    if "thinking" in kw:
        kw["thinking"] = bool(_flag(kw["thinking"], "thinking"))
    if d.get("godot") is not None:
        kw["godot"] = bool(_flag(d["godot"], "godot"))
    if d.get("regression") is not None:
        kw["regression"] = bool(_flag(d["regression"], "regression"))
    if d.get("n") not in (None, ""):
        kw["godot_n"] = int(d["n"])
    return evaluate_adapter(d.get("packs") or [], base, adapter, toggle_lora=bool(d.get("toggle_lora")),
                            save_base_report=save_base, against_report=against, store=store, log=log, report=report,
                            **kw)


def build_parser():
    """The argument parser of `python -m periscope.packs.adapter_eval` (the same options `lora eval` takes)."""
    import argparse
    ap = argparse.ArgumentParser(
        prog="python -m periscope.packs.adapter_eval",
        description="Base model against model+adapter on the packs' held-out tests and Godot tasks, with a KEEP / "
                    "DON'T KEEP verdict. Modes: two endpoints (--adapter-url/--adapter-model), one llama-server "
                    "with the adapter loaded (--toggle-lora), or one endpoint at a time: --save-base-report while "
                    "the stock model is served, then --against-report ID|PATH|latest while your model is.")
    ap.add_argument("--url", required=True, help="the OpenAI-compatible base URL (…/v1): the base model, or with "
                                                 "--against-report the endpoint serving your model now")
    ap.add_argument("--model", default="", help="the model name to ask at --url")
    ap.add_argument("--kind", choices=ev.KINDS, help="what serves --url (default openai; llama-server with "
                                                     "--toggle-lora)")
    ap.add_argument("--api-key-env", default="", metavar="VAR", help="environment variable holding --url's key")
    ap.add_argument("--adapter-url", help="a second endpoint serving the model with the adapter")
    ap.add_argument("--adapter-model", help="the model name at --adapter-url (default --model)")
    ap.add_argument("--adapter-kind", choices=ev.KINDS, help="what serves --adapter-url (default --kind)")
    ap.add_argument("--adapter-api-key-env", metavar="VAR", help="environment variable holding the adapter "
                                                                 "endpoint's key (default --api-key-env)")
    ap.add_argument("--toggle-lora", action="store_true", help="one llama-server started with --lora: switch the "
                                                               "adapter off for the base side, on for the other")
    ap.add_argument("--lora-id", type=int, help="the adapter's id on the llama-server (default 0)")
    ap.add_argument("--lora-url", help="the llama-server root, when it isn't --url without /v1")
    ap.add_argument("--save-base-report", action="store_true",
                    help="score --url alone and save it as a base report to compare against later")
    ap.add_argument("--against-report", metavar="ID|PATH|latest",
                    help="compare --url with a saved base report (refused when its held-out set or prompts differ)")
    ap.add_argument("--packs", help="pack keys, comma-separated (default with --against-report: the report's)")
    ap.add_argument("--recipe-dir", help="the recipe folder: held-out set from data/heldout.json, report saved "
                                         "beside recipe.json")
    ap.add_argument("--out-dir", help="where reports go without --recipe-dir (default <periscope data>/lora-evals)")
    ap.add_argument("--conditions", help="closed,retrieval (default both)")
    ap.add_argument("--limit", type=int, help="at most this many probes per pack")
    ap.add_argument("--thinking", action="store_true", default=None, help="ask with thinking on")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--godot", dest="godot", action="store_true", default=None, help="run the Godot tasks (default)")
    g.add_argument("--no-godot", dest="godot", action="store_false", help="skip the Godot tasks")
    ap.add_argument("--n", type=int, help="tries per Godot task (default 3)")
    ap.add_argument("--godot-conditions", help="closed,rules (default)")
    ap.add_argument("--godot-tasks", help="task ids, comma-separated (default: the whole suite)")
    ap.add_argument("--no-regression", dest="regression", action="store_false", default=None,
                    help="skip the regression set")
    ap.add_argument("--cache-prompt", choices=("on", "off"),
                    help="send \"cache_prompt\" with that value to every endpoint (default: off for llama-server, "
                         "not sent to other kinds)")
    ap.add_argument("--extra-body", metavar="JSON", help="more request fields for every endpoint, as a JSON object")
    ap.add_argument("--json", action="store_true", help="print the whole report as JSON")
    return ap


def main(argv: list[str] | None = None) -> int:
    """`python -m periscope.packs.adapter_eval ...`: run from_request with the command-line options and print the
    summary (or the report as JSON). Exit 0 when the evaluation ran (whatever the verdict), 2 for bad arguments, 1
    when it couldn't run."""
    import sys
    args = build_parser().parse_args(argv)
    d = {k: v for k, v in vars(args).items() if v is not None and k != "json"}
    if d.get("packs"):
        d["packs"] = [p.strip() for p in d["packs"].split(",") if p.strip()]
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    try:
        result = from_request(d, log=lambda line: print(line, file=sys.stderr, flush=True))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except (AdapterEvalError, ev.EvalError, KeyError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=1, ensure_ascii=False) if args.json else summary_text(result))
    return 0


def summary_text(result: dict) -> str:
    """A few lines a person can read at a glance (what the CLI prints)."""
    if result.get("format") == BASE_FORMAT:
        return base_summary_text(result)
    b, a = result.get("base") or {}, result.get("adapter") or {}
    if result.get("mode") == "toggle_lora":
        head = (f"{b.get('model') or 'model'} at {b.get('base_url')}: LoRA {a.get('lora_id')} "
                f"({a.get('lora_path')}) off vs at scale {a.get('lora_scale'):g}")
    elif result.get("mode") == "against_report":
        head = (f"{a.get('model')} ({a.get('base_url')}) vs the saved base report {b.get('saved_report')} "
                f"({b.get('model')} at {b.get('base_url')}, {b.get('saved_at')})")
    else:
        head = f"{b.get('model')} ({b.get('base_url')}) vs {a.get('model')} ({a.get('base_url')})"
    v = result.get("verdict") or {}
    lines = [head, ("KEEP" if v.get("keep") else "DON'T KEEP") + ":"]
    lines += [f"  - {r}" for r in (v.get("reasons") or [])[1:]]
    for key, sec in (result.get("packs") or {}).items():
        if "skipped" in sec:
            lines.append(f"  {key}: not scored ({sec['skipped']})")
            continue
        bits = []
        for cond in ("closed", "retrieval", "controls"):
            row = sec.get(cond)
            if row and row.get("n"):
                bits.append(f"{cond} {_pct(row['base'])} → {_pct(row['adapter'])} (n={row['n']})")
        if sec.get("drift_probes"):
            bits.append(f"{len(sec['drift_probes'])} probe(s) changed since the training export, left out")
        lines.append(f"  {key}: " + (", ".join(bits) or "nothing compared"))
    g = result.get("godot") or {}
    if "skipped" not in g:
        lines.append("  godot: " + ", ".join(
            f"{c} not compared ({r['unmeasured']})" if r.get("unmeasured") else
            f"{c} {_pct(r['base'])} → {_pct(r['adapter'])}" + (f" ({r['base_passed']} → {r['adapter_passed']})"
                                                             if r.get("base_passed") else "")
            for c, r in (g.get("overall") or {}).items()))
    if (result.get("settings") or {}).get("between_sides"):
        lines.append("  note: between_sides swapped the served model between the sides (not verified here); against "
                     "a stock checkpoint the delta is adapter + requantization")
    pc = (result.get("settings") or {}).get("prompt_cache") or {}
    if any(isinstance(r, dict) for r in pc.values()):
        lines.append("  prompt cache: " + ", ".join(f"{side} {r.get('state')}" for side, r in pc.items()
                                                    if isinstance(r, dict))
                     + (" (cache_prompt: false)" if any(isinstance(r, dict) and r.get("state") == "off"
                                                        for r in pc.values()) else ""))
    if (result.get("heldout") or {}).get("holdout") is False:
        lines.append("  WARNING: the training export kept examples that overlap the tests (holdout=False)")
    lora = result.get("lora")
    if lora and lora.get("restored") is False:
        lines.append("  WARNING: the adapter scales on the server were NOT restored; see notes")
    if result.get("private"):
        lines.append("  private: this report holds answers about personal-copy material; keep it to yourself")
    if result.get("saved"):
        lines.append(f"  saved: {result['saved']}")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
