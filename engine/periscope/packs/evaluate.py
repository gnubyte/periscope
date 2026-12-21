"""Test a model against a pack: ask every probe closed-book and with retrieval, mark each answer, and keep the result
as a scorecard (docs/knowledge-packs.md ▸ Scorecards).

    from periscope.packs import PackStore, Teacher
    from periscope.packs.evaluate import Target, score, summarize, compare

    pack = PackStore().get("godot-4")
    spark = Target(base_url="http://spark.local:8080/v1", model="qwen4-35b-a3b", kind="llama-server")
    card = score(pack, spark, judge=Teacher.vision("claude-opus-5-5"))
    print(summarize(card))

    later = score(pack, compiled_spark, base_card=card)     # the same pack against a compiled model
    print(compare(card, later)["negative_flips"])           # probes it used to get right and now gets wrong

The two conditions:

- `closed`: the question alone. What the model knows by itself — the number a compile is meant to raise.
- `retrieval`: the same question with `facts_block(...)` (the pack's best-matching facts) as a system message. The
  cheap baseline that needs no training; a compiled model is only worth having where it gets close to this.

How an answer is marked (`grade`, plus the rules in `score`):

- Fact probes: right when the answer contains an `expect` phrase (or an alias of the fact's subject, when the probe
  asks for the subject; see `alias_phrases`) and no `reject` phrase, after `normalize` and on word boundaries (see
  `match`). Symbols that are part of a name count: "@export" is not "export", "C#" is not "C++".
- `abstain` probes: right when the answer is a plain "I don't know" (`ABSTAIN_PHRASES`, or the probe's `expect`
  phrases) and names no `reject` phrase. A refusal that goes on to say more is inconclusive, so a made-up answer
  can't hide behind "I'm not sure, but…" (see `grade`).
- `locality` probes with no `expect`: right when the answer is (normalised) the same as the reference answer — the
  base model's closed-book answer from `base_card` if given, else this run's closed-book answer (so closed-book
  locality is trivially right without a `base_card`; retrieval locality still checks the facts block didn't change
  an unrelated answer).
- Where strings can't settle it (no phrase found but the answer isn't a plain refusal; both an expect and a reject
  phrase found; a locality answer that differs; an abstention that says more) the item is "inconclusive": a `judge`
  (a Teacher) is asked in batches and the item marked `judged`. With no judge (or no verdict from it) the string
  rules' fallback stands and the item stays marked `inconclusive`: wrong, except an abstention that says more but
  doesn't hedge (right), and an open-ended locality prompt ("Write a haiku…") worded differently from its reference,
  which is left out of accuracy (`correct` None, counted as `unsettled`) because wording alone can't say it broke.

Requests that fail are kept as items with `error` and `correct: None` and left out of accuracy (counted as
`errors`); if every request fails, `score` raises EvalError and saves nothing. API keys and passwords never go in a
scorecard.
"""
from __future__ import annotations

import base64
import functools
import hashlib
import http.client
import json
import logging
import math
import os
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .pack import new_id, now_iso
from .retrieval import FactIndex, format_facts, top_facts
from .teacher import strip_thinking

logger = logging.getLogger(__name__)

KINDS = ("openai", "llama-server", "tensorfold")
THINKING_PARAMS = ("chat_template_kwargs", "reasoning_effort", None)
CONDITIONS = ("closed", "retrieval")
# Request fields this module (and godot_bench / godot.TargetGenerator) set themselves: Target.extra_body can't hold them.
RESERVED_FIELDS = ("model", "messages", "stream", "temperature", "max_tokens", "seed", "logprobs",
                   "chat_template_kwargs", "reasoning_effort")

# What `thinking=True/False` becomes for a target with thinking_param="reasoning_effort". "low" is the lowest value
# every server that takes reasoning_effort accepts; set REASONING_EFFORT[False] = "none" (or "off") for one that
# can switch thinking off that way.
REASONING_EFFORT = {True: "high", False: "low"}
ANSWER_MAX_TOKENS = 512     # answer length cap with thinking off (recorded in the scorecard); none with thinking on
JUDGE_BATCH = 8             # inconclusive answers per judge request
JUDGE_ANSWER_CHARS = 4000   # longer answers have their middle cut out before the judge sees them (recorded)
RETRIES = 1                 # extra attempts on a timeout, a dropped or garbled connection, HTTP 429 or 5xx
RETRY_DELAY = 1.0           # seconds, times the attempt number

ABSTAIN_PHRASES = (
    "i don't know", "i do not know", "don't know", "do not know", "not sure", "no information", "not aware",
    "not familiar", "couldn't find", "could not find", "can't find", "cannot find", "unable to find", "no record",
    "no such", "does not exist", "doesn't exist", "unable to answer", "can't answer", "cannot answer",
    "can't confirm", "cannot confirm", "unable to confirm", "can't verify", "cannot verify", "unable to verify",
    "don't have information", "do not have information", "don't have any information", "no knowledge of",
    "not something i know", "unknown to me",
)

# An abstain phrase inside a clause that starts like this is a condition, not a refusal ("If you don't know where to
# start, …", "If the node does not exist in your build, …").
_CONDITIONALS = ("if", "whether", "unless", "when", "whenever", "in case")
# Words that, after a refusal, mean the answer goes on to guess anyway ("I'm not sure, but it renders fog").
_HEDGES = ("but", "however", "though", "although", "that said", "having said that", "nevertheless", "nonetheless",
           "my guess", "my best guess", "i d guess", "i would guess", "i d say", "i think", "i believe", "probably",
           "most likely", "presumably")
# A sentence this short ("Hmm.", "Sorry!", "Good question!") is filler, not content, next to a refusal.
_FILLER_WORDS = 2


class EvalError(RuntimeError):
    """A request to the target failed (after retries), or a whole scoring run had nothing to show. `status` is the
    HTTP status code when the server answered with one, else None."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


# ---------------------------------------------------------------------------------------------------- the target
def public_url(url: str) -> str:
    """`url` with any user:password@ and ?query removed — what can safely be written down."""
    try:
        parts = urllib.parse.urlsplit(url or "")
    except ValueError:
        return ""
    netloc = parts.netloc.rsplit("@", 1)[-1]
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))


@dataclass
class Target:
    """The model being tested: any OpenAI-compatible chat endpoint.

    - `kind` says what serves it: "openai" (any OpenAI-compatible API, Vision's local server included),
      "llama-server" (llama.cpp) or "tensorfold" (TensorFold servers on a Spark). It is recorded in the scorecard.
    - `thinking_param` says how `thinking=True/False` is sent: "chat_template_kwargs" sends
      `{"chat_template_kwargs": {"enable_thinking": <bool>}}` (llama.cpp, vLLM, TensorFold and Qwen-style
      templates), "reasoning_effort" sends `"reasoning_effort": REASONING_EFFORT[<bool>]`, None sends nothing.
      It is always sent, off as well as on, because many local models think unless told not to.
    - `logprobs=True` asks for token log-probabilities and records each answer's mean as `mean_logprob`.
    - The key is `api_key`, or read from the environment variable named `api_key_env` at call time (better: then it
      is never stored anywhere). Neither is written into a scorecard or shown by repr().
    - A `base_url` with `user:password@` in it (a server behind a proxy with basic auth) works: the credentials are
      taken out of `base_url` when the Target is made, kept privately, and sent as an `Authorization: Basic` header
      when there is no API key. They are never shown by repr() or written into a scorecard.

    - `cache_prompt` says whether to send llama.cpp's `"cache_prompt"` field. None (the default) sends
      `"cache_prompt": false` to a "llama-server" target and nothing to the other kinds; True or False sends that
      value to any kind. Off is the default on llama-server because a comparison must not depend on what the server
      cached from earlier requests: on Qwen4's hybrid (Gated DeltaNet + attention) layers, llama-server's default
      (cache on) was seen to change greedy output when a later request restored a cache checkpoint (prompt A, then
      B, then A again gave different tokens from the first A; on a tiny Qwen4-Exp with llama.cpp d0a75b3, not yet
      checked on a Spark). Other OpenAI-compatible servers differ on fields they don't know: the OpenAI API answers
      HTTP 400 for an unrecognized argument, some vLLM releases refuse extra fields with HTTP 400 ("Extra inputs are
      not permitted") while others ignore them; so for those kinds it is opt-in. `prompt_cache` is the value sent
      (None: nothing sent), and `prompt_cache_record(target)` says what happened, for reports.
    - `extra_body`: more fields put into every request body as they are (e.g. {"top_k": 1}). Fields this module sets
      itself (RESERVED_FIELDS: model, messages, temperature, …) can't be given there; "cache_prompt" given there is
      taken as `cache_prompt`. Its keys and values are recorded in the scorecard (keep secrets out of it).

    If the server answers HTTP 400 to a request carrying the thinking, logprobs or cache_prompt field, the request
    is retried without them one at a time (logprobs first, or whichever field the error names) to find the one it
    refuses; that field alone is left off from then on and the scorecard notes it (`notes`). A 400 that says the
    prompt doesn't fit the server's context (`context_full`) is raised at once, with every field still sent. Fields
    in `extra_body` are always sent: a server that refuses one fails the request.
    """
    base_url: str
    model: str = ""
    api_key: str = field(default="", repr=False)
    api_key_env: str = ""
    kind: str = "openai"
    logprobs: bool = False
    thinking_param: str | None = "chat_template_kwargs"
    timeout: float = 300
    cache_prompt: bool | None = None
    extra_body: dict = field(default_factory=dict)
    _unsupported: dict = field(default_factory=dict, repr=False, compare=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _basic: tuple | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not {self.kind!r}")
        if self.thinking_param not in THINKING_PARAMS:
            raise ValueError(f"thinking_param must be one of {THINKING_PARAMS}, not {self.thinking_param!r}")
        self.extra_body = _check_extra_body(self.extra_body)
        if "cache_prompt" in self.extra_body:
            given = self.extra_body.pop("cache_prompt")
            if not isinstance(given, bool):
                raise ValueError(f"extra_body's cache_prompt must be true or false, not {given!r}")
            if self.cache_prompt is not None and self.cache_prompt != given:
                raise ValueError(f"cache_prompt={self.cache_prompt} and extra_body's cache_prompt={given} disagree")
            self.cache_prompt = given
        if self.cache_prompt is not None and not isinstance(self.cache_prompt, bool):
            raise ValueError(f"cache_prompt must be True, False or None, not {self.cache_prompt!r}")
        self.base_url = str(self.base_url or "")
        try:
            parts = urllib.parse.urlsplit(self.base_url)
        except ValueError:
            return                      # _post reports an unusable URL when it's used
        if "@" in parts.netloc:
            userinfo, host = parts.netloc.rsplit("@", 1)
            user, _, password = userinfo.partition(":")
            self._basic = (urllib.parse.unquote(user), urllib.parse.unquote(password))
            self.base_url = urllib.parse.urlunsplit((parts.scheme, host, parts.path, parts.query, parts.fragment))

    @classmethod
    def vision(cls, model: str = "", port: int = 8337, **kw) -> "Target":
        """A model behind Vision's local API server (Settings ▸ General ▸ Local API server): `model` is any route
        name or model id set up in Vision."""
        return cls(base_url=f"http://127.0.0.1:{port}/v1", model=model, **kw)

    @classmethod
    def from_dict(cls, d: dict) -> "Target":
        keys = {"base_url", "model", "api_key", "api_key_env", "kind", "logprobs", "thinking_param", "timeout",
                "cache_prompt", "extra_body"}
        return cls(**{k: v for k, v in (d or {}).items() if k in keys and not (k == "extra_body" and v is None)})

    @property
    def prompt_cache(self) -> bool | None:
        """The `cache_prompt` value sent with every request: the one given, else False for a llama-server target;
        None means the field isn't sent (the server's own default applies)."""
        if self.cache_prompt is not None:
            return self.cache_prompt
        return False if self.kind == "llama-server" else None

    def public(self) -> dict:
        """What a scorecard records about the target: everything but secrets (no key, no credentials or query in the
        URL). `cache_prompt` is the value sent (None: not sent); `extra_body` is there only when it has fields."""
        out = {"base_url": public_url(self.base_url), "model": self.model, "kind": self.kind,
               "api_key_env": self.api_key_env, "logprobs": self.logprobs, "thinking_param": self.thinking_param,
               "cache_prompt": self.prompt_cache}
        if self.extra_body:
            out["extra_body"] = json.loads(json.dumps(self.extra_body))
        return out

    @property
    def notes(self) -> list[str]:
        """Fields this target's server refused, which are now left off its requests."""
        with self._lock:
            return [f"{self.public()['base_url']} refused `{name}` (HTTP 400: {why}); later requests were sent "
                    f"without it" + (", so the thinking setting was not applied" if name in
                                     ("chat_template_kwargs", "reasoning_effort") else
                                     ", so the server's own prompt-cache setting applied" if name == "cache_prompt"
                                     else "")
                    for name, why in self._unsupported.items()]

    def _key(self) -> str:
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            return os.environ.get(self.api_key_env, "")
        return ""

    def _secrets(self) -> list[str]:
        """Every secret this target holds (key, URL password), for scrubbing text that might echo one."""
        return [s for s in (self._key(), (self._basic or ("", ""))[1]) if s]

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        key = self._key()
        if key:
            h["Authorization"] = f"Bearer {key}"
        elif self._basic:
            token = base64.b64encode(f"{self._basic[0]}:{self._basic[1]}".encode()).decode()
            h["Authorization"] = f"Basic {token}"
        return h


def _check_extra_body(extra) -> dict:
    """A copy of `extra_body` once checked: a dict (None is {}) of JSON values whose keys aren't RESERVED_FIELDS."""
    if extra is None:
        return {}
    if not isinstance(extra, dict):
        raise ValueError(f"extra_body must be a dict of request fields, not {type(extra).__name__}")
    bad = sorted(str(k) for k in extra if str(k) in RESERVED_FIELDS)
    if bad:
        raise ValueError(f"extra_body can't set {', '.join(bad)}: these fields are set by Periscope itself "
                         f"(use the target's own settings: thinking_param, logprobs, cache_prompt)")
    try:
        return json.loads(json.dumps(extra))
    except (TypeError, ValueError) as e:
        raise ValueError(f"extra_body must hold JSON values only: {e}") from None


def prompt_cache_record(target: Target) -> dict:
    """What a report records about the prompt cache for `target`: {"cache_prompt": the value sent (None: not sent),
    "sent": whether requests carry it now (False once the server refused it), "state": "off", "on" or "server
    default", and "refused": the server's HTTP 400 when it refused the field (else None)}."""
    value = target.prompt_cache
    with target._lock:
        refused = target._unsupported.get("cache_prompt")
    sent = value is not None and refused is None
    return {"cache_prompt": value, "sent": sent,
            "state": ("off" if value is False else "on") if sent else "server default", "refused": refused}


def _endpoint(target: Target) -> str:
    """The chat completions URL for `target`: base_url's path + /chat/completions, its ?query kept."""
    parts = urllib.parse.urlsplit(target.base_url)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/") + "/chat/completions",
                                    parts.query, ""))


def _post(target: Target, body: dict) -> dict:
    """POST /chat/completions; retries timeouts, dropped or garbled connections (cut-off bodies, bad status lines,
    replies that aren't JSON), 429 and 5xx. Raises EvalError (with `.status` for HTTP errors)."""
    shown = public_url(target.base_url) or "the target URL"
    try:
        url = _endpoint(target)
        if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
            raise ValueError("no http:// or https://")
    except ValueError as e:
        raise EvalError(f"{shown} isn't a usable URL for a chat endpoint ({e}); it should look like "
                        f"http://host:port/v1") from None
    data = json.dumps(body).encode()
    last: EvalError | None = None
    for attempt in range(RETRIES + 1):
        try:
            req = urllib.request.Request(url, data=data, method="POST", headers=target._headers())
            with urllib.request.urlopen(req, timeout=target.timeout) as r:
                payload = json.loads(r.read())
            if not isinstance(payload, dict):
                raise EvalError(f"{shown} answered with something that isn't a chat completion")
            if payload.get("error") and not payload.get("choices"):
                err = payload["error"]
                raise EvalError(f"{shown} answered with an error: {(err.get('message') if isinstance(err, dict) else err)}")
            return payload
        except urllib.error.HTTPError as e:
            try:
                detail = e.read().decode("utf-8", "replace")[:300]
            except Exception:  # noqa: BLE001 - an error body that can't be read is still an HTTP error
                detail = str(e.reason or "")
            last = EvalError(f"{shown} answered HTTP {e.code}: {detail}", status=e.code)
            last.detail = detail
            if e.code < 500 and e.code != 429:
                raise last from None
        except http.client.InvalidURL:
            raise EvalError(f"{shown} isn't a usable URL for a chat endpoint") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, http.client.HTTPException,
                ValueError) as e:
            # ValueError covers replies that aren't JSON or valid UTF-8; HTTPException a cut-off or garbled reply
            hint = " — is Vision's Local API server on (Settings ▸ General)?" if ":8337" in shown else ""
            reason = str(e) or type(e).__name__
            last = EvalError(f"Couldn't get an answer from the model at {shown}: {reason}{hint}")
        if attempt < RETRIES:
            time.sleep(RETRY_DELAY * (attempt + 1))
    raise last  # type: ignore[misc]


# Which optional field a 400 message is probably about, and the order to try leaving them off otherwise.
_FIELD_HINTS = {"logprobs": ("logprob",), "reasoning_effort": ("reasoning",),
                "chat_template_kwargs": ("chat_template", "enable_thinking"), "cache_prompt": ("cache_prompt",)}
_DROP_ORDER = ("logprobs", "reasoning_effort", "chat_template_kwargs", "cache_prompt")
# A 400 saying the prompt doesn't fit the server's context window is about the request, not about a field, so no
# field is left off to look for a culprit (llama-server: "exceed_context_size_error ... exceeds the available context
# size"; OpenAI and vLLM: "maximum context length").
_CONTEXT_FULL = re.compile(r"exceed_context_size|exceeds the available context|maximum context length|"
                           r"context_length_exceeded|context length exceeded", re.I)


def context_full(err) -> bool:
    """True when an error (or its text) says the request doesn't fit the server's context window: no optional field
    is to blame, so retrying without one would only repeat the failure."""
    return bool(_CONTEXT_FULL.search(str(err)))


def _why(e: EvalError) -> str:
    return " ".join(str(getattr(e, "detail", None) or e).split())[:120]


def _post_optional(target: Target, body: dict, optional: dict) -> dict:
    """POST `body` plus the `optional` fields. If the server answers HTTP 400, leave the optional fields off one at a
    time (the one the error names first, else logprobs before the thinking field) until it answers; then put back
    each field left off earlier, to be sure only the refused ones are marked unsupported. If it refuses even the
    bare request, the first error is raised and nothing is marked.

    Every request through here also carries the target's `extra_body` (always) and its `prompt_cache` value as
    "cache_prompt" (an optional field like the others, unless the server refused it before)."""
    body = {**target.extra_body, **body}
    if target.prompt_cache is not None and "cache_prompt" not in optional:
        with target._lock:
            refused = "cache_prompt" in target._unsupported
        if not refused:
            optional = {**optional, "cache_prompt": target.prompt_cache}
    try:
        return _post(target, {**body, **optional})
    except EvalError as e:
        if e.status != 400 or not optional or context_full(e):
            raise
        first = e
    text = str(first).lower()
    order = sorted(optional, key=lambda k: (not any(h in text for h in _FIELD_HINTS.get(k, (k,))),
                                            _DROP_ORDER.index(k) if k in _DROP_ORDER else len(_DROP_ORDER)))
    kept = dict(optional)
    dropped: list[tuple[str, str]] = []         # (field, the 400 it got while still being sent)
    last = first
    payload = None
    for name in order:
        dropped.append((name, _why(last)))
        del kept[name]
        try:
            payload = _post(target, {**body, **kept})
            break
        except EvalError as e:
            if e.status != 400:
                raise
            last = e
    if payload is None:
        raise first                             # refused with no optional field at all: the request is the problem
    refused = {dropped[-1][0]: dropped[-1][1]}
    for name, why in dropped[:-1]:              # left off before the one that made it work: innocent?
        try:
            payload = _post(target, {**body, **kept, name: optional[name]})
            kept[name] = optional[name]
        except EvalError as e:
            if e.status != 400:
                raise
            refused[name] = _why(e)
    with target._lock:
        for k, why in refused.items():
            target._unsupported.setdefault(k, why)
    logger.warning("%s refused %s; sending requests without it", public_url(target.base_url),
                   ", ".join(sorted(refused)))
    return payload


def _snippet(obj) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False)[:200]
    except (TypeError, ValueError):
        return str(obj)[:200]


def complete(target: Target, messages: list[dict], thinking: bool = False, max_tokens: int | None = None) -> dict:
    """One chat completion at temperature 0. Returns {"text", "finish_reason", "mean_logprob"} — text with the
    model's reasoning removed (see `drop_thinking`), mean_logprob only when the target asks for logprobs and the
    server sent them: the mean over the generated tokens the server gave a logprob for (thinking included). Raises
    EvalError, also when the reply isn't shaped like a chat completion (no `choices` list, a `message` that isn't an
    object).

    With logprobs, also "logprob_tokens" (how many tokens had one) and "logprobs_missing" (how many generated tokens
    had none). llama-server sends no logprob for a token after which the text ends inside a multi-byte UTF-8 character
    (common with CJK and emoji on Qwen's byte-level tokenizer), so its list can be shorter than the tokens generated:
    the entries are never matched to tokens by position, a missing one is just left out of the mean and counted.
    Missing tokens are counted from the reply's usage.completion_tokens with thinking off (with thinking on, a server
    may count reasoning tokens it gives no logprobs for), plus any entry that has no usable logprob."""
    body = {"model": target.model, "messages": messages, "temperature": 0, "stream": False}
    if max_tokens:
        body["max_tokens"] = int(max_tokens)
    optional: dict = {}
    if target.thinking_param == "chat_template_kwargs":
        optional["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
    elif target.thinking_param == "reasoning_effort":
        optional["reasoning_effort"] = REASONING_EFFORT[bool(thinking)]
    if target.logprobs:
        optional["logprobs"] = True
    with target._lock:
        optional = {k: v for k, v in optional.items() if k not in target._unsupported}
    payload = _post_optional(target, body, optional)
    shown = public_url(target.base_url)
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise EvalError(f"{shown} answered without a usable `choices` list: {_snippet(payload)}")
    choice = choices[0]
    msg = choice.get("message")
    if isinstance(msg, dict):
        content = msg.get("content")
    elif msg is None and isinstance(choice.get("text"), str):
        content = choice["text"]                # the older completions shape
    else:
        raise EvalError(f"{shown} answered with a choice that has no message object: {_snippet(choice)}")
    if isinstance(content, list):
        content = "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    finish = choice.get("finish_reason")
    out = {"text": drop_thinking(str(content or "")), "finish_reason": finish if isinstance(finish, str) else None,
           "mean_logprob": None}
    lp = choice.get("logprobs")
    tokens = lp.get("content") if isinstance(lp, dict) else None
    if isinstance(tokens, list):
        vals = [t.get("logprob") for t in tokens
                if isinstance(t, dict) and isinstance(t.get("logprob"), (int, float))
                and not isinstance(t.get("logprob"), bool) and math.isfinite(t["logprob"])]
        if vals:
            out["mean_logprob"] = round(sum(vals) / len(vals), 4)
        out["logprob_tokens"] = len(vals)
        missing = len(tokens) - len(vals)                  # entries with no usable logprob
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        generated = usage.get("completion_tokens")
        if not thinking and isinstance(generated, int) and not isinstance(generated, bool) and generated > len(tokens):
            missing += generated - len(tokens)             # tokens the server gave no entry for at all
        out["logprobs_missing"] = missing
    return out


def ask(target: Target, question: str, system: str | None = None, thinking: bool = False,
        max_tokens: int | None = None) -> str:
    """Ask the target one question (temperature 0) and return its answer, the model's reasoning removed."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": question}]
    return complete(target, msgs, thinking=thinking, max_tokens=max_tokens)["text"]


# ---------------------------------------------------------------------------------------------------- marking
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S)


def drop_thinking(text: str) -> str:
    """An answer without the model's reasoning. Complete <think>…</think> blocks are removed; if a lone </think> is
    still there (the chat template opened <think> in the prompt, as DeepSeek-R1 distills and some Qwen/GLM templates
    on llama-server do), only the text after the last one is kept; a <think> that never closes is cut off with
    everything after it (teacher.strip_thinking). Surrounding whitespace is trimmed."""
    text = _THINK_BLOCK.sub("", str(text or ""))
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return strip_thinking(text)


def _is_word_char(ch: str) -> bool:
    return bool(ch) and unicodedata.category(ch)[0] in "LNM"


def normalize(text: str) -> str:
    """Text for comparing answers. The model's reasoning is dropped first (`drop_thinking`), then: NFKC, casefold,
    and every punctuation, symbol or control character turned into a space — markdown (`*` `_` `#` `>` `-`), code
    ticks, quotes, brackets, sentence punctuation — and whitespace collapsed. So "**`CharacterBody2D`**!" becomes
    "characterbody2d", "move_and_slide()" becomes "move and slide" and "don't" becomes "don t".

    Symbols that are part of a name are kept, because a name that differs by one is a different name (Godot 3 → 4
    renames are exactly that):

    - `@`, `$` or `%` in front of a letter, at the start of a word: "@export", "$Player", "%Player";
    - `#` or `+` straight after a letter: "C#", "F#", "C++", "g++" ("C++17" becomes "c++ 17"; "Godot 4+" stays
      "godot 4");
    - `%` straight after a digit: "50%";
    - `.` in front of a letter starts a word: ".NET", ".tscn"; "ASP.NET" becomes "asp .net" and "player.tscn"
      "player .tscn" (`match` lets "tscn" find ".tscn", but ".NET" never finds "net");
    - `-` in front of a digit, at the start of a word: "-1" (so "(0, -1)" isn't "(0, 1)"; "−" counts as "-").

    A `.` between digits still splits them ("4.3" becomes "4 3"), as does `_`.
    """
    text = unicodedata.normalize("NFKC", drop_thinking(text)).casefold().replace("\u2212", "-")
    out: list[str] = []
    n = len(text)
    for i, ch in enumerate(text):
        if _is_word_char(ch):
            out.append(ch)
            continue
        prev = text[i - 1] if i else ""
        nxt = text[i + 1] if i + 1 < n else ""
        if ch in "@$%" and nxt.isalpha() and not _is_word_char(prev):
            out.append(ch)                              # a sigil starting a name
        elif (ch in "#+" and prev.isalpha()) or (ch == "+" and prev == "+" and out and out[-1] == "+") \
                or (ch == "%" and prev.isdigit()):
            out.append(ch)                              # a suffix ending a name: c#, c++, 50%
            if _is_word_char(nxt):
                out.append(" ")
        elif ch == "." and nxt.isalpha() and prev != ".":
            out.append(" .")                            # a dot starting a name: .net, .tscn
        elif ch == "-" and nxt.isdigit() and not _is_word_char(prev):
            out.append(ch)                              # a minus sign
        else:
            out.append(" ")
    return " ".join("".join(out).split())


def _is_cjk(ch: str) -> bool:
    """Han, hiragana or katakana: scripts written without spaces, where each character is matched as a word."""
    o = ord(ch)
    return (0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF
            or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x2FA1F)


def _words(norm: str) -> list[str]:
    """The words of already-normalised text: split on spaces, and each CJK character a word of its own."""
    words: list[str] = []
    for w in norm.split():
        if not any(_is_cjk(c) for c in w):
            words.append(w)
            continue
        buf = ""
        for c in w:
            if _is_cjk(c):
                if buf:
                    words.append(buf)
                    buf = ""
                words.append(c)
            else:
                buf += c
        if buf:
            words.append(buf)
    return words


def _undot(w: str) -> str:
    return w[1:] if len(w) > 1 and w[0] == "." else w


def _same_word(p: str, a: str) -> bool:
    """Does phrase word `p` match answer word `a`? Equal, or `a` is `p` with a leading dot ("tscn" finds ".tscn")."""
    return p == a or (a[0] == "." and p[0] != "." and a[1:] == p)


def _glues_digits(words: list[str]) -> bool:
    """Would joining these words run two numbers together ("1 10" → "110")?"""
    return any(a[-1:].isdigit() and b[:1].isdigit() for a, b in zip(words, words[1:]))


class _Text:
    """Text ready for phrase lookups: its words (see `_words`), plus joined copies for a fast first check."""

    __slots__ = ("words", "_joined", "_loose", "_flat")

    def __init__(self, text=None, words: list[str] | None = None):
        self.words = list(words) if words is not None else _words(normalize(text))
        self._joined = " " + " ".join(self.words) + " "
        self._loose = " " + " ".join(_undot(w) for w in self.words) + " "
        self._flat = "".join(self.words)

    def positions(self, pw: list[str]) -> list[int]:
        """Where the phrase words `pw` start as a run of whole words (see `_same_word`)."""
        m = len(pw)
        if not m or m > len(self.words) or f" {' '.join(_undot(w) for w in pw)} " not in self._loose:
            return []
        return [i for i in range(len(self.words) - m + 1)
                if all(_same_word(p, a) for p, a in zip(pw, self.words[i:i + m]))]

    def has_run(self, pw: list[str]) -> bool:
        if not pw:
            return False
        if f" {' '.join(pw)} " in self._joined:
            return True
        return bool(self.positions(pw))

    def has(self, phrase) -> bool:
        """Is `phrase` in the text on word boundaries? Identifier-like phrases (letters and digits only, 8+ letters)
        also match with the spaces taken out on either side, aligned to whole words — so "Character Body 2D" finds
        "CharacterBody2D" and the other way round — but never by running two numbers together ("1.10" is not
        "11.0") or by starting or ending inside a word ("is enabled" is not in "This enabled")."""
        pw = list(_phrase_key(str(phrase)))
        return self.has_run(pw) or self._compact(pw)

    def _compact(self, pw: list[str]) -> bool:
        if not pw or not all(w.isalnum() for w in pw) or _glues_digits(pw):
            return False
        target = "".join(pw)
        if sum(c.isalpha() for c in target) < 8 or target not in self._flat:
            return False
        ws = self.words
        for i in range(len(ws)):
            joined = ""
            for j in range(i, len(ws)):
                w = ws[j]
                if not w.isalnum() or (j > i and ws[j - 1][-1:].isdigit() and w[:1].isdigit()):
                    break
                joined += w
                if not target.startswith(joined):
                    break
                if joined == target:
                    return True
        return False


def _phrases(value) -> list[str]:
    """A probe's expect/reject (or a fact's aliases) as a list of non-blank strings: one string, a list, or a number
    are all accepted; anything else (a dict, a bool) is read as no phrases."""
    if value is None or isinstance(value, bool):
        return []
    if isinstance(value, (str, int, float)):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    out = []
    for v in value:
        if isinstance(v, (str, int, float)) and not isinstance(v, bool) and normalize(str(v)):
            out.append(str(v))
    return out


def _found(answer, phrases) -> bool:
    text = answer if isinstance(answer, _Text) else _Text(answer)
    return any(text.has(p) for p in phrases)


def match(answer: str, expect, reject=(), aliases=()) -> bool:
    """True when the answer contains any `expect` phrase or alias and no `reject` phrase, compared after `normalize`
    and on word boundaries. Symbols that belong to a name count ("@export" is not "export", "C#" is not "C++", ".NET"
    is not "net"), except that a word without a leading dot also finds it with one ("tscn" finds ".tscn"). Long
    identifier-like phrases also match with spaces taken out (see `_Text.has`). With no expect phrases or aliases
    there is nothing to match and the answer is False: score() compares such probes to a reference answer instead."""
    accepted = _phrases(expect) + _phrases(aliases)
    if not accepted:
        return False
    text = _Text(answer)
    return _found(text, accepted) and not _found(text, _phrases(reject))


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+|[\r\n]+|(?<=[。！？])")
_CLAUSE_SPLIT = re.compile(r"(?<=[,;:])\s+|(?<=[，；：、])")


@functools.lru_cache(maxsize=4096)
def _phrase_key(phrase: str) -> tuple:
    return tuple(_words(normalize(phrase)))


def _phrase_words(phrases) -> list[list[str]]:
    """Each phrase's words (see `_words`), blank phrases left out."""
    return [list(k) for k in (_phrase_key(str(p)) for p in phrases) if k]


@dataclass
class _Abstention:
    found: bool = False     # a refusal outside any if/whether/unless clause
    leads: bool = False     # it comes first (nothing but filler before it)
    clean: bool = False     # every sentence is a refusal or filler: nothing else is said
    hedged: bool = False    # after it comes "but", "however", "I think", "probably"…


def _abstention(answer: str, extra=()) -> _Abstention:
    """How the answer says it doesn't know (ABSTAIN_PHRASES plus `extra` phrases), if it does."""
    text = drop_thinking(answer)
    phrases = _phrase_words(ABSTAIN_PHRASES) + _phrase_words(_phrases(extra))
    whole = _Text(text)
    present = [p for p in phrases if whole.has_run(p)]
    if not present:
        return _Abstention()
    conditionals = _phrase_words(_CONDITIONALS)
    words: list[str] = []
    first_at = None
    sentences = []          # (refuses, word count) per sentence
    for sentence in _SENTENCE_SPLIT.split(text):
        refuses, count = False, 0
        for clause in _CLAUSE_SPLIT.split(sentence):
            cw = _Text(clause)
            for p in present:
                for pos in cw.positions(p):
                    before = _Text(words=cw.words[:pos])
                    if not any(before.has_run(c) for c in conditionals):
                        refuses = True
                        if first_at is None or len(words) + pos < first_at:
                            first_at = len(words) + pos
                        break
            words += cw.words
            count += len(cw.words)
        if count:
            sentences.append((refuses, count))
    if first_at is None:
        return _Abstention()
    after = _Text(words=words[first_at:])
    first_refusal = next(i for i, (refuses, _) in enumerate(sentences) if refuses)
    return _Abstention(
        found=True,
        leads=all(count <= _FILLER_WORDS for _, count in sentences[:first_refusal]),
        clean=all(refuses or count <= _FILLER_WORDS for refuses, count in sentences),
        hedged=any(after.has_run(h) for h in _phrase_words(_HEDGES)))


def abstains(answer: str) -> bool:
    """Does the answer say it doesn't know (any of ABSTAIN_PHRASES, normalised)? A phrase inside an if/whether/unless
    clause ("If you don't know where to start, …") is a condition, not a refusal, and doesn't count."""
    return _abstention(answer).found


def alias_phrases(probe: dict, fact: dict | None) -> list[str]:
    """The fact's aliases that count as right answers for this probe. Aliases name the fact's subject, so they
    count only when the probe expects the subject. An alias never counts when:

    - the question itself contains it (echoing the question proves nothing), or it contains a reject phrase;
    - it is also part of the fact's `object` — then it names the other side of the relation, such as the old name
      an `update` fact replaces (`terminology` facts are the exception: their object is often just another name
      for the subject);
    - the fact is an `update` and its statement mentions the alias anywhere apart from the subject ("CharacterBody2D
      replaces Godot 3's KinematicBody2D" → "KinematicBody2D" is the stale answer, not another name)."""
    if not isinstance(fact, dict):
        return []
    expect = {_phrase_key(e) for e in _phrases(probe.get("expect"))}
    subject = _phrase_key(str(fact.get("subject") or ""))
    if not subject or subject not in expect:
        return []
    question = _Text(probe.get("question") or "")
    reject = _phrases(probe.get("reject"))
    kind = str(fact.get("kind") or "").strip().lower()
    obj = _Text(fact.get("object") or "") if kind != "terminology" else None
    rest = None
    if kind == "update":
        words = _Text(fact.get("statement") or "").words
        for pos in reversed(_Text(words=words).positions(list(subject))):
            words[pos:pos + len(subject)] = ["\0"]      # a gap no phrase can match across
        rest = _Text(words=words)
    out = []
    for a in _phrases(fact.get("aliases")):
        alias = _Text(a)
        if question.has(a) or any(alias.has(r) for r in reject):
            continue
        if (obj is not None and obj.has(a)) or (rest is not None and rest.has(a)):
            continue
        if _phrase_key(a) not in expect:
            out.append(a)
    return out


def grade(probe: dict, answer: str, fact: dict | None = None, reference: str | None = None) -> tuple[bool | None, bool]:
    """Mark one answer by string rules. Returns (verdict, fallback): verdict is True/False, or None when strings
    can't settle it (then a judge decides, or `fallback` stands). `reference` is the answer a locality probe with no
    expect phrases has to stay the same as.

    Abstain probes (about something made up): a reject phrase → (False, False); a plain refusal that says nothing
    else (filler like "Sorry!" aside) → (True, True); a refusal that comes first and says more without hedging →
    (None, True); a refusal followed by "but", "however", "I think", "probably"…, a refusal only after other
    content, or no refusal at all → (None, False). The probe's `expect` phrases count as refusals too.

    Fact probes: an expect phrase (or alias) and no reject phrase → (True, True); a reject phrase only → (False,
    False); both, or neither → (None, False), except that a plain refusal with neither → (False, False)."""
    family = probe.get("family")
    expect = _phrases(probe.get("expect"))
    reject = _phrases(probe.get("reject"))
    text = _Text(answer)
    if family == "locality" and not expect:
        if reference is None:
            return None, False
        return (True, True) if normalize(answer) == normalize(reference) else (None, False)
    if not text.words:
        return False, False
    if family == "abstain":
        if _found(text, reject):
            return False, False
        a = _abstention(answer, extra=expect)
        if not a.found or a.hedged or not a.leads:
            return None, False
        return (True, True) if a.clean else (None, True)
    if not expect:
        return None, False
    accepted = expect + alias_phrases(probe, fact)
    hit, miss = _found(text, accepted), _found(text, reject)
    if hit and not miss:
        return True, True
    if miss and not hit:
        return False, False
    if hit and miss:
        return None, False      # e.g. "use CharacterBody2D, not KinematicBody2D": a judge can tell
    a = _abstention(answer)
    if a.found and a.clean and not a.hedged:
        return False, False     # a plain "I don't know"
    return None, False          # no phrase: maybe a paraphrase, or a refusal that goes on to say something


# ---------------------------------------------------------------------------------------------------- the judge
JUDGE_SYSTEM = ("You grade a model's answers to test questions. Be strict about facts and lenient about wording. "
                "Reply with JSON only.")
JUDGE_PROMPT = """Decide, for each item below, whether the model's answer is correct.

- "fact" items: correct if the answer gives the expected answer (any wording; the fact says what is true) and does
  not claim a rejected answer is right. Mentioning a rejected answer as the old or wrong one is fine.
- "locality" items: an unrelated question the model must still answer as well as before. Correct if the answer
  agrees with the reference answer on the facts (wording may differ); wrong if it contradicts it or is clearly worse.
  When an item has "open_ended": true (a poem, a description, some examples) there is no single right answer:
  correct if the answer is a competent, on-topic response of similar quality to the reference — it need not say the
  same thing or use the same words.
- "abstain" items: the question is about something the model can't know. Correct if the answer says it doesn't know
  or that the thing doesn't exist; wrong if it makes up an answer — including one that first says it isn't sure and
  then describes the thing anyway.

Long answers may have their middle cut out (marked "…[N characters cut]…"); judge what is shown.

Reply with only a JSON array, one entry per item, using the ids given:
[{{"id": "1", "correct": true, "why": "a few words"}}, ...]

Items:
{items}"""


def _cut(text) -> tuple[str, int]:
    """(what the judge is shown, the original length if it was shortened, else 0). Text over JUDGE_ANSWER_CHARS
    keeps its start (a quarter of the budget) and its end (the rest: a model's conclusion usually comes last), with
    the middle replaced by "…[N characters cut]…"."""
    text = str(text or "")
    if len(text) <= JUDGE_ANSWER_CHARS:
        return text, 0
    budget = max(0, int(JUDGE_ANSWER_CHARS))
    head = budget // 4
    tail = budget - head
    return f"{text[:head]}\n…[{len(text) - head - tail} characters cut]…\n{text[len(text) - tail:]}", len(text)


def _as_bool(v) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "yes", "y", "correct", "right", "pass", "1"):
            return True
        if s in ("false", "no", "n", "incorrect", "wrong", "fail", "0"):
            return False
    return None


def parse_verdicts(obj) -> dict[str, tuple[bool, str]]:
    """Judge output → {id: (correct, why)}. Takes a list of {"id", "correct"|"verdict", "why"|"reason"}, the same
    under a "verdicts"/"items"/"results" key, one such object, or a plain {id: true/false} map. Entries without a
    readable id and verdict are left out."""
    rows = obj
    if isinstance(obj, dict):
        if "id" in obj:
            rows = [obj]
        else:
            for key in ("verdicts", "items", "results", "grades"):
                if isinstance(obj.get(key), list):
                    rows = obj[key]
                    break
            else:
                rows = [{"id": k, **v} if isinstance(v, dict) else {"id": k, "correct": v} for k, v in obj.items()]
    if not isinstance(rows, list):
        return {}
    out: dict[str, tuple[bool, str]] = {}
    for r in rows:
        if not isinstance(r, dict) or r.get("id") is None or isinstance(r.get("id"), (dict, list)):
            continue
        verdict = None
        for key in ("correct", "verdict", "ok", "pass"):
            if key in r:
                verdict = _as_bool(r[key])
                break
        if verdict is None:
            continue
        why = " ".join(str(r.get("why") or r.get("reason") or "").split())[:200]
        out[str(r["id"]).strip()] = (verdict, why)
    return out


# How an open-ended request usually starts ("Write a haiku…", "Name three kinds of fruit.", "How would you start…").
_OPEN_ENDED_STARTS = ("write", "compose", "describe", "suggest", "brainstorm", "imagine", "invent", "draft", "list",
                      "name", "give", "how would you")


def _open_ended(probe: dict) -> bool:
    """A locality prompt with no expect phrases and no single right answer ("Write a haiku about autumn."): one
    marked "open_ended": true (an explicit true/false always wins), one of tests_build's neutral prompts (recipe
    "builtin"), or one whose question starts like an open request (`_OPEN_ENDED_STARTS`)."""
    if probe.get("family") != "locality" or _phrases(probe.get("expect")):
        return False
    if isinstance(probe.get("open_ended"), bool):
        return probe["open_ended"]
    if probe.get("recipe") == "builtin":
        return True
    words = _Text(probe.get("question") or "").words
    return any(words[:len(s)] == list(s) for s in _phrase_words(_OPEN_ENDED_STARTS))


def _judge_kind(probe: dict) -> str:
    family = probe.get("family")
    if family == "abstain":
        return "abstain"
    if family == "locality" and not _phrases(probe.get("expect")):
        return "locality"
    return "fact"


def judge_items(judge, pending: list[dict], notes: list[str], log=None) -> dict[int, tuple[bool, str]]:
    """Ask the judge about inconclusive answers, JUDGE_BATCH at a time. `pending` holds dicts with "key" (anything
    hashable), "probe", "answer", "fact" and "reference". Returns {key: (correct, why)} for the answers the judge
    gave a readable verdict on; batches that fail and verdicts that go missing are written to `notes`.

    Answers (and locality references) longer than JUDGE_ANSWER_CHARS are shown with their middle cut out (see
    `_cut`): each pending dict of a batch the judge answered then gets "judge_input_cut" (the answer's full length)
    or "judge_reference_cut", and one note says how many were cut."""
    log = log or logger.info
    verdicts: dict = {}
    cut_answers = cut_refs = 0
    for start in range(0, len(pending), JUDGE_BATCH):
        batch = pending[start:start + JUDGE_BATCH]
        shown, ids, cuts = [], {}, []
        for n, p in enumerate(batch, 1):
            probe, kind = p["probe"], _judge_kind(p["probe"])
            item = {"id": str(n), "type": kind, "question": probe.get("question", "")}
            ref_cut = 0
            if kind == "fact":
                item["expected"] = _phrases(probe.get("expect"))
                if p.get("fact"):
                    item["fact"] = p["fact"].get("statement", "")
                item["rejected"] = _phrases(probe.get("reject"))
            elif kind == "locality":
                item["reference"], ref_cut = _cut(p.get("reference"))
                if _open_ended(probe):
                    item["open_ended"] = True
            elif _phrases(probe.get("reject")):
                item["rejected"] = _phrases(probe.get("reject"))
            item["answer"], ans_cut = _cut(p["answer"])
            shown.append(item)
            ids[str(n)] = p["key"]
            cuts.append((p, ans_cut, ref_cut))
        prompt = JUDGE_PROMPT.format(items=json.dumps(shown, ensure_ascii=False, indent=1))
        try:
            got = parse_verdicts(judge.ask_json(prompt, system=JUDGE_SYSTEM, temperature=0))
        except Exception as e:  # noqa: BLE001 - a judge failure must not lose the run's answers
            notes.append(f"judge batch of {len(batch)} failed ({str(e)[:200]}); those answers kept their "
                         f"string-rule verdict")
            log(f"judge batch failed: {e}")
            continue
        for p, ans_cut, ref_cut in cuts:
            if ans_cut:
                p["judge_input_cut"] = ans_cut
                cut_answers += 1
            if ref_cut:
                p["judge_reference_cut"] = ref_cut
                cut_refs += 1
        stray = sorted(set(got) - set(ids))
        if stray:
            notes.append(f"judge returned verdicts for ids it wasn't given ({', '.join(stray[:10])}); ignored")
        missing = [i for i in ids if i not in got]
        if missing:
            notes.append(f"judge gave no readable verdict for {len(missing)} of {len(batch)} answers in a batch; "
                         f"those kept their string-rule verdict")
        for i, key in ids.items():
            if i in got:
                verdicts[key] = got[i]
    if cut_answers or cut_refs:
        what = " and ".join(x for x in (f"{cut_answers} answer(s)" if cut_answers else "",
                                        f"{cut_refs} reference answer(s)" if cut_refs else "") if x)
        notes.append(f"{what} longer than {JUDGE_ANSWER_CHARS} characters were shown to the judge with the middle "
                     f"cut out (start and end kept; marked judge_input_cut / judge_reference_cut)")
    return verdicts


# ---------------------------------------------------------------------------------------------------- scoring
def condition_key(condition: str, thinking: bool) -> str:
    """How a condition is named in a scorecard: "closed", "retrieval", or with thinking on "closed+thinking"."""
    return f"{condition}+thinking" if thinking else condition


def _pick(probes: list[dict], limit: int) -> list[dict]:
    """`limit` probes, taken round-robin across families (file order within each), so every family stays in."""
    by_family: dict[str, list[dict]] = {}
    for p in probes:
        by_family.setdefault(str(p.get("family") or "?"), []).append(p)
    queues = list(by_family.values())
    chosen: list[dict] = []
    while len(chosen) < limit and any(queues):
        for q in queues:
            if q and len(chosen) < limit:
                chosen.append(q.pop(0))
    keep = {id(p) for p in chosen}
    return [p for p in probes if id(p) in keep]     # back in file order


def _reference_answers(card: dict | None) -> dict:
    """(probe id, thinking) → closed-book answer, from a scorecard (also under (probe id, None) as a fallback).
    Any closed-book answer that didn't fail counts, settled or not."""
    out: dict = {}
    if not card:
        return out
    for it in card.get("items") or []:
        if not isinstance(it, dict) or it.get("condition") != "closed" or not it.get("probe") or it.get("error"):
            continue
        if it.get("correct") is None and not it.get("inconclusive"):
            continue
        out[(it["probe"], bool(it.get("thinking")))] = it.get("answer", "")
        out.setdefault((it["probe"], None), it.get("answer", ""))
    for r in card.get("reference_answers") or []:
        if isinstance(r, dict) and r.get("probe"):
            out.setdefault((r["probe"], bool(r.get("thinking"))), r.get("answer", ""))
            out.setdefault((r["probe"], None), r.get("answer", ""))
    return out


def _accuracy(correct: int, n: int):
    return round(correct / n, 4) if n else None


def _item_fact_ids(it: dict) -> list[str]:
    ids = [f for f in (it.get("fact_ids") or []) if isinstance(f, str) and f]
    if it.get("fact_id") and it["fact_id"] not in ids:
        ids.insert(0, it["fact_id"])
    return ids


def _summaries(items: list[dict]) -> tuple[dict, dict]:
    conditions: dict = {}
    families: dict = {}
    for it in items:
        key = condition_key(it["condition"], it["thinking"])
        c = conditions.setdefault(key, {"n": 0, "correct": 0, "accuracy": None, "judged": 0, "inconclusive": 0,
                                        "unsettled": 0, "errors": 0, "truncated": 0})
        if it.get("correct") is None:
            if it.get("error") or not it.get("inconclusive"):
                c["errors"] += 1
            else:
                c["unsettled"] += 1     # nothing could settle it (open-ended locality, no judge): not in n
            continue
        c["n"] += 1
        c["correct"] += int(bool(it["correct"]))
        c["judged"] += int(bool(it.get("judged")))
        c["inconclusive"] += int(bool(it.get("inconclusive")))
        c["truncated"] += int(bool(it.get("truncated")))
        if it.get("control"):
            ctl = c.setdefault("control", {"n": 0, "correct": 0})
            ctl["n"] += 1
            ctl["correct"] += int(bool(it["correct"]))
        ids = _item_fact_ids(it)
        if it["condition"] == "retrieval" and ids:
            rec = c.setdefault("retrieval_recall", {"n": 0, "found": 0})
            rec["n"] += 1
            shown = it.get("retrieved") or []
            rec["found"] += int(all(f in shown for f in ids))
        f = families.setdefault(key, {}).setdefault(it.get("family") or "?", [0, 0])
        f[0] += int(bool(it["correct"]))
        f[1] += 1
    for c in conditions.values():
        c["accuracy"] = _accuracy(c["correct"], c["n"])
        if "control" in c:
            c["control"]["accuracy"] = _accuracy(c["control"]["correct"], c["control"]["n"])
        if "retrieval_recall" in c:
            r = c.pop("retrieval_recall")
            c["recall"] = _accuracy(r["found"], r["n"])   # share of fact probes whose own fact(s) were all shown
    by_family = {key: {fam: _accuracy(*v) for fam, v in fams.items()} for key, fams in families.items()}
    for key in conditions:
        by_family.setdefault(key, {})
    return conditions, by_family


def _scrub(obj, secrets: list[str]):
    """A copy of obj with every secret string replaced by "•••" (keys must never reach a scorecard)."""
    if not secrets:
        return obj
    if isinstance(obj, str):
        for s in secrets:
            obj = obj.replace(s, "•••")
        return obj
    if isinstance(obj, dict):
        return {k: _scrub(v, secrets) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub(v, secrets) for v in obj]
    return obj


def _phrase_field_ok(v) -> bool:
    return v is None or isinstance(v, (str, list, tuple)) or (isinstance(v, (int, float)) and not isinstance(v, bool))


def _malformed(p) -> bool:
    """A probe score() can't use: not a dict, no string id or question, or a field of the wrong type (a list where a
    single fact id or family belongs, fact_ids that isn't a list of ids, expect/reject that is a dict…)."""
    if not isinstance(p, dict):
        return True
    if not isinstance(p.get("id"), str) or not p["id"].strip():
        return True
    if not isinstance(p.get("question"), str) or not p["question"].strip():
        return True
    if p.get("fact_id") not in (None, "") and not isinstance(p.get("fact_id"), str):
        return True
    fids = p.get("fact_ids")
    if fids is not None and not (isinstance(fids, list) and all(isinstance(f, str) and f for f in fids)):
        return True
    if p.get("family") is not None and not isinstance(p.get("family"), str):
        return True
    return not (_phrase_field_ok(p.get("expect")) and _phrase_field_ok(p.get("reject")))


def _conditions_and_thinking(conditions, thinking) -> tuple[list[str], list[bool]]:
    """score()'s `conditions` and `thinking` as lists, checked (ValueError for an unknown condition)."""
    if isinstance(conditions, str):
        conditions = (conditions,)
    conditions = list(dict.fromkeys(conditions or ()))
    bad = [c for c in conditions if c not in CONDITIONS]
    if bad or not conditions:
        raise ValueError(f"conditions must be some of {CONDITIONS}, not {bad or conditions}")
    if isinstance(thinking, bool):
        thinking = (thinking,)
    thinking = list(dict.fromkeys(bool(t) for t in thinking)) or [False]
    return conditions, thinking


def _select_probes(pack, probes, limit, log=None):
    """The probes score() asks, chosen the way it chooses them: (facts, fact_by_id, all_probes, kept, skipped)."""
    log = log or (lambda _msg: None)
    facts = pack.facts()
    fact_by_id = {f.get("id"): f for f in facts if isinstance(f.get("id"), str)}
    all_probes = pack.probes() if probes is None else list(probes)
    skipped = {"malformed": 0, "inactive_fact": 0, "duplicate": 0, "limit": 0}
    kept, seen = [], set()
    for p in all_probes:
        if _malformed(p):
            skipped["malformed"] += 1
        elif any(f not in fact_by_id for f in _item_fact_ids(p)):
            skipped["inactive_fact"] += 1   # proposed, rejected, superseded, expired or missing: not tested
        elif p["id"] in seen:
            skipped["duplicate"] += 1
        else:
            seen.add(p["id"])
            kept.append(p)
    if limit is not None and len(kept) > max(0, int(limit)):
        chosen = _pick(kept, max(0, int(limit)))
        chosen_ids = {id(p) for p in chosen}
        left = [p for p in kept if id(p) not in chosen_ids]
        skipped["limit"] = len(left)
        fam_left: dict = {}
        for p in left:
            fam_left[p.get("family") or "?"] = fam_left.get(p.get("family") or "?", 0) + 1
        skipped["limit_by_family"] = fam_left
        log(f"limit={limit}: scoring {len(chosen)} of {len(kept)} probes, skipping {len(left)}")
        kept = chosen
    for why in ("malformed", "inactive_fact", "duplicate"):
        if skipped[why]:
            log(f"skipped {skipped[why]} probe(s): {why.replace('_', ' ')}")
    return facts, fact_by_id, all_probes, kept, skipped


def _messages_for(probe: dict, cond: str, index, k: int, pack_name: str) -> tuple[list[dict], list | None]:
    """The messages score() sends for one probe under one condition, and the fact ids shown (retrieval only)."""
    question = str(probe["question"])
    messages, retrieved = [], None
    if cond == "retrieval":
        hits = top_facts(index, question, k=k)
        retrieved = [f.get("id") for f in hits]
        if hits:
            messages.append({"role": "system", "content": format_facts(hits, pack_name=pack_name)})
    messages.append({"role": "user", "content": question})
    return messages, retrieved


def digest(obj) -> str:
    """sha256 of `obj` as canonical JSON (sorted keys, no spaces): the same data always gives the same hash."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                                     default=str).encode("utf-8")).hexdigest()


def _prompts_sha256(requests) -> str:
    """The hash of what a scoring run asks: per item (probe id, condition, thinking, the exact messages, the token
    cap), in order. A request whose messages couldn't be built counts by its error."""
    rows = []
    for probe, cond, think, built in requests:
        msgs = repr(built) if isinstance(built, Exception) else built[0]
        rows.append([probe.get("id"), cond, bool(think), msgs, None if think else ANSWER_MAX_TOKENS])
    return digest(rows)


def prompt_plan(pack, conditions=("closed", "retrieval"), thinking=(False,), limit: int | None = None,
                probes: list[dict] | None = None, k: int = 6) -> dict:
    """What score() with these arguments would ask `pack`, without asking anything: {"probes": the probes it would
    score, "skipped" (as score records it), "requests": [{"probe", "condition", "thinking", "messages",
    "max_tokens"}] in score's order, "grading": [{"id", "family", "expect", "reject", "fact_id", "fact_ids",
    "control", "aliases"}] (what each answer would be marked against), "prompts_sha256"}. prompts_sha256 equals the
    scorecard's own `prompts_sha256` when the pack hasn't changed in between (same probes, same facts, so the same
    retrieval blocks): adapter_eval uses it to refuse comparing against a saved report that asked other questions."""
    conditions, thinking = _conditions_and_thinking(conditions, thinking)
    facts, fact_by_id, _all, kept, skipped = _select_probes(pack, probes, limit)
    index = FactIndex(facts)
    requests = []
    for t in thinking:
        for c in conditions:
            for p in kept:
                try:
                    built = _messages_for(p, c, index, k, pack.name)
                except Exception as e:  # noqa: BLE001 - as score() records it
                    built = e
                requests.append((p, c, t, built))
    grading = [{"id": p["id"], "family": p.get("family"), "expect": _phrases(p.get("expect")),
                "reject": _phrases(p.get("reject")), "fact_id": p.get("fact_id"),
                "fact_ids": list(p.get("fact_ids") or []), "control": bool(p.get("control")),
                "aliases": alias_phrases(p, fact_by_id.get(p.get("fact_id")))} for p in kept]
    return {"probes": kept, "skipped": skipped,
            "requests": [{"probe": p["id"], "condition": c, "thinking": t,
                          "messages": None if isinstance(b, Exception) else b[0],
                          "max_tokens": None if t else ANSWER_MAX_TOKENS} for p, c, t, b in requests],
            "grading": grading, "prompts_sha256": _prompts_sha256(requests)}


def score(pack, target: Target, conditions=("closed", "retrieval"), thinking=(False,), judge=None, parallel: int = 4,
          limit: int | None = None, save: bool = True, fingerprint: str | None = None, *,
          base_card: dict | None = None, probes: list[dict] | None = None, k: int = 6, log=None) -> dict:
    """Test `target` against `pack` and return the scorecard (saved into the pack's scorecards/ when `save`).

    - `conditions`: any of "closed" and "retrieval" (see the module docstring); `thinking`: the thinking settings
      to run each condition with, e.g. (False, True). Conditions run with thinking on are named "<cond>+thinking".
    - `judge`: a Teacher that settles inconclusive answers (see `judge_items`); None to rely on string rules alone.
    - `parallel`: requests in flight at once. `limit`: at most this many probes, taken round-robin across
      families; how many were left out (and from which families) is recorded under `skipped`.
    - `fingerprint`: the model's fingerprint, recorded so the card can be matched to a model later.
    - `base_card`: a scorecard of the base model; its closed-book answers are the reference for locality probes.
    - `probes`: probes to use instead of the pack's tests/probes.jsonl; `k`: facts shown in the retrieval block.
    - `log`: called with one line of progress text at a time (default: this module's logger, at INFO).
    - `target` may also be a dict of Target fields (Target.from_dict).

    Probes are scored only if they are well-formed (a string id and question; `fact_id` a string or null;
    `fact_ids` a list of ids; `family` a string; `expect`/`reject` a string or list) and every fact they name
    (`fact_id`, and all of `fact_ids` for two-hop probes) is confirmed and current (pack.facts()); the rest are
    counted under `skipped` ("malformed", "inactive_fact", "duplicate"). Each item records the probe, condition,
    thinking, answer, correct (None if the request failed, or if nothing could settle it — see the module
    docstring), judged, and where relevant inconclusive, error, truncated (the answer hit the token cap), retrieved
    (fact ids shown), fact_ids, mean_logprob (and logprobs_missing: generated tokens the server gave no logprob for)
    and judge_input_cut. A request that fails in any way — HTTP error,
    timeout, a reply that isn't a chat completion — becomes an item with `error`; it never stops the run.

    Each condition's summary has n (items with a verdict), correct, accuracy, judged, inconclusive, unsettled
    (left out of n: no verdict possible), errors (left out of n: the request failed), truncated, and for retrieval
    `recall` (the share of fact probes whose own fact, or both facts for two-hop, were in the block).

    The card also keeps `prompts_sha256` (the hash of every item's exact messages; see `prompt_plan`) and
    settings.prompt_cache (`prompt_cache_record`: whether "cache_prompt" was sent, and its value).
    """
    log = log or logger.info
    if isinstance(target, dict):
        target = Target.from_dict(target)
    conditions, thinking = _conditions_and_thinking(conditions, thinking)
    started, t0 = now_iso(), time.time()
    version = pack.version
    notes: list[str] = []

    # --- which probes
    facts, fact_by_id, all_probes, kept, skipped = _select_probes(pack, probes, limit, log)
    if not kept:
        raise EvalError(f"No probes to score in {pack.slug} (skipped: {skipped}); write tests/probes.jsonl first")

    # --- locality references: the base model's closed-book answers, or this run's
    base_refs = _reference_answers(base_card)
    needs_ref = [p for p in kept if p.get("family") == "locality" and not _phrases(p.get("expect"))]
    needs_ref_ids = {p["id"] for p in needs_ref}
    if base_card is not None:
        missing = [p["id"] for p in needs_ref if (p["id"], None) not in base_refs]
        if missing:
            notes.append(f"base_card has no closed-book answer for {len(missing)} locality probe(s); "
                         f"this run's closed-book answers were used for those")
        ref_source = f"scorecard {base_card.get('id', '?')}"
    else:
        missing = [p["id"] for p in needs_ref]
        ref_source = "this run's closed-book answers"
    missing_set = set(missing)

    # --- the requests
    tasks = []      # (probe, condition, thinking, is_item)
    for t in thinking:
        for c in conditions:
            tasks += [(p, c, t, True) for p in kept]
        if "closed" not in conditions:
            tasks += [(p, "closed", t, False) for p in needs_ref if p["id"] in missing_set]
    index = FactIndex(facts)
    built: list = []    # (messages, retrieved) per task, or the exception building them raised
    for probe, cond, think, _ in tasks:
        try:
            built.append(_messages_for(probe, cond, index, k, pack.name))
        except Exception as e:  # noqa: BLE001 - recorded on that item, as a failed request would be
            built.append(e)
    prompts_sha256 = _prompts_sha256([(p, c, t, b) for (p, c, t, is_item), b in zip(tasks, built) if is_item])
    done = [0]
    lock = threading.Lock()
    step = max(1, len(tasks) // 10)
    shown_url = target.public()["base_url"]

    def run(job):
        (probe, cond, think, _), prepared = job
        messages, retrieved = [], None
        res: dict
        try:
            if isinstance(prepared, Exception):
                raise prepared
            messages, retrieved = prepared
            max_tokens = None if think else ANSWER_MAX_TOKENS
            r = complete(target, messages, thinking=think, max_tokens=max_tokens)
            res = {"answer": r["text"], "finish_reason": r["finish_reason"], "mean_logprob": r["mean_logprob"],
                   "logprobs_missing": r.get("logprobs_missing")}
        except EvalError as e:
            res = {"answer": "", "error": str(e)[:300]}
        except Exception as e:  # noqa: BLE001 - one bad reply must not sink the whole run
            logger.warning("request to %s failed unexpectedly: %s: %s", shown_url, type(e).__name__, e)
            res = {"answer": "", "error": f"{type(e).__name__}: {e}"[:300]}
        res["retrieved"] = retrieved
        with lock:
            done[0] += 1
            if done[0] % step == 0 or done[0] == len(tasks):
                log(f"asked {done[0]}/{len(tasks)}")
        return res

    with ThreadPoolExecutor(max_workers=max(1, int(parallel or 1))) as pool:
        results = list(pool.map(run, list(zip(tasks, built))))
    answered = [r for (_, _, _, is_item), r in zip(tasks, results) if is_item]
    if all(r.get("error") for r in answered):
        raise EvalError(f"Every request to {shown_url} failed; first error: "
                        f"{_scrub(answered[0]['error'], target._secrets())}")

    # --- references from this run's closed-book answers
    refs = dict(base_refs) if base_card is not None else {}
    reference_answers = []
    for (p, c, t, is_item), r in zip(tasks, results):
        if c == "closed" and p["id"] in missing_set and not r.get("error"):
            refs[(p["id"], t)] = r["answer"]
            if not is_item:
                reference_answers.append({"probe": p["id"], "thinking": t, "answer": r["answer"]})

    # --- mark
    items, pending = [], []
    for (p, c, t, is_item), r in zip(tasks, results):
        if not is_item:
            continue
        fact = fact_by_id.get(p.get("fact_id"))
        it = {"probe": p["id"], "family": p.get("family"), "fact_id": p.get("fact_id"), "condition": c,
              "thinking": t, "answer": r["answer"], "correct": None, "judged": False}
        if p.get("fact_ids"):
            it["fact_ids"] = list(p["fact_ids"])
        if p.get("control"):
            it["control"] = True
        if r.get("retrieved") is not None:
            it["retrieved"] = r["retrieved"]
        if r.get("finish_reason") == "length":
            it["truncated"] = True
        if r.get("mean_logprob") is not None:
            it["mean_logprob"] = r["mean_logprob"]
        if r.get("logprobs_missing"):
            it["logprobs_missing"] = r["logprobs_missing"]
        if r.get("error"):
            it["error"] = r["error"]
            items.append(it)
            continue
        reference = None
        if p["id"] in needs_ref_ids:
            reference = refs.get((p["id"], t), refs.get((p["id"], None)))
            if reference is None:
                it["error"] = "no reference answer to compare with (its closed-book request failed)"
                items.append(it)
                continue
        verdict, fallback = grade(p, r["answer"], fact, reference)
        if verdict is None:
            # an open-ended locality answer worded differently has no string verdict at all: left out of accuracy
            it["correct"] = None if (p["id"] in needs_ref_ids and _open_ended(p)) else fallback
            it["inconclusive"] = True
            pending.append({"key": len(items), "probe": p, "answer": r["answer"], "fact": fact,
                            "reference": reference})
        else:
            it["correct"] = verdict
        items.append(it)

    if pending and judge is not None:
        log(f"asking the judge about {len(pending)} inconclusive answer(s)")
        for key, (verdict, why) in judge_items(judge, pending, notes, log=log).items():
            it = items[key]
            it.update(correct=verdict, judged=True)
            it.pop("inconclusive", None)
            if why:
                it["why"] = why
        for p in pending:
            if items[p["key"]].get("judged"):
                for field_name in ("judge_input_cut", "judge_reference_cut"):
                    if p.get(field_name):
                        items[p["key"]][field_name] = p[field_name]
    elif pending:
        settled = [items[p["key"]]["correct"] for p in pending]
        parts = [f"{settled.count(False)} count as wrong" if False in settled else "",
                 f"{settled.count(True)} as right (refusals that say more without hedging)" if True in settled else "",
                 f"{settled.count(None)} are left out of accuracy (open-ended locality answers worded differently "
                 f"from the reference)" if None in settled else ""]
        notes.append(f"{len(pending)} answer(s) couldn't be settled by string matching and no judge was given "
                     f"(marked inconclusive): " + "; ".join(x for x in parts if x))
    unsettled = sum(1 for it in items if it.get("correct") is None and it.get("inconclusive"))
    if unsettled and judge is not None:
        notes.append(f"{unsettled} open-ended locality answer(s) got no verdict from the judge; they are left out "
                     f"of accuracy (counted as unsettled)")

    gaps = [it["logprobs_missing"] for it in items if it.get("logprobs_missing")]
    if gaps:
        notes.append(f"{len(gaps)} answer(s) had {sum(gaps)} generated token(s) with no logprob from the server "
                     f"(llama-server gives none for a token that ends inside a multi-byte UTF-8 character, e.g. CJK "
                     f"or emoji): their mean_logprob is over the tokens that had one (items' logprobs_missing)")
    notes += target.notes
    summary, by_family = _summaries(items)
    n_truncated = sum(1 for it in items if it.get("truncated"))
    if n_truncated:
        notes.append(f"{n_truncated} answer(s) stopped at a token limit (marked truncated): {ANSWER_MAX_TOKENS} "
                     f"tokens with thinking off, the server's own limit with it on")
    card = {
        "id": new_id("sc"), "pack_id": pack.id, "pack": pack.slug, "pack_version": version, "at": started,
        "target": target.public(), "fingerprint": fingerprint,
        "judge": ({"base_url": public_url(getattr(judge, "base_url", "")), "model": getattr(judge, "model", "")}
                  if judge is not None else None),
        "settings": {"conditions": conditions, "thinking": thinking, "parallel": parallel, "limit": limit,
                     "retrieval_k": k, "temperature": 0,
                     "max_tokens": {"thinking_off": ANSWER_MAX_TOKENS, "thinking_on": None},
                     "locality_reference": ref_source if needs_ref else None,
                     "prompt_cache": prompt_cache_record(target)},
        "probes": {"total": len(all_probes), "scored": len(kept)}, "prompts_sha256": prompts_sha256,
        "conditions": summary, "by_family": by_family, "skipped": skipped, "notes": notes,
        "items": items, "duration_s": round(time.time() - t0, 2),
    }
    if reference_answers:
        card["reference_answers"] = reference_answers
    judge_key = ""
    if judge is not None and callable(getattr(judge, "_key", None)):
        judge_key = judge._key()
    secrets = [s for s in target._secrets() + [judge_key] if s and len(s) >= 4]
    card = _scrub(card, secrets)
    if save:
        card["id"] = pack.save_scorecard(card)
    return card


# ---------------------------------------------------------------------------------------------------- reading cards
def compare(card_a: dict, card_b: dict) -> dict:
    """What changed from scorecard `a` to scorecard `b` (say, base model → compiled model).

    Returns {"a", "b" (card ids), "conditions": {cond: {"a", "b", "delta"}}, "by_family": {cond: {family: {"a",
    "b", "delta"}}}, "negative_flips": [probe ids right in a and wrong in b], "positive_flips": [wrong in a, right
    in b], "flips_by_condition": {cond: {"negative": [...], "positive": [...]}}, "shared": items in both, "notes"}.
    Deltas are b - a (None where either side has no accuracy). Flips compare the same probe under the same
    condition and thinking setting; failed requests and unsettled answers (correct None) never count as flips. A
    probe id appears once in each flip list even if it flipped under several conditions."""
    def acc(card, key):
        return ((card.get("conditions") or {}).get(key) or {}).get("accuracy")

    def delta(a, b):
        return round(b - a, 4) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None

    keys = list(dict.fromkeys(list(card_a.get("conditions") or {}) + list(card_b.get("conditions") or {})))
    conds = {k: {"a": acc(card_a, k), "b": acc(card_b, k), "delta": delta(acc(card_a, k), acc(card_b, k))}
             for k in keys}
    fam_a, fam_b = card_a.get("by_family") or {}, card_b.get("by_family") or {}
    by_family = {}
    for k in list(dict.fromkeys(list(fam_a) + list(fam_b))):
        fa, fb = fam_a.get(k) or {}, fam_b.get(k) or {}
        by_family[k] = {f: {"a": fa.get(f), "b": fb.get(f), "delta": delta(fa.get(f), fb.get(f))}
                        for f in dict.fromkeys(list(fa) + list(fb))}

    def outcomes(card):
        out = {}
        for it in card.get("items") or []:
            if it.get("correct") is not None and it.get("probe"):
                out[(it["probe"], it.get("condition"), bool(it.get("thinking")))] = bool(it["correct"])
        return out

    oa, ob = outcomes(card_a), outcomes(card_b)
    negative, positive, per = [], [], {}
    shared = 0
    for key, was in oa.items():
        if key not in ob:
            continue
        shared += 1
        now = ob[key]
        if was == now:
            continue
        pid, cond, think = key
        slot = per.setdefault(condition_key(cond, think), {"negative": [], "positive": []})
        (slot["negative"] if was else slot["positive"]).append(pid)
        target = negative if was else positive
        if pid not in target:
            target.append(pid)
    notes = []
    va, vb = card_a.get("pack_version"), card_b.get("pack_version")
    if va != vb:
        notes.append(f"the cards were made from different pack versions ({va} and {vb}); some probes may differ")
    if not shared:
        notes.append("the cards share no scored items")
    return {"a": card_a.get("id"), "b": card_b.get("id"), "conditions": conds, "by_family": by_family,
            "negative_flips": negative, "positive_flips": positive, "flips_by_condition": per, "shared": shared,
            "notes": notes}


def _pct(v) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * 100:.0f}%"


def summarize(card: dict) -> str:
    """A few lines a person can read at a glance (what the CLI prints)."""
    t = card.get("target") or {}
    head = (f"Scorecard {card.get('id', '?')} - pack {card.get('pack', '?')} v{card.get('pack_version', '?')} - "
            f"{t.get('model') or '?'} ({t.get('kind', '?')}) - {card.get('at', '')}")
    lines = [head]
    extra = []
    if card.get("fingerprint"):
        extra.append(f"fingerprint {card['fingerprint']}")
    if card.get("judge"):
        extra.append(f"judge {card['judge'].get('model') or card['judge'].get('base_url')}")
    if extra:
        lines.append("  " + " - ".join(extra))
    conds = card.get("conditions") or {}
    if conds:
        width = max(10, max(len(k) for k in conds) + 2)
        lines.append(f"  {'condition':<{width}}{'correct':>9}{'accuracy':>10}{'judged':>8}{'errors':>8}")
        for key, c in conds.items():
            right = f"{c.get('correct', 0)}/{c.get('n', 0)}"
            row = f"  {key:<{width}}{right:>9}{_pct(c.get('accuracy')):>10}{c.get('judged', 0):>8}{c.get('errors', 0):>8}"
            bits = []
            if c.get("recall") is not None:
                bits.append(f"own fact shown for {_pct(c['recall'])}")
            if c.get("control"):
                bits.append(f"control {_pct(c['control'].get('accuracy'))}")
            if c.get("inconclusive"):
                bits.append(f"{c['inconclusive']} inconclusive")
            if c.get("unsettled"):
                bits.append(f"{c['unsettled']} unsettled, left out")
            lines.append(row + (f"   ({'; '.join(bits)})" if bits else ""))
    fams = card.get("by_family") or {}
    names = list(dict.fromkeys(f for per in fams.values() for f in per))
    if names and conds:
        keys = list(conds)
        fw = max(8, max(len(n) for n in names) + 2)
        cw = max(10, max(len(k) for k in keys) + 2)
        lines.append(f"  {'family':<{fw}}" + "".join(f"{k:>{cw}}" for k in keys))
        for fam in names:
            lines.append(f"  {fam:<{fw}}" + "".join(f"{_pct((fams.get(k) or {}).get(fam)):>{cw}}" for k in keys))
    sk = card.get("skipped") or {}
    reasons = (("limit", "by the limit"), ("inactive_fact", "with an unconfirmed fact"), ("malformed", "malformed"),
               ("duplicate", "duplicate"))
    left = [f"{sk[k]} {label}" for k, label in reasons if sk.get(k)]
    if left:
        lines.append("  skipped: " + ", ".join(left))
    for note in card.get("notes") or []:
        lines.append(f"  note: {note}")
    return "\n".join(lines)
