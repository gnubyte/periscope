"""The teacher: a (usually big, usually hosted) model that helps build a pack — pulling facts out of documents and
chats, writing training text and test questions, and judging answers. Any OpenAI-compatible chat endpoint works.

Vision's local API server is the easy one: turn it on in Vision (Settings ▸ General ▸ Local API server) and every
model route you set up there — a hosted frontier model, Kimi, your Spark — is reachable by name:

    from periscope.packs import Teacher
    t = Teacher.vision(model="claude-opus-5-5")     # http://127.0.0.1:8337/v1
    print(t.ask("Say hi"))
    facts = t.ask_json("Return [{\"q\": ..., \"a\": ...}] for: ...")

Others: `Teacher(base_url="http://127.0.0.1:11434/v1", model="gemma3:4b")` (Ollama), any hosted API with a key.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field, asdict
from pathlib import Path

VISION_URL = "http://127.0.0.1:8337/v1"
OLLAMA_URL = "http://127.0.0.1:11434/v1"


def _shown(url) -> str:
    """A server's URL as an error may show it: without a user:password@ or ?query, where a key could hide (only a
    hand-edited settings.json or pack.json can still hold one: every route refuses them)."""
    from .evaluate import public_url
    return public_url(str(url or "")) or "(an address that doesn't parse)"


class TeacherError(RuntimeError):
    pass


@dataclass
class Teacher:
    base_url: str = VISION_URL
    model: str = ""
    api_key: str = ""
    api_key_env: str = ""          # read the key from this environment variable instead of storing it
    temperature: float = 0.2
    max_tokens: int = 2000
    timeout: float = 300.0
    retries: int = 2
    cache_dir: str | None = None   # cache answers by (model, messages, temperature): reruns are free and reproducible
    _calls: int = field(default=0, repr=False, compare=False)

    # ------------------------------------------------------------------ presets
    @classmethod
    def vision(cls, model: str = "", port: int = 8337, **kw) -> "Teacher":
        """Vision's local API server: `model` is any route name or model id you set up in Vision ('' = Vision's
        main model)."""
        return cls(base_url=f"http://127.0.0.1:{port}/v1", model=model, **kw)

    @classmethod
    def ollama(cls, model: str, **kw) -> "Teacher":
        return cls(base_url=OLLAMA_URL, model=model, **kw)

    @classmethod
    def from_dict(cls, d: dict | None) -> "Teacher | None":
        if not d or not d.get("base_url"):
            return None
        keys = {"base_url", "model", "api_key", "api_key_env", "temperature", "max_tokens", "timeout", "retries", "cache_dir"}
        return cls(**{k: v for k, v in d.items() if k in keys})

    def to_dict(self, with_key: bool = False) -> dict:
        d = {k: v for k, v in asdict(self).items() if not k.startswith("_")}
        if not with_key:
            d["api_key"] = ("•" * 6 + self.api_key[-4:]) if self.api_key else ""
        return d

    # ------------------------------------------------------------------ calls
    def _key(self) -> str:
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            return os.environ.get(self.api_key_env, "")
        return ""

    def models(self) -> list[str]:
        """The models the endpoint offers (Vision lists every route)."""
        req = urllib.request.Request(self.base_url.rstrip("/") + "/models", headers=self._headers())
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.loads(r.read())
        return [m.get("id") for m in data.get("data", []) if m.get("id")]

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self._key():
            h["Authorization"] = f"Bearer {self._key()}"
        return h

    def chat(self, messages: list[dict], temperature: float | None = None, max_tokens: int | None = None,
             extra: dict | None = None) -> str:
        """One chat completion; returns the reply text (a model's <think>…</think> is removed)."""
        body = {"model": self.model, "messages": messages, "stream": False,
                "temperature": self.temperature if temperature is None else temperature,
                "max_tokens": max_tokens or self.max_tokens, **(extra or {})}
        cache = None
        if self.cache_dir:
            h = hashlib.sha256(json.dumps([self.base_url, body], sort_keys=True).encode()).hexdigest()[:32]
            cache = Path(self.cache_dir).expanduser() / f"{h}.json"
            if cache.exists():
                return json.loads(cache.read_text())["text"]
        data = json.dumps(body).encode()
        err = None
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(self.base_url.rstrip("/") + "/chat/completions", data=data,
                                             method="POST", headers=self._headers())
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    payload = json.loads(r.read())
                self._calls += 1
                msg = (payload.get("choices") or [{}])[0].get("message") or {}
                text = strip_thinking(msg.get("content") or "")
                if cache is not None:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    cache.write_text(json.dumps({"text": text}))
                return text
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:500]
                err = TeacherError(f"{_shown(self.base_url)} answered HTTP {e.code}: {detail}")
                if e.code in (400, 401, 403, 404):
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
                hint = " — is Vision's Local API server on (Settings ▸ General)?" if "8337" in self.base_url else ""
                err = TeacherError(f"Couldn't reach the teacher at {_shown(self.base_url)}: {e}{hint}")
            time.sleep(1.5 * (attempt + 1))
        raise err

    def ask(self, prompt: str, system: str | None = None, **kw) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        return self.chat(msgs, **kw)

    def ask_json(self, prompt: str, system: str | None = None, retries: int = 1, **kw):
        """Ask for JSON and parse it (the first array or object in the reply). One retry with the parse error."""
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        last = None
        for _ in range(retries + 1):
            text = self.chat(msgs, **kw)
            try:
                return extract_json(text)
            except ValueError as e:
                last = e
                msgs = msgs + [{"role": "assistant", "content": text},
                               {"role": "user", "content": f"That wasn't valid JSON ({e}). Reply with only the JSON."}]
        raise TeacherError(f"The teacher didn't return JSON: {last}")


def strip_thinking(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "<think>" in text and "</think>" not in text:   # cut off mid-thought
        text = text.split("<think>")[0]
    return text.strip()


def extract_json(text: str):
    """The first complete JSON array or object in a reply (fenced or not)."""
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(text)
    for cand in candidates:
        # Try every opening bracket in order of position, so an object holding an array comes back whole.
        for i, ch in enumerate(cand):
            if ch not in "[{":
                continue
            try:
                obj, _ = json.JSONDecoder().raw_decode(cand[i:])
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON array or object found")
