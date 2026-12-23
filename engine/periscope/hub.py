"""Getting models from the outside: what there is, which size fits this computer, and where each file's bytes are.
(downloads.py brings the files here, routes_hub.py is the way in for the screens.)

    h = Hub("/data/folder")
    h.search("qwen3", "hf")["models"]
    m = h.model("docker", "ai/qwen4")               # every size there is, whether it fits, and the one to take
    m["recommended"], m["why_recommended"]
    h.understand("hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M")          # what a pasted text names

Three sources: "hf" (Hugging Face), "docker" (the catalogue ai/ on Docker Hub, the same files) and "url" (a link to a .gguf file).
What is assumed about each of them is in its class below and nowhere else.

Whether a model fits is worked out from its own header, the first megabytes of its file, with the plan that is used when it
is opened (big/memory.py). Half of a gigabyte of headers would be read for a page with forty sizes, nearly all of it the same
vocabulary again and again; so it is read once, and of the other files only the list of their weights (`_Heads`).

Nothing about the person goes out: requests say that they come from "Periscope", and what was searched for. A Hugging Face
token is sent to Hugging Face only, never to the servers it sends on to.
"""
from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import ipaddress
import json
import os
import re
import ssl
import struct
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote, urljoin, urlsplit
from urllib.request import getproxies, proxy_bypass

import httpx

from .big import memory
from .gguf_io import (HeaderOnly, TensorInfo, _CutShort, _gguf, _Header, _kind_name, _own_shape, _silent, _SPLIT,
                      known_model_folders, total_memory)

AGENT = "Periscope"
GB = 1e9
READERS = 12                   # headers and manifests read at the same time
PATIENCE = 25.0                # seconds a model's page may take before what is still missing is estimated
FRESH = 600.0                  # seconds what a source said is used again
GOOD_BITS = 4.0                # bits per weight below which answers get noticeably worse
TRAIN_TOKENS = 2048            # what one training step works on: 8 examples of 256 tokens


class HubError(ValueError):
    """What went wrong with a source or a download, in words for people. `code`: "offline" and "busy" (worth trying again, after
    `wait` seconds), "gated", "token", "missing", "changed", "trust" (the connection), "disk", "refused". `steps`: what to do
    about it, [{"text", "link"}]."""

    def __init__(self, text: str, code: str = "refused", wait: float | None = None, steps: list | None = None, link: str | None = None):
        super().__init__(text)
        self.code, self.wait, self.steps, self.link = code, wait, steps or [], link


# ==================================================================================================== the network
_client: httpx.Client | None = None
_client_lock = threading.Lock()


def _trust() -> ssl.SSLContext:
    """Whose certificates are believed: those named in SSL_CERT_FILE or SSL_CERT_DIR (a company's proxy needs its own), else the
    system's (Windows) and the usual list. A packaged Python on a Mac has no list of its own."""
    ctx = ssl.create_default_context()                       # (it looks at the two variables itself)
    if not any(os.path.exists(os.environ.get(name) or "") for name in ("SSL_CERT_FILE", "SSL_CERT_DIR")):
        with contextlib.suppress(ImportError):               # (it comes with httpx)
            import certifi
            ctx.load_verify_locations(certifi.where())
    for name in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):    # what people set for other programs
        if (p := os.environ.get(name)) and os.path.isfile(p):
            ctx.load_verify_locations(p)
    return ctx


def client() -> httpx.Client:
    """One for all: connections are used again. It takes HTTPS_PROXY and NO_PROXY from the environment (on a Mac and on Windows
    also the system's settings)."""
    global _client
    with _client_lock:
        if _client is None:
            try:
                _client = httpx.Client(verify=_trust(), follow_redirects=False, headers={"User-Agent": AGENT},
                                       timeout=httpx.Timeout(20.0, pool=None),
                                       limits=httpx.Limits(max_connections=None, max_keepalive_connections=16, keepalive_expiry=20))
            except ImportError:
                raise HubError("This computer’s proxy is a SOCKS proxy, which Periscope can’t use. Set HTTPS_PROXY to an HTTP proxy.",
                               "trust") from None
            except (ValueError, httpx.InvalidURL):
                raise HubError("The proxy in this computer’s settings (HTTPS_PROXY) isn’t an address Periscope understands.", "trust") from None
        return _client


def fresh_client():
    """Let go of the connections, for instance because the settings they were made with have changed."""
    global _client
    with _client_lock:
        _client = None                                       # (not closed: somebody may be reading from it; it goes when they are done)


def _host(url: str) -> str:
    try:
        return urlsplit(url).hostname or url[:60]
    except ValueError:
        return url[:60]


def _origin(url: str) -> tuple:
    p = urlsplit(url)
    return p.scheme, (p.hostname or "").lower(), p.port or {"https": 443, "http": 80}.get(p.scheme)


def _local(url: str) -> bool:
    """Whether an address is this computer itself or something in its own network."""
    h = (urlsplit(url).hostname or "").lower()
    try:
        return not ipaddress.ip_address(h).is_global
    except ValueError:
        return h == "localhost" or h.endswith((".localhost", ".local", ".internal")) or "." not in h


def trouble(e: Exception, url: str) -> HubError:
    """An error of the network in plain words."""
    host, said = _host(url), str(e)
    if isinstance(e, HubError):
        return e
    if "CERTIFICATE_VERIFY_FAILED" in said or "certificate verify failed" in said:
        return HubError(f"The connection to {host} isn’t safe: its certificate comes from somebody this computer doesn’t know. In a company’s "
                        "network that is often the company’s own proxy; then SSL_CERT_FILE must name the file with its certificate.", "trust")
    if isinstance(e, httpx.ProxyError):
        no = re.match(r"\s*(\d{3})\b", said)
        if no and no.group(1) in ("403", "407"):
            return HubError(f"This network’s proxy doesn’t let Periscope connect to {host} ({no.group(1)}).", "trust")
        return HubError(f"This network’s proxy couldn’t connect to {host}.", "offline")
    if isinstance(e, httpx.TimeoutException):
        return HubError(f"{host} didn’t answer in time.", "offline")
    if isinstance(e, httpx.ConnectError):
        proxy = getproxies().get("https") if not _local(url) and not proxy_bypass(host) else None
        return HubError(f"No connection to {host}" + (f" through this network’s proxy ({_host(proxy if '//' in proxy else '//' + proxy)})" if proxy else "") +
                        ". Is this computer online?", "offline")
    if isinstance(e, httpx.TransportError):
        return HubError(f"The connection to {host} broke off.", "offline")
    return HubError(f"{host}: {said or e.__class__.__name__}")


def _wait(headers) -> float | None:
    """How many seconds a server asks to wait: Retry-After, or the RateLimit header ("api";r=0;t=55) Hugging Face sends."""
    for v in (headers.get("retry-after"), *re.findall(r"\bt\s*=\s*(\d+)", headers.get("ratelimit") or "")[:1]):
        if v and v.strip().isdigit():
            return min(3600.0, float(v))
    return None


def _refusal(r: httpx.Response, url: str) -> HubError:
    """What an answer that isn't a yes means, whoever gave it."""
    host, s = _host(url), r.status_code
    if s in (408, 425, 429) or s >= 500:
        wait = _wait(r.headers)
        return HubError(f"{host} gets too many requests right now." if s == 429 else f"{host} has a problem right now ({s}).", "busy", wait)
    if s in (404, 410):
        return HubError(f"That isn’t there (any more): {host} answered {s}.", "missing")
    if s in (401, 403):
        return HubError(f"{host} doesn’t let everybody have that ({s}).", "token")
    return HubError(f"{host} answered {s}.")


def send(url: str, headers: dict | None = None, secret: dict | None = None, params=None) -> tuple[httpx.Response, str]:
    """Ask for `url` and go where the answer sends us. `secret`: headers with a key; only the server asked first gets them.
    Returns the answer, its body still to be read, and the address it came from. Raises httpx's errors."""
    home, inside = _origin(url), _local(url)
    for _ in range(10):
        if (urlsplit(url).scheme, inside) not in (("https", False), ("https", True), ("http", True)):
            raise HubError(f"Periscope downloads only over a safe connection (https), and {_host(url)} is asked for without one.", "trust")
        h = {"Accept-Encoding": "identity", **(headers or {}), **((secret or {}) if _origin(url) == home else {})}
        r = client().send(client().build_request("GET", url, headers=h, params=params), stream=True)
        to = r.headers.get("location") if r.status_code in (301, 302, 303, 307, 308) else None
        if not to:
            return r, url
        if int(r.headers.get("content-length") or 1 << 20) <= 1 << 16:
            r.read()                                         # so that the connection can be used again
        r.close()
        url, params = urljoin(str(r.url), to), None
        if _local(url) and not inside:
            raise HubError(f"{home[1]} sends on to an address inside this network, which a download has no business with.")
    raise HubError(f"{home[1]} sends in circles.")


def _json(url: str, params=None, headers: dict | None = None, secret: dict | None = None, explain=_refusal) -> tuple:
    """(what the answer says, its headers). Tries a second time if the connection fails; `explain` makes an error of a refusal."""
    for again in (True, False):
        try:
            r, at = send(url, {"Accept": "application/json", **(headers or {})}, secret, params)
            try:
                body = r.read()
            finally:
                r.close()
            break
        except httpx.HTTPError as e:
            if not again:
                raise trouble(e, url) from None
            if isinstance(e, (httpx.ConnectError, httpx.ProxyError)):
                fresh_client()                               # the computer may be in another network now, with another proxy
    if r.status_code >= 300:
        raise explain(r, at)
    try:
        return json.loads(body), r.headers
    except ValueError:
        raise HubError(f"{_host(at)} answered with something that isn’t what was asked for. (A network that wants you to log in first "
                       "does that.)", "offline") from None


class Address:
    """Where a file's bytes are. A source sends on to a storage server, with an address that is good for some minutes: that is kept
    and asked for again when it has run out."""

    def __init__(self, url: str, secret=None, explain=_refusal):
        self.url, self.secret, self.explain, self.final, self.direct, self.lock = url, secret, explain, None, False, threading.Lock()

    def get(self, start: int, stop: int) -> httpx.Response:
        """The bytes from `start` up to `stop`, as an answer that is still to be read (and closed)."""
        h = {"Range": f"bytes={start}-{stop - 1}"}
        if kept := self.final:
            r, _ = self._send(kept, h)
            if r.status_code < 300:
                return r
            r.close()
            if r.status_code >= 500 or r.status_code in (408, 416, 429):
                raise self._no(r, kept)
        for again in (True, False):
            with contextlib.nullcontext() if self.direct else self.lock:      # one asks where it is, the others wait for the answer
                if self.final != kept and self.final:
                    r, at = self._send(self.final, h)
                else:
                    r, at = self._send(self.url, h, self.secret() if self.secret else None)
                    if r.status_code < 300:
                        self.final, self.direct = (at, False) if at != self.url else (None, True)
            if r.status_code < 300:
                return r
            r.close()
            if not again or r.status_code not in (401, 403, 404, 410) or _origin(at) == _origin(self.url):
                raise self._no(r, at)
            kept = self.final                                    # the storage doesn't take the address it was just given: once more
            time.sleep(0.5)

    @staticmethod
    def _send(url: str, headers: dict, secret=None) -> tuple:
        try:
            return send(url, headers, secret)
        except httpx.HTTPError as e:
            raise trouble(e, url) from None

    def _no(self, r, at) -> HubError:
        if r.status_code == 416:
            return HubError("The file is shorter than it was said to be.", "changed")
        return self.explain(r, at) if _origin(at) == _origin(self.url) else _refusal(r, at)

    def bytes(self, start: int, stop: int) -> bytes:
        """A short piece at once, tried twice."""
        for again in (True, False):
            r = None
            try:
                r, got = self.get(start, stop), b""
                skip = start if r.status_code == 200 else 0           # a server that sends files only as a whole
                for more in r.iter_raw():
                    got += more
                    if len(got) >= skip + stop - start:
                        break
                return got[skip:][:stop - start]
            except httpx.HTTPError as e:
                if not again:
                    raise trouble(e, self.url) from None
            except HubError as e:
                if not again or e.code not in ("offline", "busy"):
                    raise
                time.sleep(min(3.0, e.wait or 1.0))
            finally:
                if r is not None:
                    r.close()


# ==================================================================================================== names
_QUANT = re.compile(r"(?<![A-Za-z0-9])((?:UD-)?(?:(?:IQ|TQ|PTQ|PQ|Q)\d+(?:_[A-Z0-9]+)*|BF16|FP?16|FP?32))(?![A-Za-z0-9])", re.I)
_MMPROJ = re.compile(r"(?:^|[-_.])mmproj(?:$|[-_.])", re.I)
_EXTRA = re.compile(r"^mtp[-_.]|(?:^|[-_.])imatrix(?:$|[-_.])", re.I)       # what goes with a model and isn't one
# The files of a .safetensors model that a converter reads. Never code, and never weights in Python's own format, which can hold code.
_BESIDE = re.compile(r"^(?:(?:config|generation_config|tokenizer|tokenizer_config|special_tokens_map|added_tokens|vocab|params|chat_template|"
                     r"preprocessor_config|processor_config|video_preprocessor_config|tekken)\.json|.*\.safetensors\.index\.json|merges\.txt|vocab\.txt|"
                     r".*\.(?:model|tiktoken|jinja|safetensors))$", re.I)
_RESERVED = re.compile(r"^(?:con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³])(?:\.|$)", re.I)


def quant_of(name: str) -> str | None:
    """Q4_K_M, UD-Q4_K_XL, BF16…: how a file's weights are written, from its name."""
    hits = _QUANT.findall(_SPLIT.sub("", name).removesuffix(".gguf"))
    return hits[-1].upper().replace("FP", "F") if hits else None


def safe_path(name: str) -> str:
    """A file's name from outside as one that stays in its folder and is allowed on every system, or a HubError. (Windows takes no
    < > : " | ? *, no dot or space at the end, and some old names not at all.)"""
    raw = str(name)
    parts = raw.replace("\\", "/").split("/")
    if not raw.strip() or raw.startswith(("/", "\\")) or any(p in ("", ".", "..") for p in parts) or re.match(r"^[A-Za-z]:", raw):
        raise HubError(f"This download names a file outside of its own folder (“{raw[:80]}”), so nothing of it was taken.")
    out = []
    for p in parts:
        p = re.sub(r'[<>:"|?*\x00-\x1f\x7f]', "_", p).rstrip(". ") or "_"
        out.append(f"_{p}" if _RESERVED.match(p) else p)
    if any(len(p.encode()) > 220 for p in out):
        raise HubError("This download has a file with a name longer than computers allow.")
    return "/".join(out)


def _squeezed(s: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "", s.lower())


def _file(name, size, sha256=None, git=None, at=None) -> dict:
    """One file of a model at its source. `at`: what the source needs to find it."""
    sha = str(sha256 or "").removeprefix("sha256:").lower()
    return {"name": str(name), "size": int(size or 0), "sha256": sha if re.fullmatch(r"[0-9a-f]{64}", sha) else None, "git": git,
            "at": at if at is not None else str(name)}


def sorted_out(files: list[dict]) -> dict:
    """What the files of one place add up to: {"gguf": [the files of each model, its parts in order], "mmproj": […] (what sees pictures),
    "safetensors": [the files a converter needs] or []}."""
    sets, mmproj, single = {}, [], []
    for f in files:
        base = PurePosixPath(f["name"]).name
        if base.startswith("._"):
            continue
        if _MMPROJ.search(base):
            mmproj.append(f)
        elif base.lower().endswith(".gguf") and not _EXTRA.search(base):
            m = _SPLIT.search(f["name"])
            if m and int(m.group(2)) > 1:
                sets.setdefault((f["name"][:m.start()], int(m.group(2))), {})[int(m.group(1))] = f
            else:
                single.append([f])
    whole = [[s[i] for i in sorted(s)] for (_, n), s in sets.items() if sorted(s) == list(range(1, n + 1))]     # (some are still being uploaded)
    top = [f for f in files if "/" not in f["name"] and _BESIDE.match(f["name"])]
    weights = [f for f in top if f["name"].endswith(".safetensors")]
    if any(not f["name"].startswith("consolidated") for f in weights):       # Mistral's: the same weights a second time
        top = [f for f in top if not f["name"].startswith("consolidated")]
    ready = any(f["name"] == "config.json" for f in top) and any(re.match(r"(model|pytorch_model|consolidated).*\.safetensors$", f["name"]) for f in top)
    return {"gguf": single + whole, "mmproj": mmproj, "safetensors": top if ready else []}


# ==================================================================================================== Hugging Face
class HuggingFace:
    """All that is assumed about huggingface.co. It couldn't be reached where this was written: the addresses, parameters, headers and
    fields are those that Hugging Face's own Python client (huggingface_hub 2.8) uses, and hub_test.py plays them. Every
    field may be missing.

    GET /api/models?search&filter&sort&limit&expand=…       a list of {"id", and what `expand` asks for}
    GET /api/models/{repo}[/revision/{rev}]?blobs=true      one model, "siblings": [{"rfilename", "size", "lfs": {"sha256", "size"}, "blobId"}]
    GET /api/models/{repo}/tree/{rev}?recursive=true        its files, in pages (header Link): {"type", "path", "size", "oid", "lfs": {"oid", "size"}}
    GET /{repo}/resolve/{rev}/{file}                        sends on to a storage server that knows Range, with an address that runs out
    A refusal has the headers X-Error-Code (GatedRepo, RepoNotFound, RevisionNotFound, EntryNotFound) and X-Error-Message. A
    repository that is gone, or private, is a 401 to somebody without a token."""

    name, title = "hf", "Hugging Face"
    WANTED = ("downloads", "likes", "lastModified", "gated", "tags", "author", "pipeline_tag")
    WRITES = (None, "", "text-generation", "image-text-to-text", "any-to-any", "text2text-generation", "conversational")

    def __init__(self, token):
        self.token = token                                    # a function: () -> the token, or None

    @property
    def home(self) -> str:
        return (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")       # (a mirror, as in Hugging Face's own tools)

    def _secret(self) -> dict:
        t = self.token()
        return {"Authorization": f"Bearer {t}"} if t else {}

    def _ask(self, path: str, params=None, repo: str = "") -> tuple:
        return _json(self.home + path, params, None, self._secret(), lambda r, at: self.refused(r, at, repo))

    def link(self, repo: str) -> str:
        return f"{self.home}/{repo}"

    def refused(self, r, at: str, repo: str) -> HubError:
        code, said = r.headers.get("x-error-code") or "", (r.headers.get("x-error-message") or "").strip()[:300]
        have, link, tokens = bool(self.token()), self.link(repo), f"{self.home}/settings/tokens"
        paste = {"text": "Make a token of the kind “Read” and paste it into Periscope.", "link": tokens}
        if r.status_code == 401 and "invalid" in said.lower() and have:
            return HubError("Hugging Face doesn’t accept the token that is set here (any more).", "token", steps=[
                {"text": "Make a new token of the kind “Read” and paste it into Periscope.", "link": tokens}], link=tokens)
        if code == "GatedRepo" or (r.status_code == 403 and repo and not code):
            steps = [{"text": f"Open {repo} on Hugging Face, sign in and accept its licence.", "link": link}]
            why = f"{repo} is only for people who have accepted its licence."
            if have and r.status_code == 403:
                why += " The account of the token that is set here hasn’t, or is still waiting for a yes."
                if "fine-grained" in said or "token settings" in said:            # the token may be the reason, and only they know
                    why = f"{repo}: Hugging Face says “{said}”"
                    steps.append({"text": "Allow the token to read models with a licence to accept, or make one of the kind “Read”.", "link": tokens})
            else:
                steps.append(paste)
            return HubError(why, "gated", steps=steps, link=link)
        if code == "RepoNotFound" or r.status_code == 401:
            return HubError(f"Hugging Face has no model “{repo}”, or it is private" + (" and the token that is set here isn’t allowed to see it." if have
                            else ". For your own private models Periscope needs a token."), "missing", steps=[] if have else [paste], link=link)
        if code == "RevisionNotFound":
            return HubError(f"That version of {repo} isn’t there any more.", "missing", link=link)
        if code == "EntryNotFound":
            return HubError(f"That file isn’t in {repo} (any more).", "missing", link=link)
        if code == "EgressLimitReached":
            return HubError("Your Hugging Face account has used up what it may download for now.", "refused", link=link)
        return _refusal(r, at)

    def _card(self, d: dict) -> dict | None:
        repo = d.get("id") or d.get("modelId")
        if not isinstance(repo, str) or not repo:
            return None
        tags = [t for t in d.get("tags") or [] if isinstance(t, str)]
        kinds = [k for k in ("gguf", "safetensors") if k in tags or k in d and d[k]]
        gated = d.get("gated")
        return {"source": "hf", "repo": repo, "title": re.sub(r"[-_.]gguf$", "", repo.split("/")[-1], flags=re.I), "downloads": d.get("downloads"),
                "likes": d.get("likes"), "updated": d.get("lastModified") or d.get("createdAt"), "gated": bool(gated) if gated is not None else None,
                "kinds": kinds, "by": d.get("author") or (repo.split("/")[0] if "/" in repo else None), "link": self.link(repo)}

    def search(self, q: str, kind: str, limit: int = 30, extra: list | None = None) -> list[dict]:
        # Without words: what people look at and download most right now, by Hugging Face's own count.
        ask = [("limit", 3 * limit), ("sort", "downloads" if q or extra else "trendingScore"), *(extra or [])]
        ask += [("search", q)] if q else []
        ask += [("filter", "gguf")] if kind == "gguf" else [] if q else [("filter", "text-generation")]
        try:
            rows, _ = self._ask("/api/models", ask + [("expand", w) for w in self.WANTED])
        except HubError as e:
            if e.code != "refused":
                raise
            rows, _ = self._ask("/api/models", ask + [("full", "true")])                     # (a field in WANTED that isn't known any more)
        rows = [d for d in rows if isinstance(d, dict) and d.get("pipeline_tag") in self.WRITES and not d.get("disabled")] if isinstance(rows, list) else []
        cards = [c for c in map(self._card, rows) if c]     # (more were asked for than are shown: some draw pictures)
        return [c for c in cards if c["kinds"] or not q][:limit] if kind == "any" else cards[:limit]

    def made_from(self, repo: str, limit: int = 5) -> list[dict]:
        """GGUF files other people made from this model, most downloaded first."""
        return [{k: c[k] for k in ("source", "repo", "by", "downloads", "gated")}
                for c in self.search("", "gguf", limit, [("filter", f"base_model:quantized:{repo}")])]

    def _tree(self, repo: str, revision: str) -> list[dict]:
        out, url, params = [], f"{self.home}/api/models/{repo}/tree/{quote(revision, safe='')}", {"recursive": "true"}
        for _ in range(50):                                   # a thousand files a page
            rows, h = _json(url, params, None, self._secret(), lambda r, at: self.refused(r, at, repo))
            out += [self._entry(d.get("path"), d.get("size"), d.get("lfs"), d.get("oid")) for d in rows or [] if d.get("type", "file") == "file" and d.get("path")]
            on = re.search(r'<([^>]+)>\s*;\s*rel="?next"?', h.get("link") or "")
            if not on or _origin(urljoin(url, on.group(1))) != _origin(url):
                break
            url, params = urljoin(url, on.group(1)), None
        return out

    @staticmethod
    def _entry(name, size, lfs, oid) -> dict:
        lfs = lfs if isinstance(lfs, dict) else {}
        git = str(oid) if oid and not lfs and re.fullmatch(r"[0-9a-f]{40}", str(oid)) else None          # git's name for a small file's content
        return _file(name, lfs.get("size") or size, lfs.get("sha256") or lfs.get("oid"), git)

    def about(self, repo: str, revision: str | None = None) -> dict:
        d, _ = self._ask(f"/api/models/{repo}" + (f"/revision/{quote(revision, safe='')}" if revision else ""), {"blobs": "true"}, repo)
        d = d if isinstance(d, dict) else {}
        repo = d.get("id") if isinstance(d.get("id"), str) and d.get("id") else repo         # it may have been renamed
        commit = d.get("sha") or revision or "main"           # from here on this very version: its files can't change under us
        files = [self._entry(s.get("rfilename"), s.get("size"), s.get("lfs"), s.get("blobId")) for s in d.get("siblings") or []
                 if isinstance(s, dict) and s.get("rfilename")]
        if not files or not all(f["size"] for f in files if f["name"].endswith((".gguf", ".safetensors"))):
            files = self._tree(repo, commit)
        card, gguf = d.get("cardData") if isinstance(d.get("cardData"), dict) else {}, d.get("gguf") if isinstance(d.get("gguf"), dict) else {}
        lic = card.get("license") or next((t[8:] for t in d.get("tags") or [] if str(t).startswith("license:")), None)
        lic = card.get("license_name") or lic if lic == "other" else lic
        kinds = sorted_out(files)
        offers, quants = [], [quant_of(PurePosixPath(g[0]["name"]).name) or quant_of(g[0]["name"].replace("/", "-")) for g in kinds["gguf"]]
        for parts, q in zip(kinds["gguf"], quants):           # (it can be in the name of the folder only)
            stem = _SPLIT.sub("", parts[0]["name"]).removesuffix(".gguf")
            twice = quants.count(q) > 1                       # several models in one place, or one in several versions
            offers.append({"id": stem if twice or not q else q, "kind": "gguf", "quant": q, "files": parts, "names": [],
                           "of": _QUANT.sub("", stem).strip("-_.") if twice else None})
        if kinds["safetensors"]:
            offers.append({"id": "safetensors", "kind": "safetensors", "quant": None, "files": kinds["safetensors"], "names": [], "of": None})
        return {**(self._card({**d, "id": repo}) or {}), "revision": commit, "offers": offers, "mmproj": kinds["mmproj"], "left_out": [],
                "license": ", ".join(map(str, lic)) if isinstance(lic, list) else lic, "arch": gguf.get("architecture"), "n_params": gguf.get("total"),
                "context": gguf.get("context_length"), "from": None}

    def address(self, repo: str, revision: str, f: dict) -> Address:
        return Address(f"{self.home}/{repo}/resolve/{quote(revision, safe='')}/{quote(f['at'])}", self._secret, lambda r, at: self.refused(r, at, repo))

    def token_works(self) -> bool | None:
        """Whether Hugging Face knows the token (None: it couldn't be asked)."""
        try:
            _json(self.home + "/api/whoami-v2", secret=self._secret(), explain=lambda r, at: HubError("", "token" if r.status_code in (401, 403) else "busy"))
            return True
        except HubError as e:
            return False if e.code == "token" else None


# ==================================================================================================== Docker Hub
class DockerHub:
    """All that is assumed about Docker Hub's catalogue of models, hub.docker.com/u/ai (tried out in December 2026).

    GET hub.docker.com/v2/namespaces/ai/repositories?page_size=100&ordering=…    without an account only the first page is given
    GET …/repositories/{name}/tags?page_size=100                                each tag with its size and the digest of its manifest
    GET auth.docker.io/token?service=registry.docker.io&scope=…                 a key for five minutes, for anybody
    GET registry-1.docker.io/v2/{repo}/manifests/{digest}                       its files: "layers", each with a digest, a size and a name
    GET registry-1.docker.io/v2/{repo}/blobs/{digest}                           sends on to a storage server that knows Range
    What has a digest never changes, so manifests are kept."""

    name, title = "docker", "Docker Hub"
    HUB, REGISTRY, KEYS = "https://hub.docker.com", "https://registry-1.docker.io", "https://auth.docker.io"
    NAME = "org.cncf.model.filepath"
    TYPES = ("application/vnd.oci.image.manifest.v1+json", "application/vnd.oci.image.index.v1+json", "application/vnd.docker.distribution.manifest.v2+json")
    OTHER = re.compile(r"(?<![a-z0-9])(mlx|nvfp4|mxfp\w*|fp8|int[48]|awq|gptq|onnx|vllm)(?![a-z0-9])", re.I)        # formats for other programs
    WORDLESS = re.compile(r"embed|rerank|diffusion|image|flux|ltx|ocr|decider|nomic|minilm|audio|cosmos|llmman", re.I)       # not for the first list

    def __init__(self, cache: Path):
        self.cache, self._keys, self._all, self._lock = Path(cache) / "manifests", {}, (0.0, []), threading.Lock()

    def link(self, repo: str) -> str:
        return f"{self.HUB}/r/{repo}"

    def _name(self, repo: str) -> str:
        m = re.fullmatch(r"ai/([a-z0-9]+(?:[._-]+[a-z0-9]+)*)", repo)
        if not m:
            raise HubError(f"“{repo}” isn’t a name in Docker’s catalogue of models: those look like ai/qwen3.")
        return m.group(1)

    def catalogue(self) -> list[dict]:
        with self._lock:
            when, rows = self._all
            if rows and time.monotonic() - when < FRESH:
                return rows
            found = {}
            for order in ("pull_count", "name", "-name"):         # (three first pages: the most downloaded, and both ends of the alphabet)
                d, _ = _json(f"{self.HUB}/v2/namespaces/ai/repositories", {"page_size": 100, "ordering": order})
                for r in d.get("results") or []:
                    if isinstance(r, dict) and r.get("name") and not r.get("is_private"):
                        found[r["name"]] = r
                if len(found) >= (d.get("count") or 0):
                    break
            self._all = (time.monotonic(), list(found.values()))
            return self._all[1]

    def _card(self, r: dict) -> dict:
        only = r["name"].endswith(("-vllm", "-safetensors"))
        return {"source": "docker", "repo": f"ai/{r['name']}", "title": r["name"], "downloads": r.get("pull_count"), "likes": r.get("star_count"),
                "updated": r.get("last_updated"), "gated": False, "kinds": ["safetensors"] if only else ["gguf"], "by": "Docker",
                "link": self.link(f"ai/{r['name']}")}

    def search(self, q: str, kind: str, limit: int = 30) -> list[dict]:
        words = [_squeezed(w) for w in re.split(r"[\s/]+", q.lower().removeprefix("ai/")) if _squeezed(w)]
        hits = []
        for r in self.catalogue():
            c, text = self._card(r), _squeezed(r["name"])
            if (kind == "gguf" and "gguf" not in c["kinds"]) or r["name"] == "llmman" or (not words and self.WORDLESS.search(r["name"])):
                continue
            if all(w in text for w in words) or (words and "".join(words) in text):
                hits.append(((text.startswith(words[0]) if words else True), c["downloads"] or 0, c))
        return [c for *_, c in sorted(hits, key=lambda h: h[:2], reverse=True)][:limit]

    def _secret(self, repo: str) -> dict:
        with self._lock:
            key, until = self._keys.get(repo, ("", 0.0))
        if time.monotonic() > until:
            d, _ = _json(f"{self.KEYS}/token", {"service": "registry.docker.io", "scope": f"repository:{repo}:pull"})
            key = d.get("token") or d.get("access_token") or ""
            with self._lock:
                self._keys[repo] = (key, time.monotonic() + 0.8 * float(d.get("expires_in") or 60))
        return {"Authorization": f"Bearer {key}"}

    def _refused(self, r, at: str, repo: str) -> HubError:
        if r.status_code in (401, 404):
            return HubError(f"Docker Hub has no “{repo}”, or that size of it isn’t there any more.", "missing", link=self.link(repo))
        if r.status_code == 429:
            return HubError("Docker Hub gives only so much to one computer in a few hours, and that is used up.", "busy", _wait(r.headers) or 60.0)
        return _refusal(r, at)

    def manifest(self, repo: str, ref: str) -> dict:
        keep = self.cache / f"{ref.split(':')[-1]}.json" if re.fullmatch(r"sha256:[0-9a-f]{64}", ref) else None
        try:
            return json.loads(keep.read_text(encoding="utf-8")) if keep else {}["no"]
        except (OSError, ValueError, KeyError):
            pass
        d, _ = _json(f"{self.REGISTRY}/v2/{repo}/manifests/{ref}", None, {"Accept": ", ".join(self.TYPES)}, self._secret(repo),
                     lambda r, at: self._refused(r, at, repo))
        if keep and isinstance(d, dict):
            _write(keep, json.dumps(d).encode())
        return d if isinstance(d, dict) else {}

    def _files(self, m: dict, name: str, tag: str) -> list[dict]:
        out, bare = [], []
        for ly in m.get("layers") or []:
            kind, notes = str(ly.get("mediaType") or ""), ly.get("annotations") or {}
            called = notes.get(self.NAME)
            if not called:
                try:
                    called = json.loads(notes.get(f"{self.NAME}+json") or notes.get("org.cncf.model.file.metadata+json") or "{}").get("name")
                except (ValueError, AttributeError):
                    pass
            f = _file(called or "", ly.get("size"), ly.get("digest"), None, ly.get("digest"))
            if not f["sha256"] or not f["size"] or "vllm.config" in kind:
                continue
            if "mmproj" in kind and not _MMPROJ.search(f["name"]):
                f["name"] = f"mmproj-{name}-{tag}.gguf"
            elif "gguf" in kind and not f["name"].lower().endswith(".gguf"):
                bare.append(f)
            out += [f] if f["name"] or "gguf" in kind else []
        for i, f in enumerate(bare, 1):                          # Docker's own format gives its files no names
            f["name"] = f"{name}-{tag}.gguf" if len(bare) == 1 else f"{name}-{tag}-{i:05d}-of-{len(bare):05d}.gguf"
        return out

    def _tags(self, repo: str, name: str) -> list[dict]:
        out, url, ask = [], f"{self.HUB}/v2/namespaces/ai/repositories/{name}/tags", {"page_size": 100}
        for page in range(5):
            try:
                d, _ = _json(url, ask, explain=lambda r, at: self._refused(r, at, repo))
            except HubError:
                if page == 0:
                    raise
                break                                            # (without an account some lists end early)
            out += [t for t in d.get("results") or [] if isinstance(t, dict) and t.get("name") and t.get("digest")]
            url, ask = d.get("next"), None
            if not url or _origin(url) != _origin(self.HUB):
                break
        return out

    def about(self, repo: str, revision: str | None = None) -> dict:
        name = self._name(repo)
        tags, by_digest, left = self._tags(repo, name), {}, set()
        for t in tags:
            by_digest.setdefault(t["digest"], []).append(t)
        for digest, ts in list(by_digest.items()):
            if others := [m.group(1).lower() for t in ts if (m := self.OTHER.search(t["name"]))]:
                left.update(others)
                del by_digest[digest]

        def look(item):
            digest, ts = item
            try:
                return digest, ts, self.manifest(repo, digest), None
            except HubError as e:
                return digest, ts, {}, e
        with ThreadPoolExecutor(READERS) as pool:
            seen = list(pool.map(look, by_digest.items()))
        if seen and all(e for *_, e in seen):
            raise seen[0][3]
        rated = lambda t: (t["name"] != "latest", bool(quant_of(t["name"])) or "safetensors" in t["name"], len(t["name"]))         # noqa: E731
        offers, mmproj, known = [], {}, {}
        for digest, ts, m, _ in sorted(seen, key=lambda s: max(str(t.get("last_updated") or "") for t in s[1]), reverse=True):
            best = max(ts, key=rated)["name"]
            kinds, notes = sorted_out(self._files(m, name, best)), m.get("annotations") or {}
            for f in kinds["mmproj"]:
                mmproj.setdefault(f["sha256"], f)
            for kind, files in [("gguf", g) for g in kinds["gguf"]] or [("safetensors", kinds["safetensors"])]:
                if not files:                                    # only what goes with a model, or a format for something else
                    continue
                same, cid = tuple(f["sha256"] for f in files if f["name"].endswith((".gguf", ".safetensors"))), best
                size = re.sub(r"(?:^|-)(?:gguf|mtp|safetensors|latest)(?=-|$)", "", _QUANT.sub("", best), flags=re.I).strip("-") or None
                if same in known or any(o["id"].lower() == cid.lower() for o in offers):         # the same again, or an older upload of it
                    if same in known:
                        known[same]["names"] += [t["name"] for t in ts]
                    continue
                known[same] = {"id": cid, "kind": kind, "quant": quant_of(files[0]["name"]) or quant_of(best) if kind == "gguf" else None, "files": files,
                               "names": [t["name"] for t in ts if t["name"] != cid], "of": size, "from": notes.get("ai.model.repo")}
                offers.append(known[same])
        try:
            row, _ = _json(f"{self.HUB}/v2/namespaces/ai/repositories/{name}")
        except HubError:                                         # it is only for the page's head
            row = {}
        row = {**(row if isinstance(row, dict) else {}), "name": name}
        return {**self._card(row), "revision": None, "offers": offers, "mmproj": list(mmproj.values()), "left_out": sorted(left), "license": None,
                "arch": None, "n_params": None, "context": None, "kinds": sorted({o["kind"] for o in offers}), "about": (str(row.get("description") or "").strip() or None),
                "from": next((o["from"] for o in offers if o.get("from")), None)}

    def address(self, repo: str, revision, f: dict) -> Address:
        return Address(f"{self.REGISTRY}/v2/{repo}/blobs/{f['at']}", lambda: self._secret(repo), lambda r, at: self._refused(r, at, repo))


# ==================================================================================================== a link
class Link:
    """A link to a .gguf file somewhere on the web. There is no checksum, so what the server says about the file (its size, its ETag) is
    all that tells whether it is still the same one."""

    name, title = "url", "a link"

    def link(self, repo: str) -> str:
        return repo

    def search(self, q: str, kind: str, limit: int = 30) -> list[dict]:
        return []

    def _one(self, url: str) -> dict:
        r = self.address(url, None, {"at": url}).get(0, 1)
        try:
            total = re.search(r"/(\d+)\s*$", r.headers.get("content-range") or "")
            size = int(total.group(1)) if total else int(r.headers.get("content-length") or 0) if r.status_code == 200 else 0
            if "text/html" in (r.headers.get("content-type") or ""):
                raise HubError("This link leads to a web page, not to a file. Copy the address of the download itself.")
            if not size:
                raise HubError(f"{_host(url)} doesn’t say how big this file is, so it can’t be checked whether it fits and arrives whole.")
            mark = r.headers.get("etag") or r.headers.get("last-modified")
            return {**_file(unquote(PurePosixPath(urlsplit(url).path).name), size, None, None, url), "mark": mark}
        finally:
            r.close()

    def about(self, repo: str, revision: str | None = None) -> dict:
        path = urlsplit(repo).path
        if not path.lower().endswith(".gguf"):
            raise HubError("A link has to lead to a .gguf file.")
        m, urls = _SPLIT.search(path), [repo]
        if m and int(m.group(2)) > 1:                            # the other parts have the same address but for their number
            urls = [repo.replace(path[m.start():], f"-{i:05d}-of-{m.group(2)}{path[-5:]}") for i in range(1, min(200, int(m.group(2))) + 1)]
        files = [self._one(u) for u in urls]
        stem = _SPLIT.sub("", files[0]["name"]).removesuffix(".gguf")
        return {"source": "url", "repo": repo, "title": stem, "downloads": None, "likes": None, "updated": None, "gated": None, "kinds": ["gguf"],
                "by": _host(repo), "link": repo, "revision": None, "mmproj": [], "left_out": [], "license": None, "arch": None, "n_params": None, "context": None,
                "from": None, "offers": [{"id": quant_of(stem) or stem, "kind": "gguf", "quant": quant_of(stem), "files": files, "names": [], "of": None}]}

    def address(self, repo: str, revision, f: dict) -> Address:
        return Address(f["at"])


# ==================================================================================================== what somebody pasted
def understand(text: str) -> dict | None:
    """What a pasted text names: {"source", "repo", "choice", "file", "revision"}, or None if it is something to search for. A link to
    Hugging Face or Docker Hub (or to a file there), owner/repo, hf.co/owner/repo:Q4_K_M, ai/qwen4:35b-a3b-q4_K_M, a link to a .gguf
    file; also with the command in front that such a name is usually given with ("ollama run …")."""
    t = (text or "").strip().strip("\"'<>`").strip()
    if " " in t:                                                 # a command: its first word that looks like one of these
        t = next((w.strip("\"'`") for w in t.split() if re.match(r"(https?://|hf\.co/|huggingface\.co/|ai/)", w)
                  or (re.match(r"(docker|ollama|hf|huggingface-cli|llama-)", t) and re.fullmatch(r"[\w.-]+/[\w.-]+(:[\w.-]+)?", w))), "")
    out = {"source": "hf", "repo": None, "choice": None, "file": None, "revision": None}
    t = re.sub(r"^(?:hf\.co|(?:www\.)?huggingface\.co|hub\.docker\.com|docker\.io)/", lambda m: "https://" + m.group(0), t)
    if not re.match(r"https?://", t):
        m = re.fullmatch(r"([A-Za-z0-9][\w.-]*/[\w.-]*\w)(?::([\w.-]+))?", t)
        if not m:
            return None
        return {**out, "source": "docker" if m.group(1).startswith("ai/") else "hf", "repo": m.group(1), "choice": m.group(2)}
    try:
        p = urlsplit(t)
        host, parts = (p.hostname or "").lower().removeprefix("www."), [unquote(x) for x in p.path.split("/") if x]
    except ValueError:
        return None
    if host in ("huggingface.co", "hf.co", _host(os.environ.get("HF_ENDPOINT") or "https://huggingface.co")):
        parts = parts[1:] if parts[:1] == ["models"] else parts
        if len(parts) < 2 or parts[0] in ("datasets", "spaces", "docs", "settings", "collections", "papers", "api", "blog"):
            return None
        name, _, choice = parts[1].partition(":")
        out.update(repo=f"{parts[0]}/{name}", choice=choice or None)
        if len(parts) > 3 and parts[2] in ("blob", "resolve", "tree", "raw"):
            out["revision"] = parts[3] if parts[3] != "main" else None
            out["file"] = "/".join(parts[4:]) or None
        return out
    if host in ("hub.docker.com", "docker.io", "registry-1.docker.io"):
        parts = parts[1:] if parts[:1] in (["r"], ["v2"]) else parts
        if len(parts) < 2 or parts[0] != "ai":
            return None
        name, _, tag = parts[1].partition(":")
        return {**out, "source": "docker", "repo": f"ai/{name}", "choice": tag or None}
    return {**out, "source": "url", "repo": t} if p.path.lower().endswith(".gguf") else None


# ==================================================================================================== headers
def _write(path: Path, data: bytes, mode: int | None = None):
    """A file whole or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name[:40]}.", dir=path.parent)          # (only its owner can read what mkstemp makes)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            if mode is not None:
                f.flush()
                os.fsync(f.fileno())
        os.chmod(tmp, 0o644 if mode is None else mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class _Pipe:
    """A file that is read front to back while it comes in, for gguf_io's _Header."""

    def __init__(self, address: Address, size: int):
        self.address, self.size, self.at, self.tries, self.r = address, size, 0, 0, None
        self.rest, self.it = b"", None

    def read(self, n: int) -> bytes:
        while len(self.rest) < n and self.at + len(self.rest) < self.size:
            try:
                if self.it is None:
                    start = self.at + len(self.rest)
                    # A short piece first: most headers end in it, and a connection that is read to its end can be used again.
                    self.r = self.address.get(start, min(self.size, start + (1 << 18 if not start else 4 << 20 if start < 1 << 20 else 32 << 20)))
                    if self.r.status_code == 200 and start:
                        raise HubError(f"{_host(self.address.url)} can’t send a part of a file.")
                    self.it = self.r.iter_raw()
                more = next(self.it, b"")
                self.rest += more
                if not more:
                    self.close()
            except (httpx.HTTPError, HubError) as e:
                self.close()
                self.tries += 1
                e = trouble(e, self.address.url)
                if self.tries > 2 or e.code not in ("offline", "busy"):
                    raise e from None
                time.sleep(min(3.0, e.wait or 0.5))
        out, self.rest = self.rest[:n], self.rest[n:]
        self.at += len(out)
        return out

    def close(self):
        self.it = None
        if self.r is not None:
            self.r.close()
            self.r = None


class _Heads:
    """The headers of files that are far away: {"meta", "index": {tensor: (shape, kind, bytes)}, …} as gguf_io's _Header gives them, kept on
    disk by the file's checksum."""

    ROOM = 1 << 16                # how much longer or shorter another file's settings may be than the ones known

    def __init__(self, cache: Path):
        self.cache = Path(cache) / "headers"

    def _place(self, f: dict, where: str) -> Path:
        key = f["sha256"] or hashlib.sha256(f"{where}\n{f['name']}\n{f['size']}\n{f.get('mark')}\n{f.get('git')}".encode()).hexdigest()
        return self.cache / f"{key}.json.gz"

    def kept(self, f: dict, where: str) -> dict | None:
        try:
            d = json.loads(gzip.decompress(self._place(f, where).read_bytes()))
            return d if d.get("version") == 1 and d["size"] == f["size"] else None
        except (OSError, ValueError, KeyError, EOFError, AttributeError):
            return None

    def read(self, address: Address, f: dict, where: str, like: dict | None = None) -> dict:
        """`like`: the header of another file of the same model, in which everything is in about the same place."""
        if (d := self.kept(f, where)) is not None:
            return d
        d = (self._as(address, f["size"], like) if like else None) or self._whole(address, f)
        d.update(version=1, size=f["size"])
        try:
            _write(self._place(f, where), gzip.compress(json.dumps(d, separators=(",", ":")).encode(), 5))
        except OSError:
            pass                                                 # a full drive: it is read again next time
        return d

    @staticmethod
    def _whole(address: Address, f: dict) -> dict:
        pipe = _Pipe(address, f["size"])
        h = _Header(pipe, f["size"])
        try:
            try:
                d = h.read(index=True)
            except (ValueError, KeyError, struct.error) as e:
                if isinstance(e, HubError):
                    raise
                d = h.read(jump=False, index=True)
        except HubError:
            raise
        except (ValueError, KeyError, struct.error) as e:
            what = "is damaged or cut short at its source" if isinstance(e, _CutShort) else "isn’t a GGUF file Periscope can read"
            raise HubError(f"{PurePosixPath(f['name']).name} {what}.") from None
        finally:
            pipe.close()
        if "index" not in d:
            raise HubError(f"{PurePosixPath(f['name']).name} isn’t a GGUF file, whatever its name says.")
        if d.get("end") and d["end"] > f["size"]:
            raise HubError(f"{PurePosixPath(f['name']).name} is cut short at its source.")
        names = d["index"]
        return {"meta": d["meta"], "index": names, "ends": h.at, "first": next(iter(names), None),
                "starts": h.at - sum(24 + len(n.encode()) + 8 * len(shape) for n, (shape, *_) in names.items())}

    def _as(self, address: Address, size: int, like: dict) -> dict | None:
        """The header without its vocabulary, or None if it isn't laid out as in the other file. Nothing is taken on trust: the
        list of weights must have as many entries as the file says, without a gap, and end where the file ends."""
        front = address.bytes(0, min(size, self.ROOM))
        h, meta, n_tensors = _Header(io.BytesIO(front), len(front)), {}, None
        try:
            magic, _, n_tensors, n_keys = h.nums("4sIQQ")
            if magic != b"GGUF":
                return None
            for _ in range(n_keys):
                key, (t,) = h.text(), h.nums("I")
                if t == 9:
                    et, n = h.nums("IQ")
                    if et == 8 and n > 1000:                     # the vocabulary: what comes behind it isn't needed
                        break
                    vals = [h.text() if et == 8 else h.nums(h.FMT[et])[0] for _ in range(n)]
                    if et != 8 and n <= 4096:
                        meta[key] = vals
                else:
                    meta[key] = h.text() if t == 8 else h.nums(h.FMT[t])[0]
        except (ValueError, KeyError, struct.error):
            pass
        if n_tensors is None:
            return None
        if not n_tensors:                                        # the first file of a split model can be all settings
            return {"meta": meta, "index": {}, "ends": 0, "starts": 0, "first": None}
        if not like.get("first"):
            return None
        lo = max(0, like["starts"] - self.ROOM)
        window = address.bytes(lo, min(size, like["ends"] + self.ROOM))
        name = like["first"].encode()
        at = window.find(struct.pack("<Q", len(name)) + name)
        align, index, due = int(meta.get("general.alignment") or like["meta"].get("general.alignment") or 32), {}, 0
        if at < 0:
            return None
        h, starts = _Header(io.BytesIO(window), len(window)), lo + at
        h.at = at
        try:
            for _ in range(n_tensors):
                name = h.text()
                dims, = h.nums("I")
                *shape, kind, start = h.nums(f"{dims if 0 < dims <= 4 else 'x'}QIQ")
                n_bytes = _tensor_bytes(shape, kind)
                if start != due or n_bytes is None:
                    return None
                index[name], due = (shape, kind, n_bytes), start + -(-n_bytes // align) * align
        except (ValueError, KeyError, struct.error):
            return None
        ends = lo + h.at
        if -(-ends // align) * align + start + n_bytes > size or -(-ends // align) * align + due < size:
            return None
        return {"meta": {**{k: v for k, v in like["meta"].items() if k.startswith("tokenizer.") and k not in meta}, **meta}, "index": index,
                "ends": ends, "starts": starts, "first": next(iter(index))}


def _tensor_bytes(shape, kind: int) -> int | None:
    block, size = _gguf.GGML_QUANT_SIZES.get(kind, (1, None))
    n = 1
    for x in shape:
        n *= int(x)
    return None if size is None else n // block * size


class Distant(HeaderOnly):
    """A model that isn't here yet, as its headers say it is: what memory.plan asks about. `scale`: another size of the same model,
    so many times as big in bytes."""

    def __init__(self, paths: list, heads: list[dict], scale: float = 1.0):
        self.paths, self.meta, self.tensors, self._bytes = [Path(p) for p in paths], {}, {}, {}
        for h in heads:
            self.meta = {**h["meta"], **self.meta}
            for name, (shape, kind, size) in h["index"].items():
                shape = _own_shape(name, shape)
                n = 1
                for x in shape:
                    n *= x
                self.tensors[name] = TensorInfo(name, _kind_name(kind), shape, n)
                self._bytes[name] = int(size * scale)

    @property
    def n_params(self) -> int:
        return sum(int(t.n) for t in self.tensors.values())

    @property
    def bits(self) -> float:
        return 8 * sum(self._bytes.values()) / max(1, self.n_params)


_BITS = {"1": 1.9, "2": 3.0, "3": 3.9, "4": 4.8, "5": 5.7, "6": 6.6, "8": 8.5, "F16": 16, "BF16": 16, "F32": 32}     # what a weight takes, about


def guessed(arch: str | None, n_params: int | None, size: int, quant: str | None, paths: list) -> Distant:
    """A model of which only its size and the name of its file are known."""
    m = re.search(r"B?F(?:16|32)|\d", quant or "")
    n = int(n_params or 8 * size / _BITS.get(m.group(0) if m else "", 8.5))
    d = Distant(paths, [])
    d.meta, d.tensors, d._bytes = {"general.architecture": arch or ""}, {"blk.0.all.weight": TensorInfo("blk.0.all.weight", "", [n, 1 << 17], n)}, {"blk.0.all.weight": size}
    return d


# ==================================================================================================== does it fit
def _amount(n: float) -> str:
    return memory._size(n)


def judge(gf: Distant, sure: bool = True, total: float | None = None, device: str | None = None) -> dict:
    """Whether this computer (or one with `total` bytes of memory and the kind of processor `device`) can run a model, and how.
    sure: its weights are known one by one, so a speed can be told."""
    from .engine import Engine, runs_on
    from .qwen35 import pick_device
    device, mem = str(device or pick_device()), float(total or total_memory() or 0)
    arch, n = gf.arch() or None, gf.n_params
    plan = memory.plan(gf, total=total, device=device)
    entry = {"arch": arch, "mem_need": int(1.1 * n), "gguf_type": gf.meta.get("general.type"), "silent": _silent(gf.meta), "empty": not n, "plan": plan}
    why = Engine.why_not(entry, mem) if arch or sure else None
    blocks = {int(m.group(1)) for t in gf.tensors if (m := re.match(r"blk\.(\d+)\.", t))}
    if sure and why is None and (gf.hp("block_count") or 0) and blocks and 0 not in blocks:
        why = "This file holds only an extra part of the model, for guessing several words at once, and not the model itself."
    if gf.meta.get("general.type") in ("mmproj", "adapter", "imatrix"):
        why = Engine.why_not({**entry, "arch": "none"}, mem) or why
    s, room = plan["sizes"], plan["budget"] - memory.ahead(plan["budget"])
    here = f"this {'Mac' if device.startswith('mps') else 'computer'}’s {plan['total_memory'] / memory.GIB:.0f} GB of memory"
    # What a training step needs beside the weights: what each layer computes for each token is kept for the way back.
    work = memory.pass_bytes(int(gf.hp("embedding_length") or 4096), int(gf.hp("hyper_connection.count") or 1), TRAIN_TOKENS, s["layers"] or 32)
    whole = runs_on(arch, entry["mem_need"], mem) == "memory" and sure
    if whole:                                                    # held in memory whole, with 8 bits for each weight
        fits, train = True, entry["mem_need"] + work + memory.WORKING < memory.usable(mem, device)
    else:
        fits, train = plan["fits"], s["streamed"] + work <= room
    tps = plan["tokens_per_second"] if sure and not plan["refused"] else None
    speed = f" About {memory._span(*tps)} words or pieces of words a second (an estimate)." if tps else ""
    if plan["refused"]:
        text = plan["text"]
    elif fits:
        text = f"Fits in {here}" + (", with room to train it." if train else ". Training it will be slow: there is little room left beside it.") + speed
    else:
        text = (f"Bigger than the memory: {_amount(s['streamed'])} of weights are at work and {_amount(room)} fit in {here}. The rest is read from "
                f"the drive when it is needed.{speed}")
    return {"supported": why is None, "why": why, "fits": "no" if plan["refused"] else "memory" if fits else "drive", "text": text, "room_to_train": bool(train),
            "tokens_per_second": [round(x, 3) for x in tps] if tps else None, "kept_at": 8 if whole else None, "arch": arch, "n_params": n, "bits": round(gf.bits, 2), "estimate": not sure}


def recommend(choices: list[dict]) -> tuple[str | None, str | None]:
    """The size to take and why: the largest that fits in memory with room to train it; if there is none, the best that runs from
    the drive. Of several models in one place, the biggest one that does."""
    can = [c for c in choices if c["supported"] and c["kind"] == "gguf" and c["fits"] in ("memory", "drive")]
    can = [c for c in can if c["quant"] not in ("F32", "UD-F32")] or can                 # twice the size of 16 bits, and nothing more in it
    if not can:
        return None, None
    enough = [c for c in can if not c["disk"]]
    can, short = enough or can, "" if enough else " There isn’t enough room on the drive for it yet, though."
    big = lambda c: c["n_params"] or c["size"]                                                                            # noqa: E731
    top = lambda cs: [c for c in cs if big(c) >= 0.9 * max(map(big, cs))]        # noqa: E731 - the biggest model of them, in all its sizes
    whole = lambda c: "mtp" not in c["id"].lower()       # noqa: E731 - with an extra part for guessing several words at once, which isn't used here
    good = [c for c in can if c["bits"] >= GOOD_BITS] or can
    bits = lambda c: min(c["bits"], c.get("kept_at") or 99)       # noqa: E731 - what Periscope keeps at 8 bits a weight is no better with 16 in the file
    best = lambda cs: max(top(cs), key=lambda c: (round(bits(c)), whole(c), bits(c), -c["size"] if c.get("kept_at") else c["size"]))       # noqa: E731
    least = lambda cs: min(top(cs), key=lambda c: c["size"])                                                              # noqa: E731
    memory_, drive = [c for c in good if c["fits"] == "memory"], [c for c in good if c["fits"] == "drive"]
    if some := [c for c in memory_ if c["room_to_train"]]:
        pick = best(some)
        if any(c["bits"] > pick["bits"] + 1 and c in top(some) for c in some):
            return pick["id"], "It fits in memory with room left to train it. A bigger file would be no better: Periscope keeps this kind of model at 8 bits a weight." + short
        return pick["id"], "The largest that fits in memory with room left to train it." + short
    if memory_:
        return least(memory_)["id"], "It fits in memory. Training it works too, but slowly: there is little room left beside it." + short
    if some := [c for c in drive if (c["tokens_per_second"] or [0, 1])[1] >= 1]:
        return least(some)["id"], ("None that still answers well fits in memory whole. This is the smallest, and so the fastest, of those: it is read from the "
                                   "drive as it goes.") + short
    if some := [c for c in can if c["fits"] == "memory" and c["bits"] >= 2]:
        return best(some)["id"], ("The best that fits in memory. It is made very small, so it answers less well than the bigger ones, but those would take "
                                  "seconds for every word.") + short
    return least(good)["id"], "None fits in memory. This is the smallest that still answers well; it takes seconds for every word." + short


# ==================================================================================================== all together
class Hub:
    """The sources, and what is remembered about them in `data_dir`/hub. `folder`: a function that says where models are downloaded to."""

    def __init__(self, data_dir, folder=None):
        self.dir, self.folder = Path(data_dir) / "hub", folder or default_folder
        self.sources = {"hf": HuggingFace(lambda: token()[0]), "docker": DockerHub(self.dir), "url": Link()}
        self.heads, self._known, self._lock, self._sums = _Heads(self.dir), {}, threading.Lock(), None

    def source(self, name: str):
        if name not in self.sources:
            raise HubError(f"There is no source “{name}”: only {', '.join(self.sources)}.")
        return self.sources[name]

    @staticmethod
    def check_name(source: str, repo: str) -> str:
        repo = str(repo or "").strip()
        if source == "url":
            if not re.match(r"https?://[^\s]+$", repo):
                raise HubError("That isn’t a link to a file.")
        elif not re.fullmatch(r"[A-Za-z0-9][\w.-]*(/[\w.-]*\w)?", repo, re.A) or ".." in repo:
            raise HubError(f"“{repo[:80]}” isn’t the name of a model: those look like owner/name.")
        return repo

    # ---------------------------------------------------------------------------------------------- search
    def search(self, q: str = "", source: str = "hf", kind: str = "gguf") -> dict:
        q, src = (q or "").strip()[:300], self.source(source)
        if named := understand(q):
            try:
                about = self.about(named["source"], named["repo"], named["revision"])
                card = {k: about.get(k) for k in ("source", "repo", "title", "downloads", "likes", "updated", "gated", "kinds", "by", "link")}
                choice = self._named(about, named)
                return {"models": [card], "exact": True, "choice": choice, "revision": named["revision"]}
            except HubError as e:
                if e.code != "missing" or named["source"] == "url" or re.match(r"https?://|hf\.co|huggingface\.co", q):
                    raise
                if named["source"] == source or source != "docker":
                    src, q = self.source(named["source"]), named["repo"].split("/")[-1] if named["source"] == "docker" else named["repo"]
        elif re.match(r"https?://", q):
            raise HubError("Periscope understands links to a model on Hugging Face or in Docker’s catalogue, and links to a .gguf file.")
        return {"models": src.search(q, "any" if kind == "any" else "gguf"), "exact": False, "choice": None, "revision": None}

    @staticmethod
    def _named(about: dict, named: dict) -> str | None:
        """The size that a pasted text means, by its id, another name of it, or one of its files."""
        want, file = (named.get("choice") or "").lower(), (named.get("file") or "").lower()
        for o in about["offers"]:
            if want and want in (o["id"].lower(), (o["quant"] or "").lower(), *(n.lower() for n in o["names"])):
                return o["id"]
            if file and any(f["name"].lower() == file for f in o["files"]):
                return o["id"]
        ends = [o["id"] for o in about["offers"] if want and re.search(rf"(^|[-_.]){re.escape(want)}$", o["id"], re.I)]
        return ends[0] if len(ends) == 1 else None

    # ---------------------------------------------------------------------------------------------- one model
    def about(self, source: str, repo: str, revision: str | None = None, again: bool = False) -> dict:
        """What the source says about a model: its files, put together to "offers"."""
        repo = self.check_name(source, repo)
        key = (source, repo, revision, bool(token()[0]) if source == "hf" else None)
        with self._lock:
            when, d = self._known.get(key, (0.0, None))
        if d is None or again or time.monotonic() - when > FRESH:
            d = self.source(source).about(repo, revision)
            with self._lock:
                self._known[key] = (time.monotonic(), d)
        return d

    def offer(self, source: str, repo: str, choice: str, revision: str | None = None, again: bool = False) -> tuple[dict, dict]:
        """(the model, the size of it that is called `choice`)."""
        about = self.about(source, repo, revision, again)
        o = next((o for o in about["offers"] if o["id"] == choice), None)
        if o is None and (cid := self._named(about, {"choice": choice})):
            o = next(o for o in about["offers"] if o["id"] == cid)
        if o is None:
            raise HubError(f"{repo} has no size “{choice}”" + (f": there are {', '.join(o['id'] for o in about['offers'][:12])}." if about["offers"] else "."), "missing")
        return about, o

    def address(self, source: str, repo: str, revision: str | None, f: dict) -> Address:
        return self.source(source).address(repo, revision, f)

    def model(self, source: str, repo: str, revision: str | None = None, total: float | None = None, device: str | None = None,
              patience: float = PATIENCE) -> dict:
        """One model with all its sizes, as GET /hub/model gives it. `total`, `device`: for another computer than this one."""
        about, until = self.about(source, repo, revision), time.monotonic() + patience
        heads, locked = self._heads(about, until)
        known = {o["id"]: Distant(self.paths(about, o), heads[o["id"]]) for o in about["offers"] if isinstance(heads.get(o["id"]), list)}
        with ThreadPoolExecutor(READERS) as pool:                 # the descriptions of the original weights, to be kept for `_original`
            for t in [pool.submit(self._small, about, f) for o in about["offers"] if o["kind"] == "safetensors" for f in o["files"] if self._described(f)]:
                t.exception()
        free, choices = self.free(), []
        for o in about["offers"]:
            size, paths = sum(f["size"] for f in o["files"]), self.paths(about, o)
            have = (at := self.where(about, o)) and str(at[0] if o["kind"] == "gguf" else at[0].parent)
            c = {"id": o["id"], "kind": o["kind"], "quant": o["quant"], "of": o["of"], "names": o["names"], "from": o.get("from"),
                 "files": [{k: f[k] for k in ("name", "size", "sha256")} for f in o["files"]], "size": size, "have": bool(have), "path": have}
            if o["kind"] == "gguf":
                like = next((x for x in about["offers"] if x["id"] in known and x["of"] == o["of"]), None)
                if isinstance(heads.get(o["id"]), HubError):          # its own file is damaged: nothing can be made of it
                    c.update(supported=False, why=str(heads[o["id"]]), fits="no", text=str(heads[o["id"]]), room_to_train=False, tokens_per_second=None, kept_at=None,
                             arch=None, n_params=None, bits=0.0, estimate=False)
                elif o["id"] in known:
                    c.update(judge(known[o["id"]], True, total, device))
                elif like:
                    c.update(judge(Distant(paths, heads[like["id"]], size / max(1, sum(f["size"] for f in like["files"]))), True, total, device), estimate=True)
                else:
                    c.update(judge(guessed(about["arch"], about["n_params"], size, o["quant"], paths), False, total, device))
            else:
                c.update(self._original(about, o, size, total, device))
            short = 0 if have else size + (1 << 28) - free if free is not None else 0
            c["disk"] = f"The drive has {_amount(free)} free, and this needs {_amount(size)}: {_amount(short)} too little." if short > 0 else None
            choices.append(c)
        choices.sort(key=lambda c: (c["kind"] != "gguf", c["n_params"] or 0 if len({x["of"] for x in choices}) > 1 else 0, c["size"]))
        pick, why_pick = recommend(choices)
        good = [c for c in choices if c["supported"]]
        first = good[0] if good else choices[0] if choices else None
        meta = next((known[c["id"]].meta for c in choices if c["id"] in known), {})
        out = {k: about.get(k) for k in ("source", "repo", "title", "about", "by", "link", "revision", "downloads", "likes", "updated", "gated", "kinds", "left_out", "from")}
        out.update(license=about["license"] or meta.get("general.license"), arch=about["arch"] or (first or {}).get("arch"), choices=choices,
                   supported=bool(good), why=None if good else first["why"] if first else self._nothing(about), recommended=pick, why_recommended=why_pick,
                   mmproj=[{k: f[k] for k in ("name", "size", "sha256")} for f in about["mmproj"]], memory=int(total or total_memory()), free=free,
                   folder=str(self.folder()), params=about["n_params"] or max((c["n_params"] or 0 for c in choices), default=0) or None,
                   context=about["context"] or meta.get(f"{meta.get('general.architecture')}.context_length"), locked=None if not out["gated"] else False if heads or not any(c["kind"] == "gguf" for c in choices) else None, access=None, ready_made=[])
        if locked:
            out["locked"] = True if locked.code in ("gated", "token") else out["locked"]
            out["access"] = {"text": str(locked), "code": locked.code, "steps": locked.steps, "link": locked.link}
        if source == "hf" and not any(c["kind"] == "gguf" for c in choices):
            try:
                out["ready_made"] = self.sources["hf"].made_from(about["repo"])
            except HubError:
                pass
        return out

    @staticmethod
    def _nothing(about: dict) -> str:
        if about["left_out"]:
            return f"There are only files for other programs here ({', '.join(about['left_out'])}). Periscope opens GGUF files and converts .safetensors files."
        return "There are no GGUF or .safetensors files here that make a model."

    def _heads(self, about: dict, until: float) -> tuple[dict, HubError | None]:
        """The headers of all GGUF sizes, read at the same time: ({id: [the header of each part], or what is wrong with it}, why none may
        be read). What isn't there when the time is up is missing."""
        where = f"{about['source']}:{about['repo']}:{about['revision']}"

        def read(f, like=None):
            if time.monotonic() > until and self.heads.kept(f, where) is None:
                return None
            try:
                return self.heads.read(self.address(about["source"], about["repo"], about["revision"], f), f, where, like)
            except HubError as e:
                return e
        bad = lambda got: isinstance(got, HubError) and got.code not in ("offline", "busy")                                  # noqa: E731
        # One of them whole, the others by comparison with it. Best is one that is known already, then the smallest.
        todo = sorted((o for o in about["offers"] if o["kind"] == "gguf"),
                      key=lambda o: (self.heads.kept(o["files"][0], where) is None, len(o["files"]), o["files"][0]["size"]))
        first, like = {}, None
        for o in todo:
            got = first[o["files"][0]["name"], o["id"]] = read(o["files"][0])
            if isinstance(got, HubError) and got.code in ("gated", "token", "offline", "busy", "trust"):
                return {}, got
            if isinstance(got, dict):
                like = got
                break
        rest = [(o, i, f) for o in todo for i, f in enumerate(o["files"]) if (f["name"], o["id"]) not in first]
        out = {o["id"]: [None] * len(o["files"]) for o in todo}
        for o in todo:
            out[o["id"]][0] = first.get((o["files"][0]["name"], o["id"]))
        with ThreadPoolExecutor(READERS) as pool:
            for (o, i, _), got in zip(rest, pool.map(lambda x: read(x[2], like if x[1] == 0 else None), rest)):
                out[o["id"]][i] = got
        wrong = {k: next(filter(bad, v)) for k, v in out.items() if any(map(bad, v))}
        return {**{k: v for k, v in out.items() if all(isinstance(x, dict) for x in v)}, **wrong}, None

    def _original(self, about: dict, o: dict, size: int, total, device) -> dict:
        """A model's original weights, which are made into a GGUF file first (convert.py says whether they can be)."""
        said = {}
        for f in filter(self._described, o["files"]):
            try:
                said[f["name"]] = self._small(about, f)
            except HubError:
                pass
        try:
            cfg = json.loads(said.get("config.json") or "{}")
        except ValueError:
            cfg = {}
        cfg = cfg if isinstance(cfg, dict) else {}
        inner = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
        from . import convert
        why, arch = None, convert.architecture(cfg)
        if cfg:                                                      # as if the model were here already, but with nothing in its big files
            with tempfile.TemporaryDirectory(prefix="periscope-") as t:
                for f in o["files"]:
                    p = Path(t, *safe_path(f["name"]).split("/"))
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(said.get(f["name"], b""))
                why = convert.why_not(t)
            try:
                arch = convert.arch_of(convert.converter(), arch) or arch
            except (RuntimeError, OSError, ValueError, KeyError):
                pass
        # 16 bits a weight is the rule; made smaller they are about 8.5 and 4.8.
        weights = sum(x["size"] for x in o["files"] if x["name"].endswith(".safetensors"))
        kind = str(cfg.get("dtype") or cfg.get("torch_dtype") or inner.get("dtype") or inner.get("torch_dtype") or "bfloat16").removeprefix("torch.")
        bits = 32 if kind == "float32" else 8 if isinstance(cfg.get("quantization_config"), dict) else 16
        n, budget = int(about["n_params"] or 8 * weights / bits), memory.budget(device, total)
        room = budget - memory.ahead(budget)
        fits = [(q, n * b / 8) for q, b in (("16 bits a weight", 16), ("Q8_0", 8.5), ("Q4_K_M", 4.8)) if n * b / 8 < room]
        text = "The original weights. Periscope makes a GGUF file from them, which needs room on the drive too. "
        text += (f"As {fits[0][0]} that is about {_amount(fits[0][1])} and fits in memory." if fits else
                 f"Even as Q4_K_M that is about {_amount(n * 0.6)}, more than fits in memory: it is then read from the drive as it goes.")
        return {"supported": why is None, "why": why, "fits": "memory" if fits else "drive", "text": why or text, "room_to_train": bool(fits), "tokens_per_second": None,
                "arch": arch, "n_params": n, "bits": float(bits), "estimate": True, "needs": "convert"}

    @staticmethod
    def _described(f: dict) -> bool:
        return f["name"] in ("config.json", "tokenizer_config.json")

    def _small(self, about: dict, f: dict) -> bytes:
        """A small file, kept by its checksum."""
        key = f["sha256"] or f.get("git")
        keep = self.dir / "small" / f"{key}.json" if key else None
        try:
            return keep.read_bytes() if keep else {}["no"]
        except (OSError, KeyError):
            pass
        data = self.address(about["source"], about["repo"], about["revision"], f).bytes(0, min(f["size"] or 1 << 20, 4 << 20))
        if keep and len(data) == f["size"]:
            _write(keep, data)
        return data

    # ---------------------------------------------------------------------------------------------- where it goes, and what is here
    def free(self) -> int | None:
        import shutil
        d = Path(self.folder())
        try:
            while not d.exists() and d != d.parent:
                d = d.parent
            return shutil.disk_usage(d).free
        except OSError:
            return None

    def place(self, about: dict, o: dict) -> Path:
        """The folder a model's files go to: <downloads>/<owner>/<repo>. Original weights come in many files with names that every model
        uses, so they get one of their own beside the .gguf files."""
        if about["source"] == "url":
            parts = ["links", _host(about["repo"])]
        else:
            parts = about["repo"].split("/") if "/" in about["repo"] else ["models", about["repo"]]
        if o["kind"] == "safetensors":
            tag = re.sub(r"(^|-)safetensors(?=-|$)", "", o["id"]).strip("-") if about["source"] == "docker" else ""
            if tag or any(x["kind"] == "gguf" for x in about["offers"]):
                parts[-1] += f"-{tag or 'original'}"
        return Path(self.folder(), *safe_path("/".join(parts)).split("/"))

    def paths(self, about: dict, o: dict) -> list[Path]:
        """Where each file of a size goes. Folders of its own that a repository keeps its GGUF files in are left out."""
        base = self.place(about, o)
        return [base / safe_path(f["name"] if o["kind"] == "safetensors" else PurePosixPath(f["name"].replace("\\", "/")).name) for f in o["files"]]

    def sums(self, new: dict | None = None) -> dict:
        """{path: checksum} of what was downloaded: a file can have the name and the size of another one."""
        with self._lock:
            if self._sums is None:
                try:
                    self._sums = {str(k): str(v) for k, v in json.loads((self.dir / "sums.json").read_text(encoding="utf-8")).items()}
                except (OSError, ValueError, AttributeError):
                    self._sums = {}
            if new:
                self._sums = {**{k: v for k, v in self._sums.items() if os.path.exists(k)}, **new}
                _write(self.dir / "sums.json", json.dumps(self._sums, indent=1).encode())
            return self._sums

    def where(self, about: dict, o: dict) -> list[Path] | None:
        """A model's files, if all of them are on this computer already: where Periscope puts them, or where other programs keep the
        same ones, which can be told by their checksums or by their names and sizes."""
        sums = self.sums()

        def all_there(paths):
            try:
                return all(p.is_file() and p.stat().st_size == f["size"] and sums.get(str(p), f["sha256"] or f["git"]) == (f["sha256"] or f["git"]) for p, f in zip(paths, o["files"]))
            except OSError:
                return False
        spots, gguf = [self.paths(about, o)], o["kind"] == "gguf"
        for d in known_model_folders():
            root = Path(d["path"])
            if d["label"] == "Hugging Face" and about["source"] == "hf" and about["revision"]:
                spots.append([root / f"models--{about['repo'].replace('/', '--')}" / "snapshots" / about["revision"] / f["name"] for f in o["files"]])
            elif gguf and about["source"] == "hf":
                spots.append([root / about["repo"] / PurePosixPath(f["name"]).name for f in o["files"]])
        return next((ps for ps in spots if all_there(ps)), None)


def data_home() -> Path:
    """Periscope's folder in the person's own: $PERISCOPE_DATA, else ~/.periscope (as packs/cloud_train.py has it)."""
    return Path(os.environ.get("PERISCOPE_DATA") or Path.home() / ".periscope").expanduser()


def default_folder() -> Path:
    return data_home() / "models"


# ==================================================================================================== the token
# Kept in the same file as the keys of the cloud providers (packs/cloud_train.py): credentials.json, which only its owner can read.
SECTION = "huggingface"


def _hf_home() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(os.path.expandvars(os.environ.get("HF_HOME") or str(Path(base) / "huggingface"))).expanduser()


def good_token(t) -> str | None:
    t = str(t or "").strip()
    return t if t and re.fullmatch(r"[\x21-\x7e]{8,400}", t) else None


def token() -> tuple[str | None, str | None]:
    """(the Hugging Face token, where it is from): "file" is the one typed in Periscope, "environment" HF_TOKEN, "huggingface" what
    Hugging Face's own tools have saved."""
    from .packs import cloud_train as CT
    try:
        kept = CT._read_credentials_file().get(SECTION)
    except Exception:  # noqa: BLE001 - a file that can't be read: as if there were none
        kept = None
    if isinstance(kept, dict) and (t := good_token(kept.get("HF_TOKEN"))):
        return t, "file"
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if t := good_token(os.environ.get(name)):
            return t, "environment"
    try:
        p = Path(os.path.expandvars(os.environ.get("HF_TOKEN_PATH") or str(_hf_home() / "token"))).expanduser()
        if p.stat().st_size < 1 << 14 and (t := good_token(p.read_text(encoding="utf-8"))):
            return t, "huggingface"
    except (OSError, ValueError):
        pass
    return None, None


def save_token(value: str | None):
    """Keep a token, or forget the one that was typed here (None)."""
    from .packs import cloud_train as CT
    t = good_token(value)
    if value and not t:
        raise HubError("That isn’t a token: it should be one word that starts with hf_. Copy it again as a whole.", "token")
    p = CT.credentials_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with CT._locked(p.parent / ".credentials.lock"):
        try:
            d = CT._read_credentials_file()
        except Exception:  # noqa: BLE001 - what is in it can't be read by anybody: start again
            d = {}
        d.pop(SECTION, None)
        if t:
            d[SECTION] = {"HF_TOKEN": t}
        _write(p, (json.dumps(d, indent=1) + "\n").encode(), 0o600)

