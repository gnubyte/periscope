"""A stand-in for Hugging Face, Docker Hub and their storage servers on 127.0.0.1, for hub_test.py. It answers as they do (hub.py says
which addresses, parameters, headers and fields that is), and does on request what goes wrong there: `trouble`.

    s = Stub(); s.hf["acme/Tiny-GGUF"] = Repo({"tiny-Q8_0.gguf": data}); s.start(); … s.stop()
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, unquote, urlsplit


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def git(b: bytes) -> str:
    return hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()


class Repo:
    """One on Hugging Face. files: {path: bytes}. `info`: fields its description has besides the usual ones (None takes one away)."""

    def __init__(self, files: dict, gated=False, private=False, info: dict | None = None, commit: str = "c" * 40):
        self.files, self.gated, self.private, self.info, self.commit = files, gated, private, info or {}, commit


class Stub:
    def __init__(self):
        self.hf: dict[str, Repo] = {}
        self.docker: dict[str, dict[str, dict]] = {}      # {"smol": {tag: manifest}}
        self.blobs: dict[str, bytes] = {}
        self.web: dict[str, tuple[bytes, str]] = {}       # {path: (bytes, ETag)}: plain links
        self.moved: dict[str, str] = {}                   # renamed on Hugging Face
        self.token = "hf_" + "t" * 30
        self.seen: list[dict] = []                        # every request: {"server", "path", "query", "headers", "sent"}
        self.trouble: list = []                           # functions (request, handler) -> True if they have answered it
        self.speed, self.ranges, self.expand, self.damage = None, True, True, 0
        self.tickets: dict[str, tuple] = {}               # what a signed address is good for: {ticket: (bytes, until)}
        self.lock = threading.Lock()

    # ------------------------------------------------------------------------------------------------ what is there
    def push(self, name: str, tag: str, files: list, age: int = 1, notes: dict | None = None):
        """Put a model in ai/<name>. files: [(name or None, bytes, media type)]."""
        layers = []
        for called, data, kind in files:
            self.blobs[f"sha256:{sha(data)}"] = data
            layers.append({"mediaType": kind, "size": len(data), "digest": f"sha256:{sha(data)}", "annotations": {"org.cncf.model.filepath": called} if called else {}})
        m = {"schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json", "config": {"digest": "sha256:" + "0" * 64}, "layers": layers, "annotations": notes or {}}
        self.docker.setdefault(name, {})[tag] = {"manifest": m, "digest": f"sha256:{sha(json.dumps(m).encode())}", "size": sum(len(d) for _, d, _ in files),
                                                 "updated": f"2026-12-{age:02d}T00:00:00Z"}

    def start(self):
        def handler(server):
            class H(BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"
                stub, name = self, server

                def log_message(self, *a):
                    pass

                def do_GET(self):
                    self.stub._answer(self)
            return H
        class Server(ThreadingHTTPServer):
            daemon_threads, lines = True, []

            def process_request(self, request, client_address):
                self.lines.append(request)
                super().process_request(request, client_address)

            def handle_error(self, request, client_address):
                pass                                              # somebody hung up: that is what these tests are about
        # One computer under two names: what is sent to one of them must not go to the other. (Windows looks for "localhost" at
        # ::1 first and takes two seconds to find nobody there, for every connection; a Mac has no 127.0.0.2.)
        other = "127.0.0.2" if os.name == "nt" else "localhost"
        self.servers = [Server((h, 0), handler(n)) for n, h in (("hub", "127.0.0.1"), ("cdn", other if os.name == "nt" else "127.0.0.1"))]
        for s in self.servers:
            threading.Thread(target=s.serve_forever, args=(0.05,), daemon=True).start()
        self.url, self.cdn = f"http://127.0.0.1:{self.servers[0].server_port}", f"http://{other}:{self.servers[1].server_port}"
        return self

    def stop(self):
        for s in self.servers:
            s.shutdown()
            s.server_close()
            for line in s.lines:                                  # those that are kept open for the next request as well
                try:
                    line.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def asked(self, pattern: str, server: str | None = None) -> list[dict]:
        with self.lock:
            return [r for r in self.seen if re.search(pattern, r["path"]) and server in (None, r["server"])]

    # ------------------------------------------------------------------------------------------------ answers
    def _answer(self, h):
        p = urlsplit(h.path)
        r = {"server": h.name, "path": unquote(p.path), "query": parse_qsl(p.query), "headers": {k.lower(): v for k, v in h.headers.items()}, "sent": 0}
        with self.lock:
            self.seen.append(r)
            wrong = list(self.trouble)
        try:
            for t in wrong:
                if t(r, h):
                    return
            if h.name == "cdn":
                return self._cdn(r, h)
            for start, answer in (("/api/", self._api), ("/v2/namespaces/", self._catalogue), ("/token", self._key), ("/v2/ai/", self._registry), ("/web/", self._link)):
                if r["path"].startswith(start):
                    return answer(r, h)
            return self._resolve(r, h)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            h.close_connection = True

    def say(self, h, status: int, body=b"", **headers):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        h.send_response(status)
        for k, v in {"Content-Type": "application/json", **{k.replace("_", "-"): v for k, v in headers.items()}, "Content-Length": len(body)}.items():
            h.send_header(k, str(v))
        h.end_headers()
        h.wfile.write(body)

    def _may(self, r, h, repo: str) -> Repo | None:
        """The repository, if this request may see it; else it is refused, as Hugging Face does."""
        given = r["headers"].get("authorization")
        if given and given != f"Bearer {self.token}":
            self.say(h, 401, {"error": "Invalid credentials in Authorization header"}, X_Error_Message="Invalid credentials in Authorization header")
            return None
        x = self.hf.get(repo)
        if x is None or (x.private and not given):
            self.say(h, 401 if not given else 404, {"error": "Repository not found"}, X_Error_Code="RepoNotFound", X_Error_Message="Repository not found")
            return None
        return x

    def _info(self, name: str, x: Repo, wanted=None) -> dict:
        kinds = [k for k in ("gguf", "safetensors") if any(f.endswith("." + k) for f in x.files)]
        d = {"_id": "1", "id": name, "modelId": name, "author": name.split("/")[0], "sha": x.commit, "downloads": 1000 + len(name), "likes": 7, "gated": x.gated,
             "private": x.private, "disabled": False, "lastModified": "2026-12-01T10:00:00.000Z", "createdAt": "2026-11-01T10:00:00.000Z", "pipeline_tag": "text-generation",
             "tags": [*kinds, "license:mit", "en"], "cardData": {"license": "mit"}, **x.info}
        d = {k: v for k, v in d.items() if v is not None}
        return d if wanted is None else {k: v for k, v in d.items() if k in ("_id", "id", "modelId", *wanted)}

    def _files(self, x: Repo):
        for name, data in x.files.items():
            big = len(data) > 20000 or name.endswith((".gguf", ".safetensors"))
            yield name, data, {"sha256": sha(data), "size": len(data), "pointerSize": 134} if big else None

    def _api(self, r, h):
        path, q = r["path"], r["query"]
        if path == "/api/whoami-v2":
            good = r["headers"].get("authorization") == f"Bearer {self.token}"
            return self.say(h, 200 if good else 401, {"name": "somebody"} if good else {"error": "Invalid credentials in Authorization header"})
        if path == "/api/models":
            want, words = [v for k, v in q if k == "expand"], dict(q).get("search", "").lower().split()
            if want and not self.expand:
                return self.say(h, 400, {"error": '"expand" must be one of …'})
            hits, filters = [], [v for k, v in q if k == "filter"]
            for name, x in self.hf.items():
                d = self._info(name, x)
                if not x.private and all(w in name.lower() for w in words) and all(f in d.get("tags", []) + [d.get("pipeline_tag")] for f in filters):
                    hits.append(self._info(name, x, want) if want else d)
            return self.say(h, 200, hits[:int(dict(q).get("limit", 1000))])
        m = re.match(r"/api/models/([^/]+(?:/[^/]+)?)(?:/(revision|tree)/(.+))?$", path)
        name = self.moved.get(m.group(1))
        if name:
            return self.say(h, 307, b"", Location=f"/api/models/{name}?{urlsplit(h.path).query}")
        name = m.group(1)
        x = self._may(r, h, name)
        if x is None:
            return
        if m.group(3) not in (None, "main", x.commit):
            return self.say(h, 404, {"error": "Invalid rev id"}, X_Error_Code="RevisionNotFound")
        if m.group(2) == "tree":                                  # in pages of two
            rows = [{"type": "file", "path": f, "size": len(d), "oid": git(d), **({"lfs": {"oid": lfs["sha256"], "size": lfs["size"], "pointerSize": 134}} if lfs else {})}
                    for f, d, lfs in self._files(x)] + [{"type": "directory", "path": "folder", "size": 0, "oid": "0" * 40}]
            at = int(dict(q).get("cursor", 0))
            more = {"Link": f'<{self.url}/api/models/{name}/tree/{x.commit}?recursive=true&cursor={at + 2}>; rel="next"'} if at + 2 < len(rows) else {}
            return self.say(h, 200, rows[at:at + 2], **more)
        d = self._info(name, x)
        if "siblings" not in x.info:
            sizes = dict(q).get("blobs") == "true"
            d["siblings"] = [{"rfilename": f, **({"size": len(b), "blobId": git(b), **({"lfs": lfs} if lfs else {})} if sizes else {})} for f, b, lfs in self._files(x)]
        self.say(h, 200, d)

    def _resolve(self, r, h):
        m = re.match(r"/([^/]+/[^/]+)/resolve/([^/]+)/(.+)$", r["path"])
        if not m:
            return self.say(h, 404, b"no such page")
        x = self._may(r, h, m.group(1))
        if x is None:
            return
        if x.gated and "authorization" not in r["headers"]:
            why = f"Access to model {m.group(1)} is restricted. You must have access to it and be authenticated to access it. Please log in."
            return self.say(h, 401, why.encode(), X_Error_Code="GatedRepo", X_Error_Message=why)
        if x.gated and x.gated != "accepted":
            return self.say(h, 403, b"", X_Error_Code="GatedRepo", X_Error_Message="Access to this model is restricted and you are not in the authorized list.")
        if m.group(2) not in ("main", x.commit):
            return self.say(h, 404, b"", X_Error_Code="RevisionNotFound")
        data = x.files.get(m.group(3))
        if data is None:
            return self.say(h, 404, b"Entry not found", X_Error_Code="EntryNotFound", X_Error_Message="Entry not found")
        if len(data) <= 20000 and not m.group(3).endswith((".gguf", ".safetensors")):
            return self.bytes(r, h, data, ETag=f'"{git(data)}"')
        self.say(h, 302, b"Found", Location=self.ticket(data), X_Repo_Commit=x.commit, X_Linked_Size=len(data), X_Linked_Etag=f'"{sha(data)}"')

    def ticket(self, data: bytes, good_for: float = 3600) -> str:
        with self.lock:
            t = f"t{len(self.tickets)}"
            self.tickets[t] = data, time.monotonic() + good_for
        return f"{self.cdn}/store/{t}?signature={t}"

    def _cdn(self, r, h):
        data, until = self.tickets.get(r["path"].split("/")[-1], (b"", 0))
        if time.monotonic() > until:
            return self.say(h, 403, b"<Error><Code>AccessDenied</Code><Message>Request has expired</Message></Error>", Content_Type="application/xml")
        self.bytes(r, h, data)

    def _link(self, r, h):
        if r["path"] not in self.web:
            return self.say(h, 404, b"")
        data, mark = self.web[r["path"]]
        self.bytes(r, h, data, **({"ETag": mark} if mark else {}))

    def bytes(self, r, h, data: bytes, **headers):
        m = re.match(r"bytes=(\d+)-(\d*)$", r["headers"].get("range", "")) if self.ranges else None
        a, b = (int(m.group(1)), min(len(data), int(m.group(2) or len(data)) + 1)) if m else (0, len(data))
        if a >= len(data) and m:
            return self.say(h, 416, b"", Content_Range=f"bytes */{len(data)}")
        h.send_response(206 if m else 200)
        for k, v in {"Content-Type": "application/octet-stream", "Accept-Ranges": "bytes" if self.ranges else "none", **headers, "Content-Length": b - a,
                     **({"Content-Range": f"bytes {a}-{b - 1}/{len(data)}"} if m else {})}.items():
            h.send_header(k, str(v))
        h.end_headers()
        step = 1 << 16
        for i in range(a, b, step):
            chunk = data[i:min(b, i + step)]
            if self.damage > 0 and i <= len(data) // 2 < i + step:
                self.damage -= 1
                chunk = bytes(len(chunk))
            h.wfile.write(chunk)
            r["sent"] += len(chunk)
            if self.speed:
                time.sleep(len(chunk) / self.speed)

    # ------------------------------------------------------------------------------------------------ Docker Hub
    def _catalogue(self, r, h):
        m, q = re.match(r"/v2/namespaces/ai/repositories(?:/([^/]+)(/tags)?)?$", r["path"]), dict(r["query"])
        row = lambda n: {"name": n, "namespace": "ai", "pull_count": 100 * len(n), "star_count": 3, "last_updated": "2026-12-01T00:00:00Z", "description": f"All about {n}",       # noqa: E731
                         "is_private": False, "media_types": ["application/vnd.docker.ai.model.config.v0.1+json"]}
        if m and not m.group(1):
            if int(q.get("page", 1)) > 1:
                return self.say(h, 400, {"message": "pagination offset too large for anonymous requests; sign in to page further"})
            names = sorted(self.docker, reverse=q.get("ordering", "").startswith("-"))[:min(100, int(q.get("page_size", 10)))]
            return self.say(h, 200, {"count": len(self.docker), "next": None, "results": [row(n) for n in names]})
        if not m or m.group(1) not in self.docker:
            return self.say(h, 404, {"message": "object not found"})
        if not m.group(2):
            return self.say(h, 200, row(m.group(1)))
        tags = [{"name": t, "digest": x["digest"], "full_size": x["size"], "last_updated": x["updated"], "tag_status": "active"} for t, x in self.docker[m.group(1)].items()]
        at, n = int(q.get("page", 1)), 3                          # in pages of three
        more = f"{self.url}/v2/namespaces/ai/repositories/{m.group(1)}/tags?page={at + 1}" if at * n < len(tags) else None
        self.say(h, 200, {"count": len(tags), "next": more, "results": tags[(at - 1) * n:at * n]})

    def _key(self, r, h):
        self.say(h, 200, {"token": "key-" + dict(r["query"])["scope"], "expires_in": 300, "issued_at": "2026-12-01T00:00:00Z"})

    def _registry(self, r, h):
        m = re.match(r"/v2/ai/([^/]+)/(manifests|blobs)/(.+)$", r["path"])
        name, what, ref = m.groups()
        if r["headers"].get("authorization") != f"Bearer key-repository:ai/{name}:pull" or name not in self.docker:
            return self.say(h, 401, {"errors": [{"code": "UNAUTHORIZED", "message": "authentication required"}]}, WWW_Authenticate='Bearer realm="…"')
        if what == "manifests":
            x = next((x for t, x in self.docker[name].items() if ref in (t, x["digest"])), None)
            return self.say(h, 200, x["manifest"], Docker_Content_Digest=x["digest"]) if x else self.say(h, 404, {"errors": [{"code": "MANIFEST_UNKNOWN"}]})
        data = self.blobs.get(ref)
        if data is None:
            return self.say(h, 404, {"errors": [{"code": "BLOB_UNKNOWN"}]})
        self.say(h, 307, b"", Location=self.ticket(data))

