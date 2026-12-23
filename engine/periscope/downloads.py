"""Bringing models here (hub.py knows what there is and where its bytes are; routes_hub.py is the way in for the screens).

    D = Downloads(hub, "/data/folder")
    D.start()                                            # goes on with what was running when Periscope was closed
    did = D.add("docker", "ai/smollm2", "135m-q4_K_M")
    D.list()                                             # [{"id", "state", "done", "size", "speed", "left", "error", "path", …}]
    D.pause(did); D.resume(did); D.remove(did)

A download runs beside everything else and outlives the program: what has arrived is in files next to where the model will be
(name.gguf.<id>.part, which the model picker doesn't list), and which bytes those are is in data_dir/downloads/<id>.json. That is
written only after the bytes themselves are on the drive, so it never promises more than there is.

A big file comes over several connections, each fetching a piece of it at a time; pieces are taken in order, because some drives
fill the space up to a far-off piece with zeros first. When all is here the checksums are compared, and only then do the files get
their names, all of them at once: the picker never sees half a model.

A connection that breaks off is no error: it is tried again, for as long as it takes. States: "waiting" (two run at a time),
"running", "checking", "paused", "failed" (with what to do about it; resume() tries again) and "done".
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import secrets
import shutil
import ssl
import threading
import time
from collections import deque
from pathlib import Path

import httpx

from . import hub as H
from .hub import HubError

AT_ONCE = 2                       # downloads at the same time; the others wait
CONNECTIONS = 6                   # for one download
PIECE = 32 << 20                  # what one connection fetches at a time
SHARE = 4 << 20                   # a piece with at least twice this left is shared with a connection that has nothing to do
SAVE = 2.0                        # seconds between two savings of what has arrived
WAITS = (1, 2, 4, 8, 15, 30)      # seconds until a lost connection is tried again
SPARE = 1 << 28                   # what is left free on the drive
STATES = ("waiting", "running", "checking", "paused", "failed", "done")


# ==================================================================================================== stretches of a file
def add(have: list, a: int, b: int):
    """Put the bytes a…b into `have`, a sorted list of [start, stop] that don't touch."""
    if b <= a:
        return
    new = []
    for s, e in have:
        if e < a or s > b:
            new.append([s, e])
        else:
            a, b = min(a, s), max(b, e)
    new.append([a, b])
    have[:] = sorted(new)


def gap(busy: list, size: int) -> tuple | None:
    """The first stretch of a file that isn't in any of `busy`."""
    at = 0
    for s, e in sorted(busy):
        if s > at:
            return at, s
        at = max(at, e)
    return (at, size) if at < size else None


def amount(have: list) -> int:
    return sum(e - s for s, e in have)


class _Piece:
    def __init__(self, f: dict, at: int, stop: int):
        self.f, self.at, self.stop = f, at, stop


class _Run:
    """One download while it runs. Its connections share `lock`; `stop` ends them, `wake` tells the thread that runs it all."""

    def __init__(self, d: dict):
        self.d, self.lock, self.stop, self.wake = d, threading.RLock(), threading.Event(), threading.Event()
        self.error: Exception | None = None
        self.pieces: list[_Piece] = []
        self.addresses: dict[str, H.Address] = {}
        self.limit, self.again, self.fails, self.note, self.hold, self.calm = CONNECTIONS, 0.0, 0, None, False, 0.0
        self.speed, self.saved, self.checked, self.dirty = deque(maxlen=40), 0.0, 0, set()
        self.threads: list[threading.Thread] = []

    # ---------------------------------------------------------------------------------------- what to fetch next
    def take(self) -> _Piece | None:
        with self.lock:
            if self.stop.is_set() or self.error or self.hold or len(self.pieces) >= self.limit or time.monotonic() < self.again:
                return None
            for f in self.d["files"]:
                if f["done"]:
                    continue
                mine = [p for p in self.pieces if p.f is f]
                if f.get("whole"):                                   # a server that sends files only as a whole: one connection, from the start
                    if mine or amount(f["have"]) >= f["size"]:
                        continue
                    f["have"] = []
                    p = _Piece(f, 0, f["size"])
                elif g := gap(f["have"] + [[p.at, p.stop] for p in mine], f["size"]):
                    p = _Piece(f, g[0], min(g[1], g[0] + PIECE))
                else:
                    continue
                self.pieces.append(p)
                return p
            slow = max((p for p in self.pieces if not p.f.get("whole")), key=lambda p: p.stop - p.at, default=None)
            if slow is None or slow.stop - slow.at < 2 * SHARE:
                return None
            half = slow.at + (slow.stop - slow.at) // 2
            p = _Piece(slow.f, half, slow.stop)
            slow.stop = half
            self.pieces.append(p)
            return p

    def came(self, n: int):
        """n bytes have arrived."""
        now = time.monotonic()
        self.fails, self.note = 0, None
        if self.limit < CONNECTIONS and now > self.calm:             # a server that was busy has let us in for a while: one more
            self.limit, self.calm = self.limit + 1, now + 60
        if self.speed and now - self.speed[-1][0] < 0.25:
            self.speed[-1][1] += n
        else:
            self.speed.append([now, n])

    def rate(self) -> float | None:
        """Bytes a second over the last seconds."""
        with self.lock:
            now = time.monotonic()
            last = [s for s in self.speed if now - s[0] < 8]
        return sum(n for _, n in last[1:]) / max(0.25, now - last[0][0]) if len(last) > 1 else 0.0 if self.speed else None


# ==================================================================================================== errors of the drive
def _drive_trouble(e: OSError, path: Path) -> HubError:
    full, big = {errno.ENOSPC, getattr(errno, "EDQUOT", -1)}, errno.EFBIG
    if e.errno in full or getattr(e, "winerror", None) in (39, 112):
        return HubError("The drive is full. Make some room, then go on with the download: what is here already is kept.", "disk")
    if e.errno == big or getattr(e, "winerror", None) == 223:
        return HubError("This drive can’t hold files this big: it is formatted as FAT32, which ends at 4 GB. Choose another folder for downloads.", "disk")
    if e.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
        return HubError(f"Periscope isn’t allowed to write in {path}. Choose another folder for downloads, or allow it in the system’s settings.", "disk")
    if e.errno in (errno.ENOENT, errno.EIO, errno.ENODEV, errno.ENXIO, errno.ENOTDIR):
        return HubError(f"The folder {path} can’t be reached. If it is on another drive: is that connected?", "disk")
    return HubError(f"Writing to {path} failed: {e.strerror or e}.", "disk")


def _rename(a: Path, b: Path):
    for wait in (0.1, 0.3, 1.0, 2.0, None):                          # on Windows a virus scanner may still be looking at it
        try:
            os.replace(a, b)
            return
        except PermissionError:
            if wait is None or os.name != "nt":
                raise
            time.sleep(wait)


class _Alone:
    """So that two Periscopes with the same data folder don't both run its downloads: a file the system locks for one of them, and
    unlocks when that ends, however it ends."""

    def __init__(self, path: Path):
        self.path, self.f = path, None

    def take(self) -> bool:
        if self.f is not None:
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        f = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            f.close()
            if e.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                return False
            return True                                             # a drive that knows no locks
        self.f = f
        return True

    def give_back(self):
        if self.f is not None:
            self.f.close()
            self.f = None


# ==================================================================================================== the downloads
class Downloads:
    """`ready(d)`: called when a download that was asked for with open=True is there. `forbid(paths)`: a reason why these files mustn't be
    deleted now, or None."""

    def __init__(self, hub: H.Hub, data_dir, ready=None, forbid=None):
        self.hub, self.dir, self.ready, self.forbid = hub, Path(data_dir) / "downloads", ready or (lambda d: None), forbid or (lambda paths: None)
        self.lock, self.all, self.runs, self.alone, self.on = threading.RLock(), {}, {}, _Alone(self.dir / ".lock"), False

    # ---------------------------------------------------------------------------------------- from outside
    def start(self) -> bool:
        """Read what there is and go on with what was running. False if another Periscope is at it."""
        with self.lock:
            if self.on:
                return True
            if not self.alone.take():
                return False
            self.all, self.on = self._read(), True
            for d in self.all.values():
                if d["state"] in ("running", "checking"):
                    d["state"] = "waiting"
            self._next()
            return True

    def stop(self, wait: float = 5.0):
        """Before the program ends. What was running goes on at the next start()."""
        with self.lock:
            runs, self.on = list(self.runs.values()), False
        for r in runs:
            r.stop.set()
            r.wake.set()
        until = time.monotonic() + wait
        for r in runs:
            r.main.join(max(0.0, until - time.monotonic()))
        self.alone.give_back()

    def _mine(self):
        if not self.start():
            raise HubError("Periscope is open a second time, and the downloads are run by the other one. Use that one, or close it.")

    def _get(self, did: str) -> dict:
        d = self.all.get(str(did))
        if d is None:
            raise HubError("That download isn’t in the list any more.", "missing")
        return d

    def list(self) -> list[dict]:
        """All downloads, the newest first."""
        if not self.start():                                         # another Periscope runs them: what it has saved
            return [self._shown(d) for d in sorted(self._read().values(), key=lambda d: d["created"], reverse=True)]
        with self.lock:
            return [self._shown(d) for d in sorted(self.all.values(), key=lambda d: d["created"], reverse=True)]

    def add(self, source: str, repo: str, choice: str, open: bool = False, revision: str | None = None, asked=None) -> dict:
        """Start one: {"id", "state"}. The same one twice is one. `asked` is for `ready`, which finds it in the download."""
        self._mine()
        about, o = self.hub.offer(source, repo, str(choice or ""), revision)
        with self.lock:
            if twin := self._twin(about, o, open, asked):
                return twin
        d = {"version": 1, "id": secrets.token_hex(5), "source": about["source"], "repo": about["repo"], "title": about.get("title"), "revision": about["revision"],
             "choice": o["id"], "kind": o["kind"], "open": bool(open), "created": time.time(), "finished": None, "state": "waiting", "error": None, "ours": True,
             "asked": asked}
        d["files"] = [self._file(f, p) for f, p in zip(o["files"], self.hub.paths(about, o))]
        d["folder"] = str(self.hub.place(about, o))
        if here := self.hub.where(about, o):                         # nothing to fetch: it is on this computer already
            for f, p in zip(d["files"], here):
                f.update(path=str(p), done=True, named=True, theirs=True)
            d.update(state="done", ours=False, finished=time.time(), folder=str(here[0].parent), path=str(here[0] if o["kind"] == "gguf" else here[0].parent))
        else:
            self._sizes(about, d)
            self._room(d)
        with self.lock:
            if twin := self._twin(about, o, open, asked):            # pressed twice
                return twin
            if not here:
                self._apart(d)
            self.all[d["id"]] = d
            self._save(d)
            self._next()
        if here:
            self._told(d)
        return {"id": d["id"], "state": d["state"]}

    def _twin(self, about: dict, o: dict, open: bool, asked) -> dict | None:
        """The same download, if it is in the list already. (Called with the lock.)"""
        for d in list(self.all.values()):
            if (d["source"], d["repo"], d["choice"]) != (about["source"], about["repo"], o["id"]):
                continue
            if d["state"] == "done" and not self._still_there(d):    # somebody deleted the model since
                self._forget(d["id"])
                continue
            d.update(open=bool(open), asked=asked)
            if d["state"] in ("paused", "failed"):
                self.resume(d["id"])
            elif d["state"] == "done":
                self._told(d)
            return {"id": d["id"], "state": d["state"]}
        return None

    def pause(self, did: str) -> dict:
        self._mine()
        with self.lock:
            d = self._get(did)
            if d["state"] in ("waiting", "running", "checking"):
                self._halt(d, "paused")
            return self._shown(d)

    def resume(self, did: str) -> dict:
        self._mine()
        with self.lock:
            d = self._get(did)
            if d["state"] in ("paused", "failed"):
                d.update(state="waiting", error=None)
                for f in d["files"]:
                    f["bad"] = 0
                self._save(d)
                self._next()
            return self._shown(d)

    def remove(self, did: str, files: bool = False) -> dict:
        """Take one off the list. What isn't complete is deleted; a model that is here stays unless `files`."""
        self._mine()
        with self.lock:
            d = self._get(did)
            whole = [Path(f["path"]) for f in d["files"]] if d["state"] == "done" else []
            if files and whole:
                if not d["ours"]:
                    raise HubError("Periscope didn’t download this one: it was here already. Delete it in the program it belongs to.")
                if why := self.forbid(whole):
                    raise HubError(why)
            run = self.runs.get(did)
            self._halt(d, "removed")
            self._forget(did)

        def clean():
            for t in ([run.main, *run.threads] if run else []):
                t.join(60)
            for f in d["files"]:
                away = ([] if f.get("theirs") else [f["path"]] if files else []) if whole else [f.get("part"), f["path"] if f.get("named") and not f.get("theirs") else None]
                for p in filter(None, away):
                    try:
                        Path(p).unlink(missing_ok=True)
                    except OSError:
                        pass
            if not whole or files:
                self._tidy(d)
        if run and not whole:                                        # its connections may take a while to notice
            threading.Thread(target=clean, daemon=True, name="hub-clean").start()
        else:
            clean()
        return {"id": did, "removed": True, "files": bool(files and whole)}

    def _forget(self, did: str):
        self.all.pop(did, None)
        self._json(did).unlink(missing_ok=True)

    # ---------------------------------------------------------------------------------------- what is kept on the drive
    def _json(self, did: str) -> Path:
        return self.dir / f"{did}.json"

    @staticmethod
    def _file(f: dict, p: Path) -> dict:
        return {**{k: f.get(k) for k in ("name", "size", "sha256", "git", "at", "mark")}, "path": str(p), "have": [], "done": False}

    def _read(self) -> dict:
        out = {}
        for p in self.dir.glob("*.json"):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if d.get("version") == 1 and d["id"] == p.stem and d["state"] in STATES and all({"path", "have", "size", "done"} <= f.keys() for f in d["files"]):
                    out[d["id"]] = d
            except (OSError, ValueError, KeyError, AttributeError, TypeError):
                continue                                             # one that is damaged mustn't stop the others
        return out

    def _save(self, d: dict, run: _Run | None = None):
        """Write down what has arrived, after making sure that it is on the drive."""
        with run.lock if run else self.lock:
            text = {**d, "files": [{**f, "have": [list(x) for x in f["have"]]} for f in d["files"]]}
            dirty = list(run.dirty) if run else []
            if run:
                run.dirty.clear()
        for p in dirty:
            try:
                with open(p, "r+b") as fh:
                    os.fsync(fh.fileno())
            except FileNotFoundError:
                pass
        with self.lock:
            if self.all.get(d["id"]) is d:                           # and not removed meanwhile
                H._write(self._json(d["id"]), json.dumps(text, indent=1).encode(), 0o600)

    def _shown(self, d: dict) -> dict:
        run = self.runs.get(d["id"])
        size, done = sum(f["size"] for f in d["files"]), sum(f["size"] if f["done"] else amount(f["have"]) for f in d["files"])
        speed = run.rate() if run and d["state"] == "running" else None
        e, wait = d["error"] or {}, max(0, round(run.again - time.monotonic())) if run and run.note else 0
        return {**{k: d[k] for k in ("id", "source", "repo", "title", "choice", "kind", "state", "folder", "open", "created", "finished")},
                "done": done, "size": size, "speed": round(speed) if speed is not None else None, "left": round((size - done) / speed, 1) if speed else None,
                "checked": run.checked if run and d["state"] == "checking" else None, "error": e.get("text"), "code": e.get("code"), "steps": e.get("steps") or [],
                "note": (run.note + (f" Trying again in {wait} seconds." if wait else " Trying again.")) if run and run.note and d["state"] == "running" else None,
                "path": d.get("path") if d["state"] == "done" else None, "ours": d["ours"], "files": len(d["files"])}

    def _still_there(self, d: dict) -> bool:
        try:
            return all(Path(f["path"]).stat().st_size == f["size"] for f in d["files"])
        except OSError:
            return False

    def _tidy(self, d: dict):
        """Folders that were made for a download and are empty now."""
        top, p = Path(self.hub.folder()), Path(d["folder"])
        while p != top and top in p.parents:
            try:
                p.rmdir()
            except OSError:
                return
            p = p.parent

    # ---------------------------------------------------------------------------------------- before it starts
    def _sizes(self, about: dict, d: dict):
        """A file whose size the source didn't tell: ask where it is."""
        for f in d["files"]:
            if not f["size"]:
                try:
                    r = self.hub.address(about["source"], about["repo"], about["revision"], f).get(0, 1)
                except HubError as e:
                    if e.code == "changed":                          # not even one byte: it is empty
                        continue
                    raise
                try:
                    m = re.search(r"/(\d+)\s*$", r.headers.get("content-range") or "")
                    f["size"] = int(m.group(1)) if m else int(r.headers.get("content-length") or 0) if r.status_code == 200 else 0
                finally:
                    r.close()

    def _missing(self, d: dict) -> int:
        return sum(f["size"] - amount(f["have"]) for f in d["files"] if not f["done"])

    def _room(self, d: dict):
        """A HubError if the drive hasn't enough room for what is still to come, of this download and of those that are running."""
        there = Path(d["folder"])
        while not there.exists() and there != there.parent:
            there = there.parent
        try:
            free, dev = shutil.disk_usage(there).free, there.stat().st_dev
        except OSError as e:
            raise _drive_trouble(e, Path(d["folder"])) from None
        others = 0
        with self.lock:
            for x in self.all.values():
                if x is not d and x["id"] in self.runs:
                    p = Path(x["folder"])
                    others += self._missing(x) if p.exists() and p.stat().st_dev == dev else 0
        need = self._missing(d)
        if need + others + SPARE > free:
            also = f", and {H._amount(others)} more are on their way" if others else ""
            raise HubError(f"There isn’t enough room on the drive. This needs {H._amount(need)}{also}; {H._amount(max(0, free))} are free. Make "
                           f"{H._amount(need + others + SPARE - free)} more room, or choose a smaller size or another folder.", "disk")

    def _apart(self, d: dict):
        """A folder of its own for a download if another one is putting a file of the same name in the same place."""
        others = {f["path"] for x in self.all.values() if x is not d and x["state"] != "done" for f in x["files"]}
        self._elsewhere(d, lambda f: f["path"] in others)

    @staticmethod
    def _elsewhere(d: dict, taken):
        base = Path(d["folder"])
        for i in range(1, 100):
            if not any(taken(f) for f in d["files"]):
                return
            name = H.safe_path(re.sub(r"[/\\]", "-", d["choice"])) + ("" if i == 1 else f"-{i}")
            for f in d["files"]:
                f["path"] = str(base / name / Path(f["path"]).relative_to(d["folder"]))
            d["folder"] = str(base / name)
            for f in d["files"]:
                f.pop("compared", None)
                if f.get("theirs"):                                  # it was taken as it lies in the other folder; here it has to come too
                    f.update(done=False, named=False, theirs=False)

    # ---------------------------------------------------------------------------------------- running
    def _next(self):
        """Start what is waiting, as far as there is room for it. (Called with the lock.)"""
        for d in sorted(self.all.values(), key=lambda d: d["created"]):
            if not self.on or len(self.runs) >= AT_ONCE:
                return
            if d["state"] == "waiting" and d["id"] not in self.runs:
                run = self.runs[d["id"]] = _Run(d)
                d["state"] = "running"
                run.main = threading.Thread(target=self._main, args=(run,), daemon=True, name=f"hub-{d['id']}")
                run.main.start()

    def _halt(self, d: dict, state: str):
        run = self.runs.get(d["id"])
        d["state"] = state
        if run:
            run.stop.set()
            run.wake.set()
        elif state != "removed":
            self._save(d)

    def _main(self, run: _Run):
        d, told = run.d, False
        try:
            self._all_of_it(run)
        except Exception as e:  # noqa: BLE001 - whatever it is, it is said in the list and the next one gets its turn
            if not run.stop.is_set():
                e = e if isinstance(e, HubError) else _drive_trouble(e, Path(d["folder"])) if isinstance(e, OSError) else HubError(
                    f"The download stopped because of an error in Periscope ({e.__class__.__name__}: {e}).")
                if e.code == "disk":
                    try:
                        self._room(d)                                # if it is full, this says how much is missing
                    except HubError as better:
                        e = better
                with self.lock:
                    d.update(state="failed", error={"text": str(e), "code": e.code, "steps": e.steps, "link": e.link})
        run.stop.set()
        for t in run.threads:                                        # (one that waits for a dead connection gives up in 20 seconds)
            t.join(60)
        with self.lock:
            try:
                self._save(d, run)
            except OSError:
                pass                                                 # what was saved last is a little older, no more than that
            self.runs.pop(d["id"], None)
            told = d["state"] == "done"
            self._next()
        if told:
            self._told(d)

    def _told(self, d: dict):
        """A model is here: open it if that was asked for."""
        def tell():
            try:
                self.ready(dict(d))
            except Exception:  # noqa: BLE001 - the model is here; that opening it failed is said by the engine
                pass
        if d["open"]:
            threading.Thread(target=tell, daemon=True, name="hub-ready").start()

    def _all_of_it(self, run: _Run):
        d, news = run.d, 0
        self._look(run)
        self._room(d)
        for f in d["files"]:
            self._begin(d, f)
        self._save(d, run)
        while not run.stop.is_set():
            try:
                if self._round(run):
                    if any(f.get("named") and not f.get("theirs") for f in d["files"]):              # broken off in the middle of this the last time
                        break
                    self._elsewhere(d, lambda f: not f.get("named") and os.path.lexists(f["path"]))  # nothing is ever overwritten
                    if not self._missing(d):
                        break
                    for f in d["files"]:
                        self._begin(d, f)
            except HubError as e:
                if e.code not in ("changed", "missing") or news >= 3 or run.stop.is_set():
                    raise
                news += 1
                self._again(run, e)
        if run.stop.is_set():
            return
        # What the picker goes by comes last: the first part of a model, or its config.json.
        for f in sorted(reversed(d["files"]), key=lambda f: f["name"] == "config.json"):
            if not f.get("named"):
                Path(f["path"]).parent.mkdir(parents=True, exist_ok=True)
                if os.path.lexists(f["path"]):
                    raise HubError(f"There is another file called {f['path']} now. Move it away, then go on.", "disk")
                _rename(Path(f["part"]), Path(f["path"]))
                f["named"] = True
        try:
            self.hub.sums({f["path"]: f["sha256"] or f["git"] for f in d["files"] if f["sha256"] or f["git"]})
        except OSError:
            pass                                                     # it is only a help for telling two files of one name apart
        first = Path(d["files"][0]["path"])
        with self.lock:
            if d["state"] in ("running", "checking"):                # not if somebody pressed "remove" in this very moment
                d.update(state="done", finished=time.time(), path=str(first if d["kind"] == "gguf" else Path(d["folder"])))

    @staticmethod
    def _begin(d: dict, f: dict):
        if not f.get("part"):
            p = Path(f["path"])
            f["part"] = str(p.with_name(f"{p.name}.{d['id']}.part"))
        Path(f["part"]).parent.mkdir(parents=True, exist_ok=True)

    def _look(self, run: _Run):
        """What of it is here: parts from before, or files with these names that somebody else put there."""
        d = run.d
        for f in d["files"]:
            part = Path(f.get("part") or f["path"])
            if f.get("named"):
                if not Path(f["path"]).is_file():
                    f.update(named=False, theirs=False, done=False, have=[])
            elif f["done"] and not part.is_file() and Path(f["path"]).is_file() and Path(f["path"]).stat().st_size == f["size"]:
                f["named"] = True                                    # Periscope was closed just after it had got its name
            elif (f["have"] or f["done"]) and not part.is_file():
                if not Path(d["folder"]).is_dir():
                    raise HubError(f"The folder {d['folder']} can’t be reached. If it is on another drive: is that connected?", "disk")
                f.update(have=[], done=False)                        # somebody deleted it: again from the start
            elif f["have"] and part.is_file() and part.stat().st_size < max(e for _, e in f["have"]):
                f["have"] = [[a, min(b, part.stat().st_size)] for a, b in f["have"] if a < part.stat().st_size]

        def other(f):
            """Whether another file has this name. The same one is taken as it is."""
            p = Path(f["path"])
            if f.get("named") or not os.path.lexists(p):
                return False
            if not p.is_file() or p.stat().st_size != f["size"] or not (f["sha256"] or f["git"]):
                return True
            if "compared" not in f:
                f["compared"] = self._sum(run, p, f) == (f["sha256"] or f["git"])
            if f["compared"]:
                f.update(done=True, named=True, theirs=True, have=[])
            return not f["compared"] and not run.stop.is_set()
        fresh = not any(f["have"] or f["done"] for f in d["files"])
        if fresh:
            self._elsewhere(d, other)

    def _round(self, run: _Run) -> bool:
        """Fetch and check until everything is here (True) or it is stopped."""
        d = run.d
        while not run.stop.is_set():
            with run.lock:
                if run.error:
                    e, run.error = run.error, None
                    raise e
                left = self._missing(d)
                if left and d["state"] == "checking":                # one arrived damaged and comes again
                    d["state"] = "running"
                want = min(run.limit, 1 + left // SHARE) if left else 0
                run.threads = [t for t in run.threads if t.is_alive()]
                for _ in range(want - len(run.threads)):
                    t = threading.Thread(target=self._connection, args=(run,), daemon=True, name=f"hub-{d['id']}-c")
                    run.threads.append(t)
                    t.start()
                whole = next((f for f in d["files"] if not f["done"] and amount(f["have"]) >= f["size"]), None)
            if whole:
                if not left:
                    with self.lock:
                        if d["state"] == "running":
                            d["state"] = "checking"
                self._check(run, whole)
            elif not left:
                return True
            else:
                run.wake.wait(0.2)
                run.wake.clear()
            self._keep(run)
        return False

    def _keep(self, run: _Run, now: bool = False):
        if now or time.monotonic() - run.saved > SAVE:
            run.saved = time.monotonic()
            self._save(run.d, run)

    # ---------------------------------------------------------------------------------------- one connection
    def _connection(self, run: _Run):
        idle = 0
        while not run.stop.is_set() and not run.error and idle < 20:
            p = run.take()
            if p is None:                                            # nothing left, or it is a time to wait
                idle = 0 if time.monotonic() < run.again else idle + 1
                run.stop.wait(0.1)
                continue
            idle = 0
            try:
                self._fetch(run, p)
            except HubError as e:
                self._lost(run, e)
            except httpx.HTTPError as e:
                self._lost(run, H.trouble(e, getattr(run.addresses.get(p.f["path"]), "url", "")))
            except (ConnectionError, TimeoutError, ssl.SSLError) as e:   # (all of them OSErrors as well)
                self._lost(run, HubError(f"The connection broke off ({e.__class__.__name__}).", "offline"))
            except OSError as e:
                with run.lock:
                    run.error = run.error or _drive_trouble(e, Path(run.d["folder"]))
            except Exception as e:  # noqa: BLE001 - said by the thread that runs it all
                with run.lock:
                    run.error = run.error or e
            finally:
                with run.lock:
                    run.pieces.remove(p)
                run.wake.set()

    def _lost(self, run: _Run, e: HubError):
        """A connection broke off, or a server wants to be left alone for a while: then wait. Anything else ends the download."""
        with run.lock:
            if e.code not in ("offline", "busy"):
                run.error = run.error or e
                return
            now = time.monotonic()
            if now < run.again:                                      # the others noticed too
                return
            wait = max(WAITS[min(run.fails, len(WAITS) - 1)], e.wait or 0)
            run.fails += 1
            if run.fails % 4 == 0:
                H.fresh_client()                                     # the computer may be in another network now, with another proxy
            if run.fails == 1 and e.code == "offline" and len(run.pieces) > 1:
                wait = 0.2                                           # one of several: nothing to speak of
            else:
                run.note = str(e)
            if e.code == "busy":
                run.limit, run.calm = max(1, run.limit // 2), now + wait + 60
            run.again = now + wait

    def _fetch(self, run: _Run, p: _Piece):
        f, d = p.f, run.d
        with run.lock:
            a = run.addresses.get(f["path"])
            if a is None:
                a = run.addresses[f["path"]] = self.hub.address(d["source"], d["repo"], d["revision"], f)
        start, stop = p.at, p.stop
        r = a.get(start, stop)
        try:
            if r.status_code == 200 and (start, stop) != (0, f["size"]):
                with run.lock:                                       # it can't send parts: all over again, over one connection
                    if not f.get("whole"):
                        f.update(whole=True, have=[])
                        for x in run.pieces:
                            if x.f is f:
                                x.stop = x.at
                return
            self._same(f, r, start, d)
            part, got = Path(f["part"]), 0
            with run.lock:
                if not part.exists():
                    part.touch()
            with open(part, "r+b", buffering=0) as fh:
                fh.seek(start)
                for chunk in r.iter_raw():                        # as it comes: nothing waits for a full buffer
                    with run.lock:
                        n = min(len(chunk), p.stop - p.at)
                    if n <= 0 or run.stop.is_set():
                        break
                    view = memoryview(chunk)[:n]
                    while view:
                        view = view[fh.write(view):]
                    with run.lock:
                        if p.stop <= p.at and f.get("whole"):         # it is being started all over by another connection
                            break
                        add(f["have"], p.at, p.at + n)
                        p.at += n
                        got += n
                        run.dirty.add(str(part))
                        run.came(n)
                    if p.at >= p.stop:
                        break
            if not got and not run.stop.is_set() and p.stop > p.at:
                raise HubError(f"{H._host(a.url)} sent nothing.", "offline")
        finally:
            r.close()

    @staticmethod
    def _same(f: dict, r: httpx.Response, start: int, d: dict):
        """Whether what is coming is a part of the file that was asked for."""
        m = re.match(r"\s*bytes\s+(\d+)-(\d+)/(\d+|\*)", r.headers.get("content-range") or "")
        total = m.group(3) if m else r.headers.get("content-length") if r.status_code == 200 else None
        if r.status_code == 200 and "text/html" in (r.headers.get("content-type") or "") and not f["name"].endswith((".html", ".txt")):
            raise HubError("What came is a web page and not the file. (A network that wants you to log in first does that.)", "offline")
        if r.status_code == 206 and (not m or int(m.group(1)) != start):
            raise HubError("The server sent another part of the file than it was asked for.")
        if total not in (None, "*") and int(total) != f["size"]:
            raise HubError("The file was changed at its source.", "changed")
        mark = r.headers.get("etag") or r.headers.get("last-modified")
        if d["source"] == "url" and f.get("mark") and mark and mark != f["mark"]:
            raise HubError("The file was changed at its source.", "changed")

    # ---------------------------------------------------------------------------------------- checking
    def _sum(self, run: _Run, p: Path, f: dict) -> str | None:
        """A file's checksum, of the kind its source gave for it; None if it was stopped."""
        h = hashlib.sha256() if f["sha256"] else hashlib.sha1(f"blob {f['size']}\0".encode(), usedforsecurity=False)
        run.checked = 0
        buf = bytearray(8 << 20)
        with open(p, "rb", buffering=0) as fh:
            while n := fh.readinto(buf):
                if run.stop.is_set():
                    return None
                h.update(memoryview(buf)[:n])
                run.checked += n
                self._keep(run)
        return h.hexdigest()

    def _check(self, run: _Run, f: dict):
        part = Path(f["part"])
        if not f["size"] and not part.exists():
            part.touch()
        self._keep(run, now=True)
        if f["sha256"] or f["git"]:
            got = self._sum(run, part, f)
            if got is None:
                return
            good = got == (f["sha256"] or f["git"])
        else:
            good = part.stat().st_size == f["size"] and (not f["name"].lower().endswith(".gguf") or _reads(part))
        with run.lock:
            if good:
                f.update(done=True, have=[])
                return
            f["bad"] = f.get("bad", 0) + 1
            f["have"] = []
            run.note = None
        part.unlink(missing_ok=True)
        self._keep(run, now=True)
        if f["bad"] > 1:
            raise HubError(f"{Path(f['name']).name} arrived damaged twice: it isn’t what {self.hub.source(run.d['source']).title} says it should be. "
                           "Something on the way changes it, or the file there is wrong. Nothing of it was kept.")

    def _again(self, run: _Run, e: HubError):
        """The file isn't what it was, or isn't where it was: ask the source anew. What hasn't changed is kept."""
        d, run.hold = run.d, True
        while run.pieces and not run.stop.is_set():                  # until the connections have noticed
            time.sleep(0.05)
        run.error = None                                             # what the others found out as well
        try:
            about, o = self.hub.offer(d["source"], d["repo"], d["choice"], None, again=True)
        except HubError as new:
            raise (e if new.code == "missing" and d["source"] != "url" else new) from None
        old, same = {Path(f["name"]).name: f for f in d["files"]}, True
        key = lambda f: (f["size"], f["sha256"] or f["git"] or f.get("mark"))                      # noqa: E731
        files = []
        for f in o["files"]:
            was = old.pop(Path(f["name"]).name, None)
            new = self._file(f, Path(d["folder"]) / (H.safe_path(f["name"]) if d["kind"] == "safetensors" else H.safe_path(Path(f["name"].replace("\\", "/")).name)))
            if was and key(was) == key(f):
                same = same and (was["at"], d["revision"]) == (f["at"], about["revision"])
                new = {**was, "at": f["at"], "name": f["name"]}
            else:
                same = False
                if was:
                    old[was["name"]] = was
            files.append(new)
        if same and not old:
            raise e                                                  # nothing is different, and yet it isn't there
        for f in old.values():
            Path(f["part"]).unlink(missing_ok=True)
        with run.lock:
            d.update(files=files, revision=about["revision"])
            run.addresses.clear()
        self._sizes(about, d)
        self._room(d)
        for f in files:
            self._begin(d, f)
        self._keep(run, now=True)
        run.hold = False


def _reads(p: Path) -> bool:
    """Whether a GGUF file that came without a checksum is one, and all there."""
    from .gguf_io import _Header
    size = p.stat().st_size
    with open(p, "rb") as fh:
        try:
            d = _Header(fh, size).read(index=True)
        except Exception:  # noqa: BLE001 - whatever is wrong with it
            return False
    return "index" in d and (d.get("end") or 0) <= size

