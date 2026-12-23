"""Weights of a model that needn't fit in memory.

A `Store` opens a GGUF (one file or a split set) without loading it. Every tensor is a handle that reads its bytes from
the file in the file's own quantization, expands them on the device for one matmul, and lets go of them again.
Bytes read lately stay in an LRU cache under `budget` bytes.

    st = Store(gf, device, budget=12e9)
    W = st.matrix("blk.0.attn_output.weight")     # [out, in]
    y = W.mm(x)                                   # x [..., in] -> [..., out]; differentiable in x
    X = st.experts("blk.0.ffn_up_exps.weight")    # [E, out, in]
    y = X.mm(7, x)                                # one expert
    ys = X.mm_many([3, 7], xs)                    # xs [k, n, in] -> [k, n, out]
    v = st.vector("blk.0.attn_norm.weight")       # small float tensors, resident
    r = st.rows("per_layer_token_embd.weight", ids)   # float32 [n, width], reads those rows only

Edits (`set`) replace a tensor (or one expert) in memory only; the file is never written.

How the memory goes. A tensor is cut into pieces of whole rows (16M weights at most); a piece is what is read, kept
and expanded at a time, so no step needs more than a piece or two, whatever the tensor's size. `budget` covers all
that is kept between calls:
- the raw bytes, on the device and nowhere else (on a Mac the GPU uses the same memory, a second copy would halve it).
  Pieces of whole matrices, which every token needs, push out pieces of experts, never the other way round;
- pieces read ahead (`prefetch`), at most an eighth of the budget;
- what is left when the whole file fits: expanded float32 weights, which saves most of the time of a matmul with few
  tokens (measured on a CPU with Q4_K: 6 to 18 times faster for one token, 3 to 5 times for sixteen; not on a Mac).
Not in it: the expanded weights that `hold` keeps while one layer works on several texts (1.25 GB at most). Whoever needs
room for more than that asks for a part of the budget with `lend`.

Reading and computing overlap: `coming` takes the list of what the next layers need, in order, and the readers stay
ahead of the work along it.

Files are read with pread in background threads and never through a memory map: a map of a file that is cut short, or
on a drive that is unplugged, kills the process when it is touched. Here it raises a `StoreError` that says in a
sentence what happened, also when the drive simply stops answering.
"""
from __future__ import annotations

import errno
import os
import threading
import time
import weakref
from collections import OrderedDict, deque

import numpy as np
import torch

from ..gguf_io import import_gguf, total_memory
from . import memory, metal, quants

gguf = import_gguf()

PIECE = 1 << 24            # weights in a piece: 64 MB as float32, 9 MB as Q4_K
READ = 8 << 20             # bytes per pread
READERS = 6                # threads that read
STALL = 60.0               # seconds without a single byte from any file before a read is given up
HOLD = 1.25e9              # bytes of expanded weights kept while a layer works on several texts: GLM's first three layers
                           # have matrices for 1.15 GB, its others 0.66, Qwen4's 0.27 at most


class StoreError(RuntimeError):
    """The weights can't be read. The message is one sentence for the person using the app."""


# ---------------------------------------------------------------------- files
class _Files:
    """Positioned reads from the model's files, by many threads at once."""

    def __init__(self, sizes: dict | None = None):
        self._lock = threading.Lock()
        self._fd: dict = {}                    # (path, cached) -> [fd, size, users]
        self._size = dict(sizes or {})         # path -> size when the model was opened
        self.beat = time.monotonic()           # when bytes last arrived
        self.closed = False

    @staticmethod
    def _open(path: str, cached: bool) -> tuple[int, int]:
        try:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_CLOEXEC", 0))
        except FileNotFoundError:
            raise StoreError(f"{os.path.basename(path)} is no longer in {os.path.dirname(path) or '.'}: it was moved, "
                             "renamed or deleted, or its drive was unplugged.") from None
        except OSError as e:
            raise StoreError(f"{os.path.basename(path)} can't be opened ({e.strerror or e}).") from None
        if not cached:
            try:                               # macOS: don't keep a second copy of the bytes in the system's file cache
                import fcntl
                fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
            except (ImportError, AttributeError, OSError):
                pass
        return fd, os.fstat(fd).st_size

    def _take(self, path, cached):
        key = (path, cached)
        with self._lock:
            ent = self._fd.get(key)
            if ent is not None and not self.closed:
                ent[2] += 1
                return ent
            if self.closed:
                raise StoreError("This model was closed.")
        fd, size = self._open(path, cached)      # not under the lock: on a drive that hangs this hangs, and only this may
        with self._lock:
            was, ent = self._size.setdefault(path, size), self._fd.get(key)
            if self.closed or size != was or ent is not None:
                os.close(fd)                     # (or another reader opened it meanwhile)
            if self.closed:
                raise StoreError("This model was closed.")
            if size != was:
                raise StoreError(f"{os.path.basename(path)} " + (
                    f"is cut short: it had {was:,} bytes when the model was opened and has {size:,} now." if size < was else
                    "was replaced by a different file while the model was open; open the model again."))
            if ent is None:
                ent = self._fd[key] = [fd, size, 0]
            ent[2] += 1
            return ent

    def _give(self, key, ent, drop=False):
        """Done with a file. It is closed for real when nobody reads from it any more (a closed descriptor's number
        may come back as some other file)."""
        with self._lock:
            ent[2] -= 1
            if (drop or self.closed) and self._fd.get(key) is ent:
                del self._fd[key]
            if ent[2] == 0 and self._fd.get(key) is not ent:
                os.close(ent[0])

    def read(self, path: str, offset: int, out: memoryview, cached: bool = False, what: str = "") -> None:
        """Fill `out` with the bytes at `offset`. A failing read is tried once more on a freshly opened file: a drive
        that was away for a moment leaves the old descriptor dead."""
        for attempt in (0, 1):
            ent = self._take(path, cached)
            err = None
            try:
                self._fill(ent[0], offset, out)
            except EOFError:
                size = os.fstat(ent[0]).st_size
                raise StoreError(f"{os.path.basename(path)} is cut short: it has {size:,} bytes and {what or 'a tensor'} "
                                 f"needs them up to {offset + len(out):,} (an interrupted download or copy?).") from None
            except OSError as e:
                gone = e.errno in (errno.EIO, errno.ENXIO, errno.ENODEV, errno.EBADF, errno.ESTALE, errno.ENOTCONN)
                err = StoreError(f"{os.path.basename(path)} can't be read any more ({(e.strerror or str(e)).lower()})"
                                 + (": was its drive unplugged?" if gone else "."))
            finally:
                self._give((path, cached), ent, drop=err is not None)
            if err is None:
                return
            if attempt:
                raise err

    def read_each(self, path: str, parts: list, cached: bool = False, what: str = "") -> None:
        """`read` for many small parts [(offset, out)] of one file, which is opened and looked after once: for a few
        hundred bytes that takes longer than reading them."""
        ent, i = self._take(path, cached), 0
        try:
            for i, (offset, out) in enumerate(parts):
                self._fill(ent[0], offset, out)
            return
        except (OSError, EOFError):
            pass
        finally:
            self._give((path, cached), ent)
        for offset, out in parts[i:]:              # these say what is wrong, or get over it
            self.read(path, offset, out, cached, what)

    def _fill(self, fd: int, offset: int, out: memoryview) -> None:
        at, n = 0, len(out)
        while at < n:
            part = out[at:at + READ]
            if hasattr(os, "preadv"):
                got = os.preadv(fd, [part], offset + at)
            elif hasattr(os, "pread"):
                b = os.pread(fd, len(part), offset + at)
                got = len(b)
                part[:got] = b
            else:                              # Windows: one shared position, so one reader at a time
                with self._lock:
                    os.lseek(fd, offset + at, os.SEEK_SET)
                    b = os.read(fd, len(part))
                got = len(b)
                part[:got] = b
            if got <= 0:
                raise EOFError
            at += got
            self.beat = time.monotonic()

    def close(self):
        with self._lock:
            self.closed = True
            for key, ent in list(self._fd.items()):
                if ent[2] == 0:
                    os.close(ent[0])
                    del self._fd[key]


class _Pool:
    """A few daemon threads for reading. They end by themselves when there is nothing to do, and never keep Python from
    exiting, even one that is stuck in a read on a dead drive."""

    def __init__(self, n: int = READERS, idle: float = 5.0):
        self.n, self.idle_s = n, idle
        self._cv = threading.Condition()
        self._now, self._later = deque(), deque()
        self._threads = self._idle = 0

    def submit(self, job, urgent: bool = True):
        with self._cv:
            (self._now if urgent else self._later).append(job)
            if self._idle:
                self._cv.notify()
            if self._idle < len(self._now) + len(self._later) and self._threads < self.n:
                threading.Thread(target=self._work, name="periscope-weights", daemon=True).start()
                self._threads += 1                     # (after it: a thread the system refuses isn't one of ours)

    def _work(self):
        while True:
            with self._cv:
                end = time.monotonic() + self.idle_s
                while not (self._now or self._later):
                    left = end - time.monotonic()
                    if left <= 0:
                        self._threads -= 1
                        return
                    self._idle += 1
                    self._cv.wait(left)
                    self._idle -= 1
                job = (self._now or self._later).popleft()
            try:
                job()
            except BaseException:   # noqa: BLE001 - a job reports its own errors; nothing may end this loop
                pass
            del job

    def clear(self):
        with self._cv:
            self._later.clear()


# ---------------------------------------------------------------------- what stays in memory
class _Cache:
    """Least recently used goes first, in two ranks. Rank 0 (whole matrices, which every token needs) pushes out rank 1
    (experts); rank 1 never pushes out rank 0.

    Tokens come round to the same rank-0 pieces in the same order, and there plain LRU does the worst possible thing
    when they don't all fit: it drops each piece just before it is needed again and never has a hit. So once rank 0
    fills the cache, a newcomer only replaces a piece that has gone unused for clearly longer than the newcomer had."""

    def __init__(self, limit: float):
        self.limit, self.held, self.evicted, self.clock = limit, 0, 0, 0
        self.q, self.by_rank = (OrderedDict(), OrderedDict()), [0, 0]
        self.seen: dict = {}                   # rank-0 key -> clock at its last use, also when it isn't kept

    def __contains__(self, k):
        return k in self.q[0] or k in self.q[1]

    def get(self, k):
        for q in self.q:
            ent = q.get(k)
            if ent is not None:
                q.move_to_end(k)
                self.clock += ent[1]
                if q is self.q[0]:
                    self.seen[k] = self.clock
                return ent[0]
        return None

    def put(self, k, v, n: int, rank: int, scan: bool = False) -> bool:
        """`scan`: this is a pass over all experts, one after the other. Then an expert only takes a free place: the
        one it would push out is needed again before it is itself."""
        self.drop(k)
        self.clock += n
        gap = self.clock - self.seen[k] if k in self.seen else float("inf")
        if rank == 0:
            self.seen[k] = self.clock
        if n > self.limit or (rank == 1 and not self.may_fit(n)) or (rank == 1 and scan and self.held + n > self.limit):
            return False
        out, free = [], self.limit - self.held     # decided first: nothing is thrown out for a piece that can't stay
        for r in (1, 0):
            for old, (_, m) in self.q[r].items():
                if free >= n:
                    break
                if r == 0 and self.clock - self.seen[old] <= 1.5 * gap:
                    return False
                out.append(old)
                free += m
        for old in out:
            self.drop(old)
        self.evicted += len(out)
        self.q[rank][k] = (v, n)
        self.held += n
        self.by_rank[rank] += n
        return True

    def may_fit(self, n: int) -> bool:
        """Whether a piece of `n` bytes can find a place without pushing out rank 0."""
        return self.by_rank[0] + n <= self.limit

    def drop(self, k):
        for rank, q in enumerate(self.q):
            ent = q.pop(k, None)
            if ent is not None:
                self.held -= ent[1]
                self.by_rank[rank] -= ent[1]

    def resize(self, limit: float):
        self.limit = limit
        while self.held > self.limit and (self.q[1] or self.q[0]):
            self.drop(next(iter(self.q[1] or self.q[0])))
            self.evicted += 1

    def clear(self):
        self.q[0].clear()
        self.q[1].clear()
        self.held, self.by_rank = 0, [0, 0]


class _Load:
    """One piece on its way from the file. A hint's bytes wait here until they are used."""
    __slots__ = ("key", "n", "state", "done", "data", "error", "users", "hint", "gen")

    def __init__(self, key, n, hint=False, gen=0):
        self.key, self.n, self.hint, self.gen = key, n, hint, gen
        self.state, self.users = "queued", 0          # queued -> running -> done
        self.done, self.data, self.error = threading.Event(), None, None


class Hold:
    """Expanded weights of the tensors `names`, kept from their first use until nobody has this object any more: a layer
    that works on 24 texts expands its matrices once, not 24 times. What doesn't fit in `room` bytes is expanded
    every time."""

    def __init__(self, names, room: float = HOLD):
        self.names, self.room, self.w = frozenset(names), room, {}

    def fits(self, n: int) -> bool:
        return n <= self.room

    def put(self, k, w):
        if k not in self.w and self.fits(n := w.numel() * 4):
            self.w[k] = w
            self.room -= n

    def drop(self):
        self.names, self.w = frozenset(), {}


class Loan:
    """A part of the budget, given back by `back` or when nobody has this object any more."""

    def __init__(self, store: "Store", n: float):
        self.back = weakref.finalize(self, Store._take_back, weakref.ref(store), n)
        self.back.atexit = False


class _Info:
    """Where a tensor is and how it is cut."""
    __slots__ = ("path", "offset", "type", "shape", "rows", "width", "row_bytes", "step", "rank")

    def __init__(self, place, name):
        self.path, self.offset, self.type = place.path, place.offset, quants.as_type(place.ggml_type)
        self.shape = tuple(int(n) for n in reversed(place.shape))        # numpy order
        self.width = self.shape[-1]
        self.rows = int(np.prod(self.shape[:-1], dtype=np.int64)) if len(self.shape) > 1 else 1
        self.row_bytes = quants.row_bytes(self.type, self.width)
        self.step = max(1, PIECE // max(1, self.width))                  # rows per piece


# ---------------------------------------------------------------------- matmuls
class _Streamed(torch.autograd.Function):
    """A matmul with weights that aren't kept for the backward pass: they are read and expanded again there."""

    @staticmethod
    def forward(ctx, x, there, back):
        ctx.back = back
        return there(x)

    @staticmethod
    def backward(ctx, g):
        return ctx.back(g), None, None


def _run(x, there, back):
    if x.requires_grad and torch.is_grad_enabled():
        return _Streamed.apply(x, there, back)
    with torch.no_grad():
        return there(x)


def _tensor(w, shape, device) -> torch.Tensor:
    """An edit as float32 on the device, in memory of its own."""
    t = w.detach().float().clone() if isinstance(w, torch.Tensor) else \
        torch.from_numpy(np.array(w, dtype=np.float32, order="C"))
    if tuple(t.shape) != tuple(shape):
        raise ValueError(f"The new weights are {list(t.shape)}, but this tensor is {list(shape)}")
    return t.to(device)


def _slice(name, e, n: int) -> int:
    """Number `e` of the `n` slices (experts) of a tensor. Checked: the bytes after the last one are another tensor's."""
    e = int(e)
    if not -n <= e < n:
        raise IndexError(f"{name} has {n} experts; asked for number {e}")
    return e % n


class Matrix:
    def __init__(self, store: "Store", name: str):
        self.store, self.name = store, name
        self.shape = store.shape(name)
        self.edited: torch.Tensor | None = None

    def blocks(self):
        """The rows in order as float32 blocks [n, in], so that none of it needs the whole matrix at once."""
        return iter([self.edited]) if self.edited is not None else self.store._blocks(self.name, None)

    def full(self, rows=None) -> torch.Tensor:
        """float32 [out, in] (or the given rows) on the device."""
        if self.edited is not None:
            if rows is None:
                return self.edited
            return self.edited[torch.as_tensor(rows, device=self.edited.device)]
        return self.store.read(self.name) if rows is None else self.store.rows(self.name, rows)

    def soon(self, rows):
        """`full(rows)`, begun now: calling what this returns gives them, as often as wanted."""
        return (lambda: self.full(rows)) if self.edited is not None else self.store.rows_soon(self.name, rows)

    def mm(self, x: torch.Tensor) -> torch.Tensor:
        """x [..., in] -> [..., out], float32."""
        sh, w = x.shape, self.edited
        x2 = x.reshape(-1, sh[-1]).float()
        if w is not None:
            y = x2 @ w.T
        else:
            S, name = self.store, self.name
            y = _run(x2, lambda x: S._mul(name, None, x), lambda g: S._mul(name, None, g, True))
        return y.view(*sh[:-1], y.shape[-1])

    def numpy(self) -> np.ndarray:
        """A copy: changing it changes nothing here (`set` does)."""
        return np.array(self.full().cpu().numpy()) if self.edited is not None else self.full().cpu().numpy()

    def set(self, w: np.ndarray, device=None):
        self.edited = _tensor(w, self.shape, self.store.device)

    def reset(self):
        self.edited = None


class Experts:
    def __init__(self, store: "Store", name: str):
        self.store, self.name = store, name
        self.shape = store.shape(name)           # (E, out, in)
        self.edited: dict[int, torch.Tensor] = {}

    def _e(self, e) -> int:
        return _slice(self.name, e, self.shape[0])

    def full(self, e: int) -> torch.Tensor:
        e = self._e(e)
        return self.edited[e] if e in self.edited else self.store.read(self.name, e)

    def mm(self, e: int, x: torch.Tensor) -> torch.Tensor:
        """One expert: x [..., in] -> [..., out], float32."""
        e, sh = self._e(e), x.shape
        x2, w = x.reshape(-1, sh[-1]).float(), self.edited.get(e)
        if w is not None:
            y = x2 @ w.T
        else:
            S, name = self.store, self.name
            y = _run(x2, lambda x: S._mul(name, e, x), lambda g: S._mul(name, e, g, True))
        return y.view(*sh[:-1], y.shape[-1])

    def mm_many(self, es, xs: torch.Tensor) -> torch.Tensor:
        """Several experts at once, each with its own inputs: xs [k, n, in] -> [k, n, out]."""
        es = [self._e(e) for e in es]
        if not es:
            return xs.new_zeros((0, xs.shape[1], self.shape[1]), dtype=torch.float32)
        if len(xs) != len(es):
            raise ValueError(f"{len(es)} experts need inputs [{len(es)}, n, in]; got {list(xs.shape)}")
        xs = xs.float()
        if any(e in self.edited for e in es):
            return torch.stack([self.mm(e, xs[i]) for i, e in enumerate(es)])
        S, name = self.store, self.name
        return _run(xs, lambda x: S._many(name, es, x), lambda g: S._many(name, es, g, True))

    def back_many(self, es, gs: torch.Tensor) -> torch.Tensor:
        """The way back through `mm_many`: gs [k, n, out], a gradient at each expert's output -> [k, n, in]."""
        es, gs = [self._e(e) for e in es], gs.float()
        if any(e in self.edited for e in es):
            return torch.stack([gs[i] @ self.edited[e] if e in self.edited else
                                self.store._mul(self.name, e, gs[i], True) for i, e in enumerate(es)])
        return self.store._many(self.name, es, gs, True)

    def numpy(self, e: int | None = None) -> np.ndarray:
        if e is not None:
            w = self.full(e).cpu().numpy()
            return w.copy() if self._e(e) in self.edited else w
        return np.stack([self.full(i).cpu().numpy() for i in range(self.shape[0])])

    def set(self, w: np.ndarray, device=None, e: int | None = None):
        if e is not None:
            self.edited[self._e(e)] = _tensor(w, self.shape[1:], self.store.device)
            return
        if len(w) != self.shape[0]:
            raise ValueError(f"{self.name} has {self.shape[0]} experts; got weights for {len(w)}")
        for i, a in enumerate(w):
            self.edited[i] = _tensor(a, self.shape[1:], self.store.device)

    def reset(self):
        self.edited.clear()


# ---------------------------------------------------------------------- the store
class Store:
    """`budget`: bytes that may be kept between calls (None: what `memory.budget` finds sensible for this computer).
    `expanded`: how much of it goes to expanded weights (None: what is left when the whole file fits)."""

    def __init__(self, gf, device, budget: float | None = None, log=print, expanded: float | None = None):
        self.gf, self.device, self.log = gf, torch.device(device), log
        self._lock = threading.RLock()
        # Noted now, since `gf` may be closed while the store lives on; in full, since the working folder may change.
        whole = {str(p): os.path.abspath(p) for p in gf.paths}
        self._places = {n: (w := gf.where(n))._replace(path=whole.get(w.path) or os.path.abspath(w.path)) for n in gf.tensors}
        self.sizes = memory.sizes(gf)
        self._streamed = self.sizes["streamed"]
        self._infos: dict[str, _Info] = {}
        self._cut: dict = {}                           # (name, part) -> its pieces
        self._files, self._pool = _Files(self._sizes_now(gf)), _Pool()
        self._raw, self._hot = _Cache(0), _Cache(0)
        self._loading: dict = {}                       # key -> _Load: being read, or read ahead and not used yet
        self._ahead = self._gen = 0                    # bytes held or asked for by hints; number of prefetch calls
        self._next: OrderedDict = OrderedDict()        # pieces that `coming` named and nobody has asked for yet
        self._holds: list = []                         # weak references to the Holds in use, one or two
        self._lent = 0.0                               # bytes of the budget somebody else has right now
        self.scan = False                              # a pass over (nearly) all experts is going on
        self._warm: OrderedDict = OrderedDict()        # expert pieces expanded once: the second time they are kept
        self.stall = STALL
        self.timed = False                             # wait for the device after each expansion, so stats() is exact
        self.gpu = self.device.type != "cpu"
        self.block = PIECE if self.gpu else 1 << 20    # weights expanded per matmul: what a CPU's cache holds
        self.batch = 1 << 26 if self.gpu else 1 << 20  # weights expanded per batched matmul (float32: 4 bytes each)
        self._expanded = expanded
        self.metal = self.device.type == "mps" and hasattr(torch.mps, "compile_shader")
        self.reset_stats()
        self.budget = budget
        end = getattr(gf.merged() if hasattr(gf, "merged") else getattr(gf, "reader", None), "endianess", None)
        if end is not None and end != gguf.GGUFEndian.LITTLE:
            raise StoreError("This GGUF was made for a big-endian computer, which Periscope can't stream; use the ordinary "
                             "version of the model.")

    @staticmethod
    def _sizes_now(gf) -> dict:
        """The size of each file as its header was read, to notice one that changes underneath."""
        rs = getattr(gf, "readers", None) or [gf.reader]
        return {os.path.abspath(p): len(r.data) for p, r in zip(gf.paths, rs)}

    # ---- memory
    @property
    def budget(self) -> float:
        return self._budget

    @budget.setter
    def budget(self, b: float | None):
        """Can be changed while the model is open; what no longer fits is dropped."""
        if b is None:
            b = memory.budget(self.device)
        with self._lock:
            self._budget = max(0.0, float(b))
            self._share_out()

    def _share_out(self):
        self.ahead_max = memory.ahead(self._budget)
        room = max(0.0, self._budget - self.ahead_max - self._lent)
        hot = self._expanded
        if hot is None:                                # nothing is worth more than not having to read the file again
            hot = 0 if self.metal else room - 1.02 * self._streamed           # Metal is as fast from the bytes
        self._hot.resize(min(room, max(0.0, hot)))
        self._raw.resize(room - self._hot.limit)
        self._drop_hints(self.ahead_max)

    def lend(self, n: float) -> Loan:
        """`n` bytes of the budget for something else: what is kept shrinks by that much until the loan ends."""
        n = max(0.0, float(n))
        with self._lock:
            self._lent += n
            self._share_out()
        return Loan(self, n)

    @staticmethod
    def _take_back(ref, n):
        store = ref()
        if store is not None:
            with store._lock:
                store._lent = max(0.0, store._lent - n)
                store._share_out()

    def hold(self, names, room: float = HOLD) -> Hold:
        """Keep the expanded weights of these tensors for as long as the caller keeps the object that comes back."""
        new = Hold(names, room)
        self._holds = [r for r in self._holds if r() is not None] + [weakref.ref(new)]
        return new

    def clear(self):
        """Forget every byte kept (the next use reads the file again)."""
        with self._lock:
            self._raw.clear()
            self._hot.clear()
            self._warm.clear()
            self._next.clear()
            self._drop_hints(0)
        for ref in self._holds:
            if (hold := ref()) is not None:
                hold.drop()
        self._free()

    def _drop_hints(self, limit: float):
        """Forget what was read ahead, or is about to be, the oldest first, until `limit` bytes are left."""
        for ld in list(self._loading.values()):
            if self._ahead <= limit:
                return
            if ld.hint and not ld.users:               # one being read right now is dropped too: its bytes go nowhere
                if ld.state == "queued":
                    ld.state = "done"
                self._forget(ld)

    def _free(self):
        if self.device.type == "mps":
            torch.mps.empty_cache()
        elif self.device.type == "cuda":
            torch.cuda.empty_cache()

    # ---- what is in the file
    def _info(self, name: str) -> _Info:
        inf = self._infos.get(name)
        if inf is None:
            inf = self._infos[name] = _Info(self._places[name], name)
        return inf

    def shape(self, name: str) -> tuple[int, ...]:
        """numpy order: [out, in] or [E, out, in]."""
        return self._info(name).shape

    def has(self, name: str) -> bool:
        return name in self._places

    def _keys(self, name: str, part: int | None) -> list[tuple]:
        """The pieces of a tensor, or of one slice of its first axis: (name, part, first row, end row), rows counted
        over the whole tensor."""
        keys = self._cut.get((name, part))
        if keys is None:
            keys = self._cut[name, part] = self._pieces(name, part)
        return keys

    def _pieces(self, name, part):
        inf = self._info(name)
        if part is None:
            a, b = 0, inf.rows
        else:
            part, n = _slice(name, part, inf.shape[0]), inf.rows // inf.shape[0]
            a = part * n
            b = a + n
        return [(name, part, i, min(i + inf.step, b)) for i in range(a, b, inf.step)]

    # ---- reading
    def _read(self, ld: _Load):
        """A reader thread's job. Whatever goes wrong ends up in ld.error, and ld.done is always set."""
        with self._lock:
            if ld.state != "queued":
                return
            ld.state = "running"
        t0 = time.monotonic()
        try:
            name, _, a, b = ld.key
            inf = self._info(name)
            buf = np.empty((b - a, inf.row_bytes), dtype=np.uint8)
            self._files.read(inf.path, inf.offset + a * inf.row_bytes, memoryview(buf).cast("B"), what=name)
            ld.data = buf
        except StoreError as e:
            ld.error = e
        except BaseException as e:   # noqa: BLE001
            ld.error = StoreError(f"Reading {ld.key[0]} failed ({e.__class__.__name__}: {e}).")
        finally:
            with self._lock:
                ld.state = "done"
                self._st["disk_seconds"] += time.monotonic() - t0
                if ld.error is None:
                    self._st["bytes_read"] += ld.n
                    self._st["reads"] += 1
                if not ld.users and (ld.error is not None or not ld.hint):
                    self._forget(ld)       # a hint that failed (whoever needs the piece reads it again), or nobody waits
            ld.done.set()

    def _forget(self, ld: _Load):
        if self._loading.get(ld.key) is ld:
            del self._loading[ld.key]
            if ld.hint:
                self._ahead -= ld.n

    def _wait(self, ld: _Load):
        t0 = time.monotonic()
        while not ld.done.wait(min(1.0, self.stall)):
            if time.monotonic() - max(t0, self._files.beat) > self.stall:
                f = os.path.basename(self._info(ld.key[0]).path)
                raise StoreError(f"{f} has not answered for {self.stall:.0f} seconds: its drive may be unplugged, asleep "
                                 "or out of reach.")
        if ld.error is not None:
            raise StoreError(str(ld.error))

    def _fetch(self, keys, keep: bool = True) -> list[torch.Tensor]:
        """Raw uint8 [rows, row bytes] on the device for each piece, from memory or, several at a time, the file."""
        got, mine, ask = {}, {}, []
        with self._lock:
            if self._files.closed:
                raise StoreError("This model was closed.")
            for k in keys:
                if k in got or k in mine:
                    continue
                t = self._raw.get(k)
                if t is not None:
                    self._st["hits"] += 1
                    got[k] = t
                    continue
                self._st["misses"] += 1
                self._next.pop(k, None)
                ld = self._loading.get(k)
                if ld is None:
                    ld = self._loading[k] = _Load(k, (k[3] - k[2]) * self._info(k[0]).row_bytes)
                elif ld.hint and not ld.users:
                    self._st["prefetched"] += 1
                if ld.state == "queued":
                    ask.append(ld)
                ld.users += 1
                mine[k] = ld
        try:
            for ld in ask:
                self._pool.submit(lambda ld=ld: self._read(ld))
            if mine:
                t0 = time.monotonic()
                for ld in mine.values():
                    self._wait(ld)
                with self._lock:
                    self._st["read_seconds"] += time.monotonic() - t0
                got.update(zip(mine, self._upload([ld.data for ld in mine.values()])))
        finally:
            with self._lock:
                for k, ld in mine.items():
                    ld.users -= 1
                    if not ld.users and ld.state == "done":
                        self._forget(ld)
                    if keep and k in got and not self._files.closed:
                        self._raw.put(k, got[k], ld.n, 0 if k[1] is None else 1, self.scan)
                more = self._top_up() if self._next else ()
            for ld in more:
                self._pool.submit(lambda ld=ld: self._read(ld), urgent=False)
        return [got[k] for k in keys]

    def _upload(self, arrays: list[np.ndarray]) -> list[torch.Tensor]:
        """numpy bytes -> tensors on the device, each with memory of its own (so dropping one frees it)."""
        ts = [torch.from_numpy(a) for a in arrays]
        if not self.gpu:
            return ts
        if len(ts) == 1:
            out = [ts[0].to(self.device)]
        else:                                          # one transfer: on MPS each one waits for the GPU
            one = torch.cat([t.reshape(-1) for t in ts]).to(self.device)
            out, at = [], 0
            for t in ts:
                out.append(one[at:at + t.numel()].clone().view(t.shape))
                at += t.numel()
        self._st["uploads"] += 1
        if self.device.type == "mps" and self._st["uploads"] % 64 == 0 and \
                torch.mps.driver_allocated_memory() > 0.9 * memory.usable(total_memory(), self.device):
            torch.mps.empty_cache()                    # torch keeps freed buffers; hand them back before macOS must swap
        return out

    def _expand(self, raw: torch.Tensor, t) -> torch.Tensor:
        t0 = time.monotonic()
        w = quants.expand(raw, t)
        if self.timed and self.device.type != "cpu":
            (torch.mps if self.device.type == "mps" else torch.cuda).synchronize()
        with self._lock:
            self._st["expand_seconds"] += time.monotonic() - t0
            self._st["weights_expanded"] += w.numel()
        return w

    def _direct(self, inf, tokens: int) -> bool:
        """Multiply from the bytes, without expanding them? On a Mac's GPU, for a few tokens (big/metal.py)."""
        return self.metal and tokens <= metal.FEW and metal.fits(inf.type, inf.width) and metal.ready(inf.type)

    def _from_bytes(self, raw, inf, x, out=None):
        """x @ W.T from W's bytes."""
        with self._lock:
            self._st["weights_expanded"] += raw.shape[0] * inf.width
        return metal.mul(raw, inf.type, x, out)

    def _worth(self, k) -> bool:
        """Keep this piece expanded, if there is room? Matrices yes (they come back with every token), an expert the
        second time it is used."""
        if self._hot.limit <= 0 or not self._hot.may_fit((k[3] - k[2]) * self._info(k[0]).width * 4):
            return False
        if k[1] is None:
            return True
        with self._lock:
            again = self._warm.pop(k, None) is not None
            self._warm[k] = True
            while len(self._warm) > 16384:
                self._warm.popitem(last=False)
        return again

    def _keep(self, k, w):
        with self._lock:
            if not self._files.closed:
                self._hot.put(k, w, w.numel() * 4, 0 if k[1] is None else 1)

    def _piece(self, k, raw, w=None):
        """One piece as float32 blocks of at most `block` weights: from `w` if it is kept expanded, else from its bytes.
        Always the same blocks, so a result doesn't depend, not even in its last bit, on what happened to be in memory."""
        inf, n = self._info(k[0]), k[3] - k[2]
        rows = max(1, self.block // inf.width)
        if w is None:
            hold = self._held_for(k[0])
            if self._worth(k):
                w = self._expand(raw, inf.type)
                self._keep(k, w)
            elif hold is not None and hold.fits(n * inf.width * 4):
                w = self._expand(raw, inf.type)
                hold.put(k, w)
        for a in range(0, n, rows):
            yield w[a:a + rows] if w is not None else self._expand(raw[a:a + rows], inf.type)

    def _held_for(self, name) -> Hold | None:
        for ref in self._holds:
            if (hold := ref()) is not None and name in hold.names:
                return hold
        return None

    def _expanded_now(self, keys) -> dict:
        hold = self._held_for(keys[0][0]) if keys else None
        if self._hot.limit <= 0 and hold is None:
            return {}
        held = hold.w if hold is not None else {}
        with self._lock:
            hot = {k: w for k in keys if (w := self._hot.get(k)) is not None or (w := held.get(k)) is not None}
            self._st["hits_expanded"] += len(hot)
        return hot

    def _blocks(self, name, part):
        """The float32 weights of a tensor or one slice of it, in order, a block of rows at a time."""
        keys = self._keys(name, part)
        for i in range(0, len(keys), 4):                                   # four pieces are read together
            some = keys[i:i + 4]
            hot = self._expanded_now(some)
            need = [k for k in some if k not in hot]
            raws = dict(zip(need, self._fetch(need)))
            for k in some:
                yield from self._piece(k, raws.pop(k, None), hot.pop(k, None))

    @staticmethod
    def _times(x, blocks, back: bool):
        """x @ W.T, or with `back` its gradient g @ W, from W's blocks of rows."""
        if not back:
            ys = [x @ w.T for w in blocks]
            return ys[0] if len(ys) == 1 else torch.cat(ys, 1)
        out, a = None, 0
        for w in blocks:
            y = x[:, a:a + w.shape[0]] @ w
            out, a = y if out is None else out + y, a + w.shape[0]
        return out

    def _mul(self, name, part, x, back: bool = False):
        inf = self._info(name)
        if not back and self._direct(inf, x.shape[0]):
            keys, ys = self._keys(name, part), []
            for i in range(0, len(keys), 4):
                ys += [self._from_bytes(raw, inf, x) for raw in self._fetch(keys[i:i + 4])]
            return ys[0] if len(ys) == 1 else torch.cat(ys, 1)
        return self._times(x, self._blocks(name, part), back)

    def _many(self, name, es, x, back: bool = False):
        """`_mul` for several experts, x [k, n, ·]. As many as `batch` weights are expanded in one go and multiplied in
        one batched matmul. That is what a GPU wants; a CPU is faster with one block at a time in its cache (measured:
        1.5 to 2 times), so there `batch` is small and only small experts share one."""
        inf = self._info(name)
        rows = inf.rows // inf.shape[0]
        keys = [self._keys(name, e) for e in es]
        if len(keys[0]) > 1:                                               # experts of several pieces, one by one
            return torch.stack([self._mul(name, e, x[i], back) for i, e in enumerate(es)])
        keys, ys = [k[0] for k in keys], [None] * len(es)
        if not back and self._direct(inf, x.shape[1]):
            out = torch.empty((len(es), x.shape[1], rows), device=x.device)
            window = max(1, (256 << 20) // max(1, inf.row_bytes * rows))
            for a in range(0, len(es), window):
                for i, raw in enumerate(self._fetch(keys[a:a + window]), a):
                    self._from_bytes(raw, inf, x[i], out[i])
            return out
        b, hold = max(1, self.batch // (rows * inf.width)), self._held_for(name)
        w = hold.w.get(tuple(keys)) if hold is not None else None
        if w is not None:                                                  # these same ones, a moment ago
            return torch.bmm(x, w if back else w.transpose(1, 2))
        hot = self._expanded_now(keys)
        window = max(b, (256 << 20) // max(1, inf.row_bytes * rows))       # read together: 256 MB at most
        for a in range(0, len(es), window):
            some = range(a, min(a + window, len(es)))
            need = [keys[i] for i in some if keys[i] not in hot]
            raws = dict(zip(need, self._fetch(need)))
            if b == 1:
                for i in some:
                    ys[i] = self._times(x[i], self._piece(keys[i], raws.get(keys[i]), hot.get(keys[i])), back)
                continue
            for i in some:
                if keys[i] in hot:
                    w = hot[keys[i]][None]
                    ys[i] = torch.bmm(x[i:i + 1], w if back else w.transpose(1, 2))[0]
            cold = [i for i in some if keys[i] not in hot]
            for c in range(0, len(cold), b):
                idx = cold[c:c + b]
                w = self._expand(torch.stack([raws[keys[i]] for i in idx]), inf.type)              # [b, out, in]
                xb = x if len(idx) == len(es) else torch.stack([x[i] for i in idx])
                y = torch.bmm(xb, w if back else w.transpose(1, 2))
                if hold is not None and len(idx) == len(es):
                    hold.put(tuple(keys), w)
                for j, i in enumerate(idx):
                    ys[i] = y[j]
                    if self._worth(keys[i]):
                        self._keep(keys[i], w[j].clone())
        return torch.stack(ys)

    # ---- whole tensors and rows
    def read(self, name: str, part: int | None = None) -> torch.Tensor:
        """The tensor (or one slice of its first axis) as float32 on the device: a copy that is the caller's."""
        return self._whole(name, part, keep=True)

    def _whole(self, name, part, keep):
        inf, keys = self._info(name), self._keys(name, part)
        sh = inf.shape if part is None else inf.shape[1:]
        out, a = None if len(keys) == 1 else torch.empty(keys[-1][3] - keys[0][2], inf.width, device=self.device), 0
        for k in keys:
            w = self._expanded_now([k]).get(k) if keep else None
            if w is None:
                w = self._expand(self._fetch([k], keep)[0], inf.type)
                if keep and self._worth(k):
                    self._keep(k, w.clone())
                elif keep and (hold := self._held_for(name)) is not None and hold.fits(w.numel() * 4):
                    hold.put(k, w.clone())
            elif out is None:
                w = w.clone()
            if out is None:
                return w.view(sh)
            out[a:a + w.shape[0]] = w
            a += w.shape[0]
        return out.view(sh)

    def rows(self, name: str, rows) -> torch.Tensor:
        """float32 [*rows.shape, width]: only these rows are read (rows counted over all axes but the last)."""
        return self.rows_soon(name, rows)()

    def rows_soon(self, name: str, rows):
        """`rows`, begun now: the readers fetch them while something else is computed, and calling what this returns waits
        for them and gives the tensor (as often as wanted; the raw bytes are held until then). A failed read is raised
        by that call."""
        idx = rows.detach().cpu().numpy() if isinstance(rows, torch.Tensor) else np.asarray(rows)
        inf, idx = self._info(name), idx.astype(np.int64)
        if idx.size == 0:
            return lambda: torch.zeros(*idx.shape, inf.width, device=self.device)
        if idx.min() < -inf.rows or idx.max() >= inf.rows:
            bad = int(idx.max() if idx.max() >= inf.rows else idx.min())
            raise IndexError(f"{name} has {inf.rows} rows; asked for row {bad}")
        want, back = np.unique(idx.reshape(-1) % inf.rows, return_inverse=True)
        raw = np.empty((len(want), inf.row_bytes), dtype=np.uint8)
        cut = np.flatnonzero(np.diff(want) != 1) + 1                                 # runs of neighbours are one read
        runs = list(zip(np.r_[0, cut].tolist(), np.r_[cut, len(want)].tolist()))
        there = self._read_runs(inf, name, want, raw, runs)

        def get():
            there()
            w = self._expand(self._upload([raw])[0], inf.type)
            if not np.array_equal(back.reshape(-1), np.arange(len(want))):
                w = w.index_select(0, torch.from_numpy(back.reshape(-1).astype(np.int32)).to(self.device))
            return w.view(*idx.shape, inf.width)
        return get

    def _read_runs(self, inf, name, want, raw, runs):
        """Rows go through the system's file cache (they are small and often the same) and are split over the readers.
        Returns at once; what it returns waits until they are all there."""
        with self._lock:
            if self._files.closed:
                raise StoreError("This model was closed.")
        size = max(1, -(-len(runs) // READERS))
        loads, flat, firsts = [], memoryview(raw).cast("B"), want[[a for a, _ in runs]].tolist()
        for i in range(0, len(runs), size):
            ld = _Load((name, None, i, i), 0)

            def job(ld=ld, some=list(zip(runs[i:i + size], firsts[i:i + size]))):
                try:
                    self._files.read_each(inf.path, [(inf.offset + first * inf.row_bytes, flat[a * inf.row_bytes:b * inf.row_bytes])
                                                     for (a, b), first in some], cached=True, what=name)
                except StoreError as e:
                    ld.error = e
                except BaseException as e:   # noqa: BLE001
                    ld.error = StoreError(f"Reading {name} failed ({e.__class__.__name__}: {e}).")
                finally:
                    ld.done.set()
            loads.append(ld)
            self._pool.submit(job)

        def wait():
            t0 = time.monotonic()
            for ld in loads:
                self._wait(ld)
            with self._lock:
                self._st["read_seconds"] += time.monotonic() - t0
                if loads:
                    self._st["bytes_read"] += raw.nbytes
                    self._st["rows_read"] += len(want)
                loads.clear()
        return wait

    # ---- handles
    def matrix(self, name: str) -> Matrix:
        return Matrix(self, name)

    def experts(self, name: str) -> Experts:
        return Experts(self, name)

    def vector(self, name: str) -> torch.Tensor:
        """A small tensor as float32, the caller's to keep. Nothing of it stays in the cache."""
        return self._whole(name, None, keep=False)

    def prefetch(self, names) -> None:
        """Hint: these (name or (name, part)) are needed soon. May read them in the background. Never raises and never
        waits; what doesn't fit in the room for hints (an eighth of the budget) is ignored."""
        ask = []
        try:
            with self._lock:
                if self._files.closed:
                    return
                self._gen += 1
                for k, ld in list(self._loading.items()):      # hints nobody took up in the last 64 calls
                    if ld.hint and not ld.users and ld.gen < self._gen - 64 and ld.state != "running":
                        ld.state = "done"
                        self._forget(ld)
                for it in names:
                    name, part = it if isinstance(it, tuple) else (it, None)
                    for k in self._keys(name, None if part is None else int(part)):
                        if k in self._raw or k in self._hot or k in self._loading:
                            continue
                        n = (k[3] - k[2]) * self._info(name).row_bytes
                        if self._ahead + n > self.ahead_max:
                            self._st["hints_dropped"] += 1
                            continue
                        ld = self._loading[k] = _Load(k, n, hint=True, gen=self._gen)
                        self._ahead += n
                        ask.append(ld)
        except Exception as e:   # noqa: BLE001 - a hint is never worth an error
            self._st["hint_errors"] += 1
            self._last_hint_error = repr(e)
        for ld in ask:                                         # also those named before one that is wrong
            self._pool.submit(lambda ld=ld: self._read(ld), urgent=False)

    def coming(self, names) -> None:
        """What will be needed from now on, in this order (named as in `prefetch`); it replaces the last list. The
        readers stay ahead of the work along it, by as much as there is room for hints: every piece that is taken up
        makes room for the next. What was read ahead and isn't on the new list is dropped. Never raises, never waits."""
        ask, want = (), OrderedDict()
        try:
            with self._lock:
                if self._files.closed:
                    return
                raw, hot = self._raw.q, self._hot.q
                for it in names:
                    name, part = it if isinstance(it, tuple) else (it, None)
                    for k in self._cut.get((name, part)) or self._keys(name, part):
                        if not (k in raw[0] or k in raw[1] or k in hot[0] or k in hot[1]):
                            want[k] = None
                for k, ld in list(self._loading.items()):
                    if k in want:
                        del want[k]
                        ld.gen = float("inf")
                    elif ld.hint and not ld.users:
                        if ld.state == "queued":
                            ld.state = "done"
                        self._forget(ld)
                self._next = want
                ask = self._top_up()
        except Exception as e:   # noqa: BLE001
            self._st["hint_errors"] += 1
            self._last_hint_error = repr(e)
        for ld in ask:
            self._pool.submit(lambda ld=ld: self._read(ld), urgent=False)

    def _top_up(self) -> list:
        """The next pieces of `coming` there is room for now, for the readers. Under the lock."""
        ask = []
        while self._next:
            k = next(iter(self._next))
            n = (k[3] - k[2]) * self._info(k[0]).row_bytes
            if k in self._raw or k in self._hot or k in self._loading or n > self.ahead_max:
                del self._next[k]
                continue
            if self._ahead + n > self.ahead_max:
                break
            del self._next[k]
            ld = self._loading[k] = _Load(k, n, hint=True, gen=float("inf"))
            self._ahead += n
            ask.append(ld)
        return ask

    # ---- numbers
    def reset_stats(self):
        self._st = {"bytes_read": 0, "reads": 0, "rows_read": 0, "hits": 0, "hits_expanded": 0, "misses": 0,
                    "prefetched": 0, "hints_dropped": 0, "hint_errors": 0, "read_seconds": 0.0, "disk_seconds": 0.0,
                    "expand_seconds": 0.0, "weights_expanded": 0, "uploads": 0}

    def stats(self) -> dict:
        """Counters since the store was opened (or `reset_stats`), and what is held now.

        hits, hits_expanded, misses: pieces found as raw bytes, found expanded, or read from the file; `prefetched` of
        the misses were already on their way. read_seconds: time calls waited for the file (disk_seconds: time the
        reader threads spent reading, summed). expand_seconds: on a GPU only the time to hand the work over, unless
        `timed` is set. held, held_expanded, held_ahead: bytes now, out of `budget`."""
        with self._lock:
            return {**self._st, "budget": self._budget, "held": self._raw.held, "held_expanded": self._hot.held,
                    "held_ahead": self._ahead, "room": self._raw.limit, "room_expanded": self._hot.limit,
                    "evicted": self._raw.evicted + self._hot.evicted}

    # ---- the end
    def close(self):
        """Stop reading, close the files and free the memory. Using a handle afterwards raises StoreError."""
        self._pool.clear()
        with self._lock:
            self._next.clear()
            self._files.close()
            for ld in list(self._loading.values()):
                if ld.state == "queued" and not ld.users:
                    ld.state = "done"
                    ld.error = StoreError("This model was closed.")
                    ld.done.set()
                if not ld.users:
                    self._forget(ld)
        self.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self._files.close()
        except Exception:
            pass
