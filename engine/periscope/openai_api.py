"""An OpenAI-compatible endpoint on the model Periscope has loaded, so anything that talks to OpenAI-style servers —
Periscope's own scorecards, Vision, a script — can ask it questions, with or without a strand.

    GET  /v1/models              -> the loaded model, and "<model>@compiled" while a strand is live
    POST /v1/chat/completions    -> {model, messages, max_tokens, temperature, stop, stream, stream_options,
                                     chat_template_kwargs: {"enable_thinking": true}}

Asking for "<model>" answers with every live strand switched off for that request (the base model); asking for
"<model>@compiled" answers with them on. Either way the strands are put back as they were afterwards. The chat is
written in the model's own format (strands.render_dialog), and generation stops at the model's end-of-turn tokens. Models are
asked to answer without thinking first, unless the request says so (as llama-server takes it); what one thinks all the same comes
apart from the answer, as "reasoning_content".

A model read piece by piece from its file can take seconds per token and minutes for a long prompt, and clients give up
on a connection that says nothing for that long. So something is sent every few seconds whatever the model is doing: a
comment line in a stream, and in a plain answer that isn't ready after PATIENCE seconds spaces in front of the JSON (its
status is 200 from then on; if generating fails later, the body holds {"error": ...} as usual). And when the client goes
away the model stops, between two layers at the latest.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid

import torch
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from . import strands as st

router = APIRouter()
_get_engine = None
COMPILED_SUFFIX = "@compiled"
HEARTBEAT = 5.0        # seconds: send something at least this often
PATIENCE = 10.0        # seconds a plain answer may take before its first bytes are sent
POLL = 0.5             # seconds between looks whether the client of a waiting request is still there


def bind(get_engine):
    """Tell the router how to reach the engine (server.py passes `lambda: E`)."""
    global _get_engine
    _get_engine = get_engine


def _err(status: int, message: str, kind: str = "invalid_request_error"):
    return JSONResponse({"error": {"message": message, "type": kind}}, status_code=status)


def _flatten(content) -> str:
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type", "text") == "text")
    return str(content or "")


def dialog(messages: list[dict]) -> tuple[str | None, list[tuple[str, str]]]:
    """OpenAI messages -> (system, [(role, text)…]) ending on a user turn, consecutive same-role turns merged."""
    system = None
    turns: list[tuple[str, str]] = []
    for m in messages or []:
        role, text = m.get("role"), _flatten(m.get("content"))
        if role == "system" or role == "developer":
            system = (system + "\n\n" + text) if system else text
            continue
        role = "assistant" if role == "assistant" else "user"
        if turns and turns[-1][0] == role:
            turns[-1] = (role, turns[-1][1] + "\n\n" + text)
        else:
            turns.append((role, text))
    if not turns or turns[-1][0] != "user":
        turns.append(("user", ""))
    while turns and turns[0][0] == "assistant":
        turns.pop(0)
    return system, turns


@router.get("/v1/models")
def models():
    E = _get_engine() if _get_engine else None
    if E is None or E.model is None:
        return _err(503, "No model is loaded in Periscope.", "server_error")
    ids = [E.model_name]
    if st.live(E.model):
        ids.append(E.model_name + COMPILED_SUFFIX)
    return {"object": "list", "data": [{"id": i, "object": "model", "owned_by": "periscope"} for i in ids]}


class _Gone(Exception):
    """The client went away."""


class _Refused(Exception):
    def __init__(self, status: int, message: str, kind: str = "invalid_request_error"):
        super().__init__(message)
        self.status, self.kind = status, kind


end_of_turn = st.end_of_turn        # (another family's is only text: a Qwen may write about it)


def stop_ids(arch: str, tok) -> set[int]:
    """The tokenizer's stop tokens without another family's end of turn that is an ordinary word in this vocabulary."""
    return {i for i in tok.stop_ids if i in tok.special or i == tok.eos or tok.tokens[i] == end_of_turn(arch, tok)}


class _Text:
    """Turns token ids into the reply, in pieces that joined give the whole of it: characters whose bytes span tokens
    wait for their last byte, what may be the beginning of a stop text waits until it is one or isn't, and the space
    around the reply is left out."""

    def __init__(self, tok, stops):
        self.tok, self.stops = tok, [s for s in stops if s]
        self.ids, self.held, self.begun, self.stopped = [], "", False, False

    def add(self, i: int) -> str:
        self.ids.append(i)
        t = self.tok.decode(self.ids)
        return "" if t.endswith("\ufffd") else self._take(t)

    def rest(self) -> str:
        return self._take(self.tok.decode(self.ids) if self.ids else "", last=True)

    def _take(self, t: str, last=False) -> str:
        if self.stopped:
            return ""
        self.ids, self.held = [], self.held + t
        at = [p for p in (self.held.find(s) for s in self.stops) if p >= 0]
        if at:
            self.held, self.stopped, last = self.held[:min(at)], True, True
        starts = [n for s in self.stops for n in range(1, len(s)) if self.held.endswith(s[:n])]
        ready = self.held[:len(self.held) - (0 if last else max(starts, default=0))].rstrip()
        self.held = self.held[len(ready):]
        if not self.begun:
            ready = ready.lstrip()
        self.begun = self.begun or bool(ready)
        return ready


class _Thoughts:
    """Tells what a model thinks before it answers from the answer: pieces of text in, ("thought" or "text", piece) out. The
    marks around both are left out. They are those of the model's own template (graph/llama.py's `Chat`); the families whose
    format is written out here are asked not to think, so all they say is the answer."""

    def __init__(self, tok, prompt: str = ""):
        chat = getattr(tok, "chat", None)
        self.opens, self.closes, self.then = getattr(chat, "thinking", None) or ("", "", "")
        self.before = [self.opens, self.then, st._before_answer(tok).strip()] if hasattr(chat, "dialog") else []
        self.at = "thought" if self.opens and prompt.rstrip().endswith(self.opens) else "start"
        self.held, self.begun = "", self.at == "start"        # `begun`: spaces count (behind a mark they belong to it)

    def add(self, piece: str, last: bool = False) -> list[tuple[str, str]]:
        self.held, out = self.held + piece, []
        while self.held:
            if self.at == "thought":
                i = self.held.find(self.closes)
                part = 0 if last else max((n for n in range(1, len(self.closes)) if self.held.endswith(self.closes[:n])), default=0)
                said = self.held[:i if i >= 0 else len(self.held) - part].rstrip()
                self._say("thought", said, out)
                if i < 0:                                            # what may be the end of the thought waits for more
                    self.held = "" if last else self.held[len(said):]
                    break
                self.held, self.at, self.begun, self.before = self.held[i + len(self.closes):], "start", False, [self.then]
            elif self.at == "start":
                text = self.held.lstrip()
                mark = next((m for m in self.before if m and text.startswith(m)), None)
                if mark is None and not last and any(m.startswith(text) for m in self.before if m):
                    break                                            # it may become one: wait for more
                self.at = "thought" if mark and mark == self.opens else "text"
                if mark:
                    self.held, self.begun = text[len(mark):], False
            else:
                self._say("text", self.held, out)
                self.held = ""
        return out

    def _say(self, kind, piece, out):
        piece = piece if self.begun else piece.lstrip()
        if piece:
            self.begun = True
            out.append((kind, piece))


def reply_text(arch: str, tok, ids, stops=()) -> str:
    """The reply that these tokens spell, ending where the model's own turn ends, without what it thought first."""
    text, thoughts = _Text(tok, [end_of_turn(arch, tok), *stops]), _Thoughts(tok)
    said = [x for i in ids for x in thoughts.add(text.add(i))] + thoughts.add(text.rest(), last=True)
    return "".join(piece for kind, piece in said if kind == "text")


class _Job:
    """One reply, generated in a thread of its own. `emit(kind, value)`: "thought" and "text" pieces, then one "done" or
    "error"."""

    def __init__(self, body: dict, emit):
        E = _get_engine() if _get_engine else None
        if E is None or E.model is None:
            raise _Refused(503, "No model is loaded in Periscope.", "server_error")
        self.E, self.m, self.emit = E, E.model, emit
        self.gone, self.doing = threading.Event(), "waiting for the model"
        self.wanted = str(body.get("model") or E.model_name)
        self.compiled = self.wanted.endswith(COMPILED_SUFFIX)
        if self.compiled and not st.live(self.m):
            raise _Refused(404, f"No strand is live on {E.model_name}, so there is no {self.wanted}.")
        try:
            system, turns = dialog(body.get("messages") or [])
            self.max_new = int(body.get("max_tokens") or body.get("max_completion_tokens") or 256)
            self.temperature = float(body.get("temperature") or 0.0)
            stop = body.get("stop") or []
            stops = [stop] if isinstance(stop, str) else [str(s) for s in stop]
            self.usage = bool((body.get("stream_options") or {}).get("include_usage"))
            switch = body.get("chat_template_kwargs") or {}
            think = bool(switch.get("enable_thinking", switch.get("thinking", False)))
        except (AttributeError, TypeError, ValueError) as e:
            raise _Refused(400, f"Periscope can't read this request ({e}).") from None
        self.max_new = max(1, min(self.max_new, 4096))
        arch = E.gf.arch()
        try:
            own = think and hasattr(E.tok.chat, "dialog")          # (the families written out here answer without thinking)
            prompt = E.tok.chat.dialog(system, turns, think=True) if own else st.render_dialog(E.tok, arch, system, turns)
            self.ids = E.tok.encode(prompt)
        except ValueError as e:                   # the file's own chat template refuses this dialog
            raise _Refused(400, str(e)) from None
        most = getattr(self.m, "n_ctx", None)
        if most:
            if len(self.ids) >= most:
                raise _Refused(400, f"This conversation is {len(self.ids):,} tokens long, and {E.model_name} can read at most {most:,} "
                                    "here, the answer included. Shorten it.")
            self.max_new = min(self.max_new, most - len(self.ids))
        self.stop_ids = stop_ids(arch, E.tok)
        self.text, self.thoughts = _Text(E.tok, [end_of_turn(arch, E.tok), *stops]), _Thoughts(E.tok, prompt)
        self.head = {"id": "chatcmpl-periscope-" + uuid.uuid4().hex[:8], "created": int(time.time()),
                     "model": self.wanted}

    def look(self, *_):
        if self.gone.is_set():
            raise _Gone

    def run(self):
        try:
            while not self.E.gpu.acquire(timeout=POLL):
                self.look()
            try:
                self.emit("done", self.generate())
            finally:
                self.E.gpu.release()
        except _Gone:
            pass
        except _Refused as e:
            self.emit("error", e)
        except Exception as e:  # noqa: BLE001 - whatever went wrong, the client hears of it
            print(f"[openai] {e.__class__.__name__}: {e}")
            self.emit("error", _Refused(500, f"{e.__class__.__name__}: {e}", "server_error"))

    def generate(self) -> dict:
        m = self.m
        if self.E.model is not m:
            raise _Refused(503, "Periscope opened another model while this request waited.", "server_error")
        lws = st.live(m)
        if self.compiled and not lws:
            raise _Refused(404, f"The strand was switched off while this request waited, so there is no {self.wanted}.")
        before = {n: lw.on for n, lw in lws.items()}
        try:
            for lw in lws.values():
                lw.on = self.compiled
            return self.reply(m)
        finally:
            for n, lw in lws.items():
                lw.on = before[n]

    def reply(self, m) -> dict:
        hooks = {"mixer": self.look}              # in every layer
        state, new, n, finish = m.new_state(), self.ids, 0, "length"
        self.doing = "reading the prompt"
        while n < self.max_new:
            self.look()
            logits, _ = m.forward(new, state, hooks=hooks)
            i = int(torch.argmax(logits)) if self.temperature <= 0 else \
                int(torch.multinomial(torch.softmax(logits / self.temperature, -1), 1))
            if i in self.stop_ids:
                finish = "stop"
                break
            n, new, self.doing = n + 1, [i], "writing"
            for said in self.thoughts.add(self.text.add(i)):
                self.emit(*said)
            if self.text.stopped:
                finish = "stop"
                break
        for said in self.thoughts.add(self.text.rest(), last=True):
            self.emit(*said)
        return {"finish_reason": "stop" if self.text.stopped else finish,
                "usage": {"prompt_tokens": len(self.ids), "completion_tokens": n, "total_tokens": len(self.ids) + n}}


@router.post("/v1/chat/completions")
async def chat(req: Request):
    try:
        body = await req.json()
    except Exception:  # noqa: BLE001
        return _err(400, "Body is not JSON.")
    if not isinstance(body, dict):
        return _err(400, "The body must be a JSON object.")
    loop, box = asyncio.get_running_loop(), asyncio.Queue()

    def emit(kind, value):
        try:
            loop.call_soon_threadsafe(box.put_nowait, (kind, value))
        except RuntimeError:                      # the server is shutting down
            raise _Gone from None
    try:
        job = await asyncio.to_thread(_Job, body, emit)
    except _Refused as e:
        return _err(e.status, str(e), e.kind)
    threading.Thread(target=job.run, name="openai-reply", daemon=True).start()
    stream = bool(body.get("stream"))

    async def watch():
        # (not req.is_disconnected(): behind a middleware like server.py's it never says yes)
        try:
            while (await req.receive())["type"] != "http.disconnect":
                pass
        except Exception:  # noqa: BLE001 - nobody to answer to any more
            pass
        job.gone.set()
        box.put_nowait(("gone", None))
    watcher = asyncio.create_task(watch())

    async def events():
        """What the job says, and (None, None) when the client has been sent nothing for too long. Ends when the client
        is gone. However it ends, the job stops."""
        due = time.monotonic() + (HEARTBEAT if stream else PATIENCE)
        try:
            while True:
                try:
                    kind, value = await asyncio.wait_for(box.get(), max(0.0, due - time.monotonic()))
                except asyncio.TimeoutError:
                    due = time.monotonic() + HEARTBEAT
                    yield None, None
                    continue
                if kind == "gone":
                    return
                if stream:                                     # (a plain answer's text is sent at the end)
                    due = time.monotonic() + HEARTBEAT
                yield kind, value
                if kind in ("done", "error"):
                    return
        finally:
            job.gone.set()
            watcher.cancel()
    if not stream:
        return await _whole(job, events())
    return StreamingResponse(_stream(job, events()), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


async def _stream(job: _Job, events):
    def chunk(delta: dict | None, finish=None, **more):
        choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
        c = {**job.head, "object": "chat.completion.chunk", "choices": choices, **more}
        return f"data: {json.dumps(c)}\n\n"
    try:
        yield chunk({"role": "assistant", "content": ""})
        async for kind, value in events:
            if kind is None:
                yield f": {job.doing}\n\n"
            elif kind == "text":
                yield chunk({"content": value})
            elif kind == "thought":
                yield chunk({"reasoning_content": value})
            elif kind == "error":
                yield "data: " + json.dumps(_problem(value)) + "\n\n"
            else:
                yield chunk({}, value["finish_reason"])
                if job.usage:
                    yield chunk(None, usage=value["usage"])
                yield "data: [DONE]\n\n"
    finally:
        await events.aclose()


async def _whole(job: _Job, events):
    text, thought = [], []

    async def answer():
        """The finished answer, or None each time the job has been quiet for long enough to send a sign of life."""
        async for kind, value in events:
            if kind in ("text", "thought"):
                (text if kind == "text" else thought).append(value)
            elif kind == "done":
                yield {**job.head, "object": "chat.completion", "usage": value["usage"],
                       "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(text),
                                                         **({"reasoning_content": "".join(thought)} if thought else {})},
                                    "finish_reason": value["finish_reason"]}]}
            else:
                yield value
    it = answer()

    async def slowly():
        try:
            yield " "
            async for r in it:
                yield " " if r is None else json.dumps(_problem(r) if isinstance(r, _Refused) else r)
        finally:
            await it.aclose()
            await events.aclose()
    try:
        r = await anext(it, False)
    except BaseException:
        await events.aclose()
        raise
    if r is None:
        return StreamingResponse(slowly(), media_type="application/json")
    await events.aclose()
    if r is False:                                # the client left: nobody reads this
        return Response(status_code=499)
    return _err(r.status, str(r), r.kind) if isinstance(r, _Refused) else JSONResponse(r)


def _problem(e: _Refused) -> dict:
    return {"error": {"message": str(e), "type": e.kind}}
