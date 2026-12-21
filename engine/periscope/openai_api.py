"""An OpenAI-compatible endpoint on the model Periscope has loaded, so anything that talks to OpenAI-style servers —
Periscope's own scorecards, Vision, a script — can ask it questions, with or without a strand.

    GET  /v1/models              -> the loaded model, and "<model>@compiled" while a strand is live
    POST /v1/chat/completions    -> {model, messages, max_tokens, temperature} (non-streaming)

Asking for "<model>" answers with every live strand switched off for that request (the base model); asking for
"<model>@compiled" answers with them on. Either way the strands are put back as they were afterwards. The chat is
written in the model's own format (strands.render_dialog), and generation stops at the model's end-of-turn tokens.
"""
from __future__ import annotations

import time
import uuid

import torch
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from . import strands as st

router = APIRouter()
_get_engine = None
COMPILED_SUFFIX = "@compiled"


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


@router.post("/v1/chat/completions")
async def chat(req: Request):
    try:
        body = await req.json()
    except Exception:  # noqa: BLE001
        return _err(400, "Body is not JSON.")
    if body.get("stream"):
        return _err(400, "Streaming isn't supported here; send stream: false.")
    import starlette.concurrency
    return await starlette.concurrency.run_in_threadpool(complete, body)


def complete(body: dict):
    E = _get_engine() if _get_engine else None
    if E is None or E.model is None:
        return _err(503, "No model is loaded in Periscope.", "server_error")
    m, tok = E.model, E.tok
    wanted = str(body.get("model") or E.model_name)
    compiled = wanted.endswith(COMPILED_SUFFIX)
    lws = st.live(m)
    if compiled and not lws:
        return _err(404, f"No strand is live on {E.model_name}, so there is no {wanted}.")
    system, turns = dialog(body.get("messages") or [])
    prompt = st.render_dialog(tok, E.gf.arch(), system, turns)
    ids = tok.encode(prompt)
    max_new = int(body.get("max_tokens") or body.get("max_completion_tokens") or 256)
    max_new = max(1, min(max_new, 4096))
    temperature = float(body.get("temperature") or 0.0)
    t0 = time.time()
    with E.gpu:
        before = {n: lw.on for n, lw in lws.items()}
        try:
            for lw in lws.values():
                lw.on = compiled
            out = m.generate(ids, max_new=max_new, stop_ids=tok.stop_ids, temperature=temperature)
        finally:
            for n, lw in lws.items():
                lw.on = before[n]
    text = tok.decode(out)
    for stop in st.END_OF_TURN.values():
        text = text.split(stop)[0]
    finish = "length" if len(out) >= max_new else "stop"
    return {"id": "chatcmpl-periscope-" + uuid.uuid4().hex[:8], "object": "chat.completion", "created": int(t0),
            "model": wanted, "choices": [{"index": 0, "message": {"role": "assistant", "content": text.strip()},
                                          "finish_reason": finish}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": len(out), "total_tokens": len(ids) + len(out)}}
