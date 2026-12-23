"""Other kinds of model files made into GGUF, and GGUF files made smaller (convert.py)."""
from __future__ import annotations

from fastapi import APIRouter

router = APIRouter()
_engine = lambda: None  # noqa: E731


def bind(engine):
    """`engine()` gives the running engine (server.py passes `lambda: E`)."""
    global _engine
    _engine = engine
