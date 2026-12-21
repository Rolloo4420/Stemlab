"""Shared file helpers: atomic JSON writes and tolerant JSON reads (Windows holds files open for readers, so os.replace and
open can both fail with "Access is denied" for a few milliseconds)."""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

RETRY_TOTAL_S = 2.0


def _retry(fn, total: float = RETRY_TOTAL_S, errors=(PermissionError, OSError)):
    delay, t0 = 0.005, time.monotonic()
    while True:
        try:
            return fn()
        except errors:
            if time.monotonic() - t0 + delay > total:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 0.15)


def atomic_write_text(path, text: str) -> None:
    """Write `text` to a temp file in the same directory, then os.replace it over `path` (retrying with back-off)."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        _retry(lambda: os.replace(tmp, path))
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


def write_json(path, obj, **kw) -> None:
    atomic_write_text(path, json.dumps(obj, **kw))


def read_json(path, total: float = RETRY_TOTAL_S):
    """json.load with retries on PermissionError/OSError and on JSON decode errors (a half-replaced file).
    FileNotFoundError is raised immediately."""
    path = Path(path)
    delay, t0 = 0.005, time.monotonic()
    while True:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise
        except (PermissionError, OSError, ValueError):
            if time.monotonic() - t0 + delay > total:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 0.15)
