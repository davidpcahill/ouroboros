"""Small shared helpers: ids, time, truncation, redaction, JSONL traces."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import threading
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def new_id(prefix: str = "") -> str:
    return f"{prefix}{secrets.token_hex(5)}"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def truncate(text: str, limit: int) -> str:
    """Keep the head and tail of long output; models need both ends of a traceback."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.6)
    tail = limit - head
    omitted = len(text) - limit
    return f"{text[:head]}\n... [{omitted} chars omitted] ...\n{text[-tail:]}"


def json_default(o: Any) -> Any:
    if is_dataclass(o) and not isinstance(o, type):
        return asdict(o)
    if hasattr(o, "model_dump"):
        try:
            return o.model_dump(mode="json")
        except Exception:  # pragma: no cover - best effort for SDK objects
            pass
    if isinstance(o, Path):
        return str(o)
    return repr(o)


def dumps(o: Any, **kw: Any) -> str:
    return json.dumps(o, default=json_default, **kw)


def extract_json_object(text: str) -> dict | None:
    """Find the first JSON object in free text (fallback when a model skips a tool)."""
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = [fence.group(1)] if fence else []
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start : i + 1])
                    break
        start = text.find("{", start + 1)
        if len(candidates) > 8:
            break
    for c in candidates:
        try:
            obj = json.loads(c)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


class Redactor:
    """Replaces known secret values in any text that leaves the process or reaches a model."""

    SECRET_ENV_HINTS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH")

    def __init__(self, extra_names: list[str] | None = None) -> None:
        names = set(extra_names or [])
        for k in os.environ:
            if any(h in k.upper() for h in self.SECRET_ENV_HINTS):
                names.add(k)
        self._values = sorted(
            {os.environ[n] for n in names if os.environ.get(n) and len(os.environ[n]) >= 8},
            key=len,
            reverse=True,
        )

    def __call__(self, text: str) -> str:
        for v in self._values:
            if v in text:
                text = text.replace(v, "[REDACTED]")
        return text


class Trace:
    """Append-only JSONL trace of everything an agent saw and did."""

    def __init__(self, path: Path, redactor: Redactor | None = None) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._redact = redactor or (lambda s: s)

    def write(self, kind: str, **data: Any) -> None:
        line = self._redact(dumps({"ts": now_iso(), "kind": kind, **data}))
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
