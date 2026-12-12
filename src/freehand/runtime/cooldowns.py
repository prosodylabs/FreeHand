"""Only cache a provider's explicit exhaustion until its reported reset, never a positive balance."""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from . import auth
except ImportError:
    import auth


def deadline(value: Any) -> float | None:
    """Accept epoch seconds or a timestamp with an explicit time zone. Reject stale or implausible dates."""
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.rstrip("Z") + ("+00:00" if value.endswith("Z") else ""))
            if parsed.tzinfo is None:
                return None
            value = parsed.timestamp()
        except (ValueError, OverflowError, OSError):
            return None
    now = time.time()
    if type(value) in (int, float) and now < value <= now + 8 * 86400:
        return float(value)
    return None


def account_key(plan: str, account: str) -> Path:
    digest = hashlib.sha256(account.encode()).hexdigest()
    return auth.home() / "quota" / f"{plan}-{digest}.json"


def chatgpt_key() -> Path | None:
    try:
        account = auth.Store().active() or {}
        if account.get("subject") and account.get("plan_usage") and account.get("refresh_token"):
            return account_key("astra", account["subject"])
    except (OSError, ValueError):
        pass
    return None


def chatgpt_reset(body: str, retry_after: float | None) -> float | None:
    """FreeHand's ChatGPT share can have a different reset from the Codex CLI."""
    try:
        data = json.loads(body)
        error = data.get("error") or data
        when = deadline(error.get("resets_at")) or deadline(error.get("reset_time"))
        if when:
            return when
        relative = error.get("resets_in_seconds")
        if type(relative) in (int, float) and 0 < relative <= 8 * 86400:
            return deadline(time.time() + relative)
    except (AttributeError, ValueError):
        pass
    return deadline(time.time() + retry_after) if retry_after else None


def read(key: Path | None) -> float | None:
    if key:
        try:
            return deadline(json.loads(key.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    return None


def recent(key: Path | None, seconds: float) -> bool:
    # The file is replaced on each confirmed zero, even when the reset time hasn't changed.
    try:
        return key is not None and time.time() - key.stat().st_mtime < seconds
    except OSError:
        return False


def clear(key: Path | None) -> None:
    if key:
        try:
            key.unlink(missing_ok=True)
        except OSError:
            pass  # A read-only cache cannot override a live balance.


def save(key: Path | None, when: float | None) -> None:
    if not key or not deadline(when):
        return
    tmp = key.with_suffix(f".{uuid.uuid4().hex}.tmp")
    try:
        key.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp.write_text(json.dumps(when), encoding="utf-8")
        os.replace(tmp, key)
    except OSError:
        pass  # A read-only home means the next turn will ask the service again.
