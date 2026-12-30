"""Atomic, redacted live-turn snapshots. Standard-library-only for Python 3.9 runtime containers."""
from __future__ import annotations

import json
import math
import os
import re
import stat
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

SCHEMA = "freehand-live-turn-v1"
MAX_PROGRESS = 6
MAX_PROGRESS_CHARS = 240
MAX_TEXT = 24000
MAX_TOOL_TITLE = 180
MAX_ACTIVE_TOOLS = 64
WRITE_INTERVAL_S = 0.25
TOOL_KINDS = frozenset({"read", "edit", "delete", "move", "search", "execute", "think", "fetch", "switch_mode", "other"})
TOOL_STATUSES = frozenset({"pending", "in_progress", "completed", "failed", "cancelled"})
_CREDENTIALS = re.compile(
    r"(?i)(?:bearer\s+[^\s]+|ya29\.[A-Za-z0-9._-]+|sk-[A-Za-z0-9._-]{12,}"
    r"|(?:api[_-]?key|token|password|secret)\s*[:=]\s*[^\s]+)"
)
_PUBLISHER_LOCKS: dict[Path, threading.RLock] = {}
_PUBLISHER_LOCKS_GUARD = threading.Lock()
_TOOL_LABELS = {
    "read": "Reading file", "edit": "Editing file", "delete": "Deleting file", "move": "Moving file",
    "search": "Searching", "execute": "Running command", "think": "Thinking", "fetch": "Fetching",
    "switch_mode": "Switching mode", "other": "Using tool",
}


def _publisher_lock(path: Path) -> threading.RLock:
    with _PUBLISHER_LOCKS_GUARD:
        return _PUBLISHER_LOCKS.setdefault(path, threading.RLock())


def _safe_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    # UTF-8 cannot represent isolated surrogates. Normalize before any text or JSON encoding.
    return value.encode("utf-8", errors="replace").decode("utf-8")


def _redact(value: str) -> str:
    return _CREDENTIALS.sub("[redacted]", value)


def _finite(value: Any, default: float = 0.0) -> float:
    if type(value) not in (int, float):
        return default
    try:
        return float(value) if math.isfinite(value) else default
    except (OverflowError, ValueError):
        return default


def _sentence(value: Any) -> str:
    return " ".join(_redact(_safe_text(value)).split())[:MAX_PROGRESS_CHARS]


def _kind(value: Any, prior: str = "other") -> str:
    value = {"patch": "edit", "apply_patch": "edit", "command": "execute", "run": "execute"}.get(value, value)
    return value if value in TOOL_KINDS else prior


def tool_summary(tools: list[dict[str, Any]]) -> str:
    """Aggregate the bounded recent tool set without retaining titles or payloads."""
    counts = {"read": 0, "edit": 0, "execute": 0, "other": 0}
    for tool in tools[-32:]:
        kind = tool.get("tool_kind")
        if kind in ("read", "search", "fetch"):
            counts["read"] += 1
        elif kind in ("edit", "delete", "move"):
            counts["edit"] += 1
        elif kind == "execute":
            counts["execute"] += 1
        else:
            counts["other"] += 1
    parts = []
    if counts["read"]:
        parts.append(f"Read {counts['read']} file{'s' if counts['read'] != 1 else ''}")
    if counts["edit"]:
        parts.append(f"Edited {counts['edit']} file{'s' if counts['edit'] != 1 else ''}")
    if counts["execute"]:
        parts.append(f"Ran {counts['execute']} command{'s' if counts['execute'] != 1 else ''}")
    if counts["other"]:
        parts.append(f"Used {counts['other']} other tool{'s' if counts['other'] != 1 else ''}")
    return ", ".join(parts)


class LiveTurn:
    """Thread-safe, rate-limited publisher for one session's current user turn."""

    def __init__(self, session_dir: Path, session_id: str | None = None,
                 clock: Callable[[], float] = time.time) -> None:
        self.path = Path(session_dir) / ".state" / "live.json"
        self.highwater_path = self.path.with_name("live.seq")
        self.session_id = session_id or Path(session_dir).name
        self.clock = clock
        # Publishers in different already-open agents must serialize their turns as well as their files.
        self._lock = _publisher_lock(self.path)
        self._seq = max(self._read_seq(), self._read_highwater())
        self._started_at = 0.0
        self._active = False
        self._request_id: str | None = None
        self._progress: list[str] = []
        self._progress_parts = ""
        self._text = ""
        self._tools: dict[str, dict[str, Any]] = {}
        self._starts: dict[str, float] = {}
        self._active_tool: str | None = None
        self._active_started = 0.0
        self._last_write_mono = 0.0
        self._dirty = False
        self._timer: threading.Timer | None = None
        self._timer_token: object | None = None
        self._generation = 0
        self._published: dict[str, Any] | None = None
        self._last_published_seq = self._seq
        self._stale = False
        self.last_error: Exception | None = None

    def _read_seq(self) -> int:
        try:
            info = self.path.lstat()
            if not stat.S_ISREG(info.st_mode) or self.path.is_symlink():
                return 0
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if (isinstance(data, dict) and data.get("schema") == SCHEMA
                    and data.get("session_id") == self.session_id and type(data.get("seq")) is int):
                return max(0, data["seq"])
        except (OSError, ValueError, TypeError, UnicodeError):
            pass
        return 0

    def _read_highwater(self) -> int:
        try:
            value = self.highwater_path.read_text(encoding="ascii").strip()
            return max(0, int(value)) if value.isdigit() and len(value) <= 18 else 0
        except (OSError, ValueError):
            return 0

    def _refresh_seq_locked(self) -> None:
        self._seq = max(self._seq, self._read_seq(), self._read_highwater())

    def start(self, request_id: str | None = None) -> None:
        try:
            with self._lock:
                if self._active:
                    return
                self._refresh_seq_locked()
                self._active = True
                self._stale = False
                self._request_id = _safe_text(request_id) or None
                self._started_at = _finite(self.clock())
                self._progress = []
                self._progress_parts = ""
                self._text = ""
                self._tools = {}
                self._starts = {}
                self._active_tool = None
                self._active_started = self._started_at
                self._published = None
                self._dirty = True
                self._generation += 1
                self._cancel_timer_locked()
                self._write_locked(immediate=True, force=True)
        except Exception as exc:  # noqa: BLE001  (live metadata is advisory)
            self.last_error = exc
            self._dirty = False

    def progress(self, chunk: Any, *, complete: bool = False) -> None:
        """Publish only bounded, redacted complete sentences, never raw thought fragments."""
        try:
            raw = " ".join(_redact(_safe_text(chunk)).split())
            if not raw:
                return
            with self._lock:
                if not self._active:
                    return
                if complete:
                    candidates, self._progress_parts = [raw], ""
                else:
                    self._progress_parts = (self._progress_parts + " " + raw)[-4 * MAX_PROGRESS_CHARS:]
                    matches = list(re.finditer(r"[^.!?]+[.!?](?:\s|$)", self._progress_parts))
                    if not matches:
                        if len(self._progress_parts) >= 4 * MAX_PROGRESS_CHARS:
                            self._progress_parts = ""  # discard an unvetted overlong fragment
                        return
                    last = matches[-1]
                    candidates = [m.group(0).strip() for m in matches]
                    self._progress_parts = self._progress_parts[last.end():]
                changed = False
                for candidate in candidates:
                    candidate = _sentence(candidate)
                    if candidate and self._progress[-1:] != [candidate]:
                        self._progress = [*(self._progress + [candidate])[-MAX_PROGRESS:]]
                        changed = True
                if changed:
                    self._dirty = True
                    self._write_locked()
        except Exception as exc:  # noqa: BLE001
            self.last_error = exc
            self._dirty = False

    def text(self, text: Any, *, force: bool = False) -> None:
        try:
            value = _redact(_safe_text(text))[:MAX_TEXT]
            with self._lock:
                if not self._active or value == self._text:
                    return
                self._text = value
                self._dirty = True
                self._write_locked(immediate=force, force=force)
        except Exception as exc:  # noqa: BLE001
            self.last_error = exc
            self._dirty = False

    def switch_request(self, request_id: Any, text: Any = "") -> None:
        """Change visible ownership only after a confirmed continuation."""
        try:
            with self._lock:
                if not self._active:
                    return
                request_id = _safe_text(request_id) or None
                value = _redact(_safe_text(text))[:MAX_TEXT]
                if value == self._text and request_id == self._request_id:
                    return
                self._request_id = request_id
                self._text = value
                self._dirty = True
                self._write_locked(immediate=True, force=True)
        except Exception as exc:  # noqa: BLE001
            self.last_error = exc
            self._dirty = False

    def tool(self, tool_id: str, data: dict[str, Any], *, started: float | None = None,
             immediate: bool = True) -> None:
        """Update only a fixed display label and kind; rich ACP data never enters this projection."""
        try:
            if not isinstance(tool_id, str) or not tool_id or not isinstance(data, dict):
                return
            status = data.get("status")
            if status not in TOOL_STATUSES:
                status = "in_progress"
            active = status in ("pending", "in_progress")
            with self._lock:
                if not self._active:
                    return
                prior = self._tools.get(tool_id)
                kind = _kind(data.get("tool_kind"), prior.get("tool_kind", "other") if prior else "other")
                title = _TOOL_LABELS.get(kind, _TOOL_LABELS["other"])
                # Trusted display metadata may refine a fixed label, but rawInput.description is never used here.
                if data.get("display_title") in _TOOL_LABELS.values():
                    title = data["display_title"]
                if prior is None:
                    if len(self._tools) >= MAX_ACTIVE_TOOLS:
                        victim = next((key for key, value in self._tools.items()
                                       if key != self._active_tool and value["status"] not in ("pending", "in_progress")), None)
                        if victim is None:
                            victim = next((key for key in self._tools if key != self._active_tool), None)
                        if victim is None:
                            return
                        del self._tools[victim]
                        self._starts.pop(victim, None)
                    self._tools[tool_id] = {"title": title, "tool_kind": kind, "status": status}
                    self._starts[tool_id] = _finite(started, _finite(self.clock()))
                    if active:
                        self._append_progress(title + ".")
                else:
                    updated = {"title": title, "tool_kind": kind, "status": status}
                    if tool_id not in self._starts:
                        self._starts[tool_id] = _finite(started, _finite(self.clock()))
                    if updated == prior:
                        return
                    self._tools[tool_id] = updated
                changed = prior != self._tools.get(tool_id)
                if active:
                    if self._active_tool != tool_id:
                        changed = True
                        self._active_started = self._starts.get(tool_id, _finite(started, _finite(self.clock())))
                    self._active_tool = tool_id
                elif self._active_tool == tool_id:
                    self._active_tool = next((key for key, value in self._tools.items()
                                              if value["status"] in ("pending", "in_progress")), None)
                    changed = True
                if not changed:
                    return
                self._dirty = True
                lifecycle = prior is None or status != (prior or {}).get("status") or active != (
                    (prior or {}).get("status") in ("pending", "in_progress"))
                self._write_locked(immediate=lifecycle)
        except Exception as exc:  # noqa: BLE001
            self.last_error = exc
            self._dirty = False

    def _append_progress(self, sentence: str) -> None:
        text = _sentence(sentence)
        if text and self._progress[-1:] != [text]:
            self._progress = [*(self._progress + [text])[-MAX_PROGRESS:]]

    def finish(self) -> None:
        try:
            with self._lock:
                self._active = False
                self._active_tool = None
                self._request_id = None
                self._tools = {}
                self._starts = {}
                self._dirty = True
                self._generation += 1
                self._cancel_timer_locked()
                self._write_locked(immediate=True, force=True)
        except Exception as exc:  # noqa: BLE001
            self.last_error = exc
            self._dirty = False

    def _cancel_timer_locked(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self._timer_token = None

    def _write_locked(self, *, immediate: bool = False, force: bool = False) -> None:
        if not self._dirty or self._stale:
            return
        delay = WRITE_INTERVAL_S - (time.monotonic() - self._last_write_mono)
        if immediate or delay <= 0:
            self._cancel_timer_locked()
            self._write_now_locked(_finite(self.clock()), force=force)
        elif self._timer is None:
            generation = self._generation
            token = object()
            timer = threading.Timer(delay, self._flush, args=(generation, token))
            timer.daemon = True
            self._timer = timer
            self._timer_token = token
            timer.start()

    def _flush(self, generation: int | None = None, token: object | None = None) -> None:
        try:
            with self._lock:
                if generation is not None and generation != self._generation:
                    return
                if token is not None and token is not self._timer_token:
                    return
                if token is not None:
                    self._timer = None
                    self._timer_token = None
                if self._dirty and not self._stale:
                    self._write_now_locked(_finite(self.clock()))
        except Exception as exc:  # noqa: BLE001
            self.last_error = exc
            self._dirty = False

    @staticmethod
    def _visible(data: dict[str, Any]) -> dict[str, Any]:
        active_tool = data.get("active_tool")
        if active_tool is not None:
            active_tool = {key: active_tool[key] for key in ("title", "kind")}
        return {"active": data["active"], "request_id": data["request_id"], "progress": data["progress"],
                "text": data["text"], "tool_summary": data["tool_summary"], "active_tool": active_tool}

    def _write_now_locked(self, now: float, *, force: bool = False) -> None:
        if self._stale:
            return
        self._refresh_seq_locked()
        if self._published is not None and self._seq > self._last_published_seq:
            self._stale = True
            self._dirty = False
            self.last_error = OSError("live state changed by another publisher")
            self._cancel_timer_locked()
            return
        active_tool = None
        if self._active and self._active_tool in self._tools:
            item = self._tools[self._active_tool]
            started = self._starts.get(self._active_tool, self._active_started)
            elapsed = _finite(now - started) if now > started else 0.0
            active_tool = {"title": item["title"], "kind": item["tool_kind"], "elapsed_s": round(elapsed, 3)}
        data = {
            "schema": SCHEMA, "session_id": _safe_text(self.session_id), "seq": self._seq + 1,
            "active": self._active, "started_at": _finite(self._started_at), "updated_at": _finite(now),
            "request_id": self._request_id, "progress": list(self._progress) if self._active else [],
            "text": self._text[:MAX_TEXT] if self._active else "",
            "tool_summary": tool_summary(list(self._tools.values())) if self._active else "",
            "active_tool": active_tool,
        }
        visible = self._visible(data)
        if not force and visible == self._published:
            self._dirty = False
            return
        try:
            payload = (json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode(
                "utf-8", errors="replace")
            self._atomic_write(payload)
        except (OSError, ValueError, TypeError, UnicodeError) as exc:
            self.last_error = exc
            if self._stale:
                self._dirty = False
                self._cancel_timer_locked()
                return
            # Keep ownership and retry once for a failed final clear while this turn is still current.
            if force and not self._active:
                try:
                    self._atomic_write(payload)
                except (OSError, ValueError, TypeError, UnicodeError) as retry_exc:
                    self.last_error = retry_exc
                    self._dirty = False
                    self._cancel_timer_locked()
            else:
                self._dirty = False
                self._cancel_timer_locked()
            return
        self._seq = data["seq"]
        self._last_published_seq = self._seq
        self._last_write_mono = time.monotonic()
        self._dirty = False
        self._published = visible
        self.last_error = None
        self._write_highwater()

    def _atomic_write(self, payload: bytes) -> None:
        directory = self.path.parent
        if directory.is_symlink() or self.path.is_symlink():
            raise OSError("unsafe live state path")
        directory.mkdir(parents=True, exist_ok=True)
        if directory.is_symlink() or not directory.is_dir() or self.path.is_symlink():
            raise OSError("unsafe live state path")
        temporary = None
        fd = None
        try:
            fd, temporary = tempfile.mkstemp(prefix=".live.", suffix=".tmp", dir=str(directory))
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
            else:
                os.chmod(temporary, 0o600)
            with os.fdopen(fd, "wb") as stream:
                fd = None
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            if self.path.is_symlink():
                raise OSError("live state path became a symlink")
            observed_seq = self._seq
            self._refresh_seq_locked()
            if self._seq != observed_seq:
                self._stale = True
                self._dirty = False
                raise OSError("live state changed by another publisher")
            os.replace(temporary, self.path)
            temporary = None
            info = self.path.lstat()
            if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
                raise OSError("unsafe live state permissions")
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass

    def _write_highwater(self) -> None:
        try:
            self._seq = max(self._seq, self._read_highwater())
            fd = os.open(self.highwater_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="ascii") as stream:
                stream.write(str(self._seq))
                stream.flush()
                os.fsync(stream.fileno())
        except OSError:
            pass
