"""Atomic, redacted live-turn snapshots. Standard-library-only for Python 3.9 runtime containers."""
from __future__ import annotations

import json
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
WRITE_INTERVAL_S = 0.25
TOOL_KINDS = frozenset({"read", "edit", "delete", "move", "search", "execute", "think", "fetch", "switch_mode", "other"})
TOOL_STATUSES = frozenset({"pending", "in_progress", "completed", "failed", "cancelled"})
_CREDENTIALS = re.compile(
    r"(?i)(?:bearer\s+[^\s]+|ya29\.[A-Za-z0-9._-]+|sk-[A-Za-z0-9._-]{12,}"
    r"|(?:api[_-]?key|token|password|secret)\s*[:=]\s*[^\s]+)"
)


def _redact(value: str) -> str:
    return _CREDENTIALS.sub("[redacted]", value)


def _sentence(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(_redact(value).split())[:MAX_PROGRESS_CHARS]


def _tool_title(value: Any, data: dict[str, Any]) -> str:
    """Keep a human title, but never carry a command, path, diff, output, or credential into it."""
    title = _sentence(value)[:MAX_TOOL_TITLE] or "Tool"
    sensitive = []
    for field in ("command", "output", "diff"):
        raw = data.get(field)
        if isinstance(raw, str) and raw:
            sensitive.append(raw)
    paths = data.get("paths")
    if isinstance(paths, list):
        sensitive.extend(path for path in paths if isinstance(path, str) and path)
    for raw in sensitive:
        if raw in title:
            title = title.replace(raw, "[redacted]")
    return _sentence(title)[:MAX_TOOL_TITLE] or "Tool"


def _kind(value: Any, prior: str = "other") -> str:
    return value if value in TOOL_KINDS else prior


def tool_summary(tools: list[dict[str, Any]]) -> str:
    """Aggregate broad action counts without retaining titles or payloads."""
    counts = {"read": 0, "edit": 0, "execute": 0, "other": 0}
    for tool in tools:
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
        self.session_id = session_id or Path(session_dir).name
        self.clock = clock
        self._lock = threading.RLock()
        self._seq = self._read_seq()
        self._started_at = 0.0
        self._active = False
        self._request_id: str | None = None
        self._progress: list[str] = []
        self._text = ""
        self._tools: dict[str, dict[str, Any]] = {}
        self._active_tool: str | None = None
        self._active_started = 0.0
        self._last_write = 0.0
        self._dirty = False
        self._timer: threading.Timer | None = None
        self.last_error: OSError | None = None

    def _read_seq(self) -> int:
        try:
            info = self.path.lstat()
            if not stat.S_ISREG(info.st_mode) or self.path.is_symlink():
                return 0
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if (isinstance(data, dict) and data.get("schema") == SCHEMA
                    and data.get("session_id") == self.session_id and type(data.get("seq")) is int):
                return max(0, data["seq"])
        except (OSError, ValueError, TypeError):
            pass
        return 0

    def start(self, request_id: str | None = None) -> None:
        with self._lock:
            if self._active:
                return
            self._active = True
            self._request_id = request_id if isinstance(request_id, str) else None
            self._started_at = self.clock()
            self._progress = []
            self._text = ""
            self._tools = {}
            self._active_tool = None
            self._active_started = self._started_at
            self._dirty = True
            self._write_locked(immediate=True)

    def progress(self, sentence: Any) -> None:
        text = _sentence(sentence)
        if not text:
            return
        with self._lock:
            if not self._active or self._progress[-1:] == [text]:
                return
            self._progress = [*(self._progress + [text])[-MAX_PROGRESS:]]
            self._dirty = True
            self._write_locked()

    def text(self, text: Any) -> None:
        value = _redact(text if isinstance(text, str) else "")[:MAX_TEXT]
        with self._lock:
            if not self._active or value == self._text:
                return
            self._text = value
            self._dirty = True
            self._write_locked()

    def tool(self, tool_id: str, data: dict[str, Any], *, started: float | None = None,
             immediate: bool = True) -> None:
        """Update compact metadata. Unknown fields, including raw payloads, are discarded."""
        if not isinstance(tool_id, str) or not tool_id or not isinstance(data, dict):
            return
        status = data.get("status")
        active = status in ("pending", "in_progress")
        with self._lock:
            if not self._active:
                return
            if not active and tool_id not in self._tools:
                return
            prior = self._tools.get(tool_id, {})
            if tool_id not in self._tools and len(self._tools) >= 64:
                victim = next((key for key, value in self._tools.items()
                               if key != self._active_tool and value["status"] not in ("pending", "in_progress")), None)
                if victim is not None:
                    del self._tools[victim]
            title = (_tool_title(data.get("title"), data) if data.get("title") is not None
                     else prior.get("title", "Tool"))
            self._tools[tool_id] = {
                "title": title,
                "tool_kind": _kind(data.get("tool_kind"), prior.get("tool_kind", "other")),
                "status": status if status in TOOL_STATUSES else prior.get("status", "in_progress"),
            }
            if active:
                if self._active_tool != tool_id:
                    self._active_started = started if started is not None else self.clock()
                self._active_tool = tool_id
            elif self._active_tool == tool_id:
                self._active_tool = next((key for key, value in self._tools.items()
                                          if value["status"] in ("pending", "in_progress")), None)
            self._dirty = True
            self._write_locked(immediate=immediate)

    def finish(self) -> None:
        """Clear after the caller flushes final journal and transcript records."""
        with self._lock:
            self._cancel_timer_locked()
            self._active = False
            self._active_tool = None
            self._request_id = None
            self._dirty = True
            self._write_locked(immediate=True)

    def _cancel_timer_locked(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _write_locked(self, *, immediate: bool = False) -> None:
        if not self._dirty:
            return
        now = self.clock()
        delay = WRITE_INTERVAL_S - (now - self._last_write)
        if immediate or delay <= 0:
            self._cancel_timer_locked()
            self._write_now_locked(now)
        elif self._timer is None:
            self._timer = threading.Timer(delay, self._flush)
            self._timer.daemon = True
            self._timer.start()

    def _flush(self) -> None:
        with self._lock:
            self._timer = None
            if self._dirty:
                self._write_now_locked(self.clock())

    def _write_now_locked(self, now: float) -> None:
        active_tool = None
        if self._active and self._active_tool in self._tools:
            item = self._tools[self._active_tool]
            active_tool = {"title": item["title"], "kind": item["tool_kind"],
                           "elapsed_s": round(max(0.0, now - self._active_started), 3)}
        data = {
            "schema": SCHEMA, "session_id": self.session_id, "seq": self._seq + 1,
            "active": self._active, "started_at": self._started_at, "updated_at": now,
            "request_id": self._request_id, "progress": list(self._progress) if self._active else [],
            "text": self._text[:MAX_TEXT] if self._active else "",
            "tool_summary": tool_summary(list(self._tools.values())[-32:]) if self._active else "",
            "active_tool": active_tool,
        }
        payload = (json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        directory = self.path.parent
        temporary = None
        try:
            if directory.is_symlink() or self.path.is_symlink():
                raise OSError("unsafe live state path")
            directory.mkdir(parents=True, exist_ok=True)
            if directory.is_symlink() or not directory.is_dir() or self.path.is_symlink():
                raise OSError("unsafe live state path")
            fd, temporary = tempfile.mkstemp(prefix=".live.", suffix=".tmp", dir=str(directory))
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
            else:
                os.chmod(temporary, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            if self.path.is_symlink():
                raise OSError("live state path became a symlink")
            os.replace(temporary, self.path)
            temporary = None
            info = self.path.lstat()
            if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
                raise OSError("unsafe live state permissions")
            self._seq = data["seq"]
            self._last_write = now
            self._dirty = False
            self.last_error = None
        except OSError as exc:
            self.last_error = exc
            self._dirty = False
        finally:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except OSError:
                    pass
