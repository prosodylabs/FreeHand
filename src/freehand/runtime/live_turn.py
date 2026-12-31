"""Atomic, redacted live-turn snapshots. Standard-library-only for Python 3.9 runtime containers."""
from __future__ import annotations

import collections
import copy
import errno
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import stat
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

SCHEMA = "freehand-live-turn-v1"
MAX_PROGRESS = 6
MAX_PROGRESS_CHARS = 240
MAX_TEXT = 24000
MAX_TOOL_TITLE = 180
MAX_TOOL_SUMMARY = 240
MAX_ACTIVE_TOOLS = 64
MAX_TERMINAL_TOOLS = 256
MAX_JSON_BYTES = 65536
MAX_SEQUENCE = 9007199254740991
WRITE_INTERVAL_S = 0.25
TOOL_KINDS = frozenset({"read", "edit", "delete", "move", "search", "execute", "think", "fetch", "switch_mode", "other"})
TOOL_STATUSES = frozenset({"pending", "in_progress", "completed", "failed", "cancelled"})
_CREDENTIALS = re.compile(
    r"(?i)(?:bearer\s+[^\s]+|ya29\.[A-Za-z0-9._-]+|sk-[A-Za-z0-9._-]{12,}"
    r"|(?:api[_-]?key|token|password|secret)\s*[:=]\s*[^\s]+)"
)
_PUBLISHER_LOCKS: dict[Path, threading.RLock] = {}
_PUBLISHER_LOCKS_GUARD = threading.Lock()
_ACTIVITY_LOCK_OWNERS: set[tuple[int, Path]] = set()
_ACTIVITY_LOCK_OWNERS_GUARD = threading.Lock()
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


def _utf16_len(value: str) -> int:
    return len(value.encode("utf-16-le", errors="surrogatepass")) // 2


def _utf16_trim(value: str, limit: int) -> str:
    """Trim whole Unicode scalars to a UTF-16 code-unit bound."""
    if _utf16_len(value) <= limit:
        return value
    units = 0
    end = 0
    for char in value:
        width = 2 if ord(char) > 0xFFFF else 1
        if units + width > limit:
            break
        units += width
        end += 1
    return value[:end]


def _redact(value: str) -> str:
    return _CREDENTIALS.sub("[redacted]", value)


def _open_directory_at(root_fd: int, name: str, *, create: bool = False) -> int:
    if create:
        try:
            os.mkdir(name, mode=0o700, dir_fd=root_fd)
        except FileExistsError:
            pass
    return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)


def _open_regular_at(root_fd: int, parts: tuple[str, ...], flags: int, mode: int = 0o600) -> int:
    current = os.dup(root_fd)
    leaf_fd = None
    try:
        for part in parts[:-1]:
            next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current)
            os.close(current)
            current = next_fd
        # A FIFO without a writer must not block before the regular-file check runs.
        leaf_fd = os.open(parts[-1], flags | os.O_NONBLOCK | os.O_NOFOLLOW, mode, dir_fd=current)
        if not stat.S_ISREG(os.fstat(leaf_fd).st_mode):
            raise OSError("activity input is not a regular file")
        current_flags = fcntl.fcntl(leaf_fd, fcntl.F_GETFL)
        fcntl.fcntl(leaf_fd, fcntl.F_SETFL, current_flags & ~os.O_NONBLOCK)
        os.close(current)
        current = -1
        return leaf_fd
    except Exception:
        if leaf_fd is not None:
            os.close(leaf_fd)
        if current >= 0:
            os.close(current)
        raise


def _fdopen_checked(fd: int, mode: str, *args: Any, **kwargs: Any):
    """Transfer a leaf descriptor to a stream, or close it if that transfer fails."""
    try:
        return os.fdopen(fd, mode, *args, **kwargs)
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def _open_session_regular(session_dir: Path, parts: tuple[str, ...], flags: int, mode: int = 0o600) -> int:
    root_fd = os.open(session_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        return _open_regular_at(root_fd, parts, flags, mode)
    finally:
        os.close(root_fd)


def _finite_timestamp(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, ValueError):
        return False


def _finite(value: Any, default: float = 0.0) -> float:
    if type(value) not in (int, float):
        return default
    try:
        return float(value) if math.isfinite(value) else default
    except (OverflowError, ValueError):
        return default


def _sentence(value: Any) -> str:
    return _redact(_safe_text(value)).strip()


def _sentence_end(value: str, *, final: bool = False) -> int | None:
    """Find a boundary without finalising punctuation that a later chunk may extend."""
    for index, char in enumerate(value):
        if char not in ".!?":
            continue
        if index + 1 == len(value):
            if final:
                return index + 1
            continue
        if not value[index + 1].isspace():
            continue
        if char == ".":
            before = value[index - 1] if index else ""
            after = value[index + 1:]
            if before.isdigit() and after[:1].isdigit():
                continue
            if index > 0 and index + 1 < len(value) and value[index - 1].isalnum() and value[index + 1].isalnum():
                continue
        return index + 1 + len(value[index + 1:]) - len(value[index + 1:].lstrip())
    return None


def _valid_sentence(value: str) -> bool:
    if not value or _utf16_len(value) > MAX_PROGRESS_CHARS:
        return False
    end = _sentence_end(value, final=True)
    return end is not None and not value[end:].strip()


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
        self.session_dir = Path(session_dir).resolve()
        resolved = self.session_dir
        if session_id is not None and session_id != resolved.name:
            raise ValueError("live-turn session ID does not match its session directory")
        self.path = self.session_dir / ".state" / "live.json"
        self.highwater_path = self.path.with_name("live.seq")
        self.session_id = resolved.name
        self.clock = clock
        # Publishers in different already-open agents must serialize their turns as well as their files.
        self._lock = _publisher_lock(self.path.resolve())
        self._seq = max(self._read_seq(), self._read_highwater())
        self._started_at = 0.0
        self._active = False
        self._request_id: str | None = None
        self._progress: list[str] = []
        self._progress_parts = ""
        self._progress_dropping = False
        self._text = ""
        self._tools: dict[str, dict[str, Any]] = {}
        self._starts: dict[str, float] = {}
        self._terminal_tools: collections.OrderedDict[str, None] = collections.OrderedDict()
        self._active_tool: str | None = None
        self._active_started = 0.0
        self._last_write_mono = 0.0
        self._dirty = False
        self._timer: threading.Timer | None = None
        self._timer_token: object | None = None
        self._generation = 0
        self._published: dict[str, Any] | None = None
        self._published_full: dict[str, Any] | None = None
        self._last_published_seq = self._seq
        self._baseline_seq = self._seq
        self._baseline_owner: str | None = None
        self._stale = False
        self.last_error: Exception | None = None

    def _read_seq(self) -> int:
        try:
            info = self.path.lstat()
            if not stat.S_ISREG(info.st_mode) or self.path.is_symlink():
                return 0
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if (isinstance(data, dict) and data.get("schema") == SCHEMA
                    and data.get("session_id") == self.session_id and "seq" in data):
                seq = data["seq"]
                if type(seq) is not int or not 0 <= seq <= MAX_SEQUENCE:
                    return MAX_SEQUENCE
                return seq
        except FileNotFoundError:
            return 0
        except (OSError, ValueError, TypeError, UnicodeError):
            return MAX_SEQUENCE
        return 0

    def _read_highwater(self) -> int:
        try:
            value = self.highwater_path.read_text(encoding="ascii").strip()
            if not value.isdigit() or len(value) > 16:
                return MAX_SEQUENCE
            number = int(value)
            return number if 0 <= number <= MAX_SEQUENCE else MAX_SEQUENCE
        except FileNotFoundError:
            return 0
        except (OSError, ValueError):
            return MAX_SEQUENCE

    def _refresh_seq_locked(self) -> None:
        self._seq = max(self._seq, self._read_seq(), self._read_highwater())

    def _mark_stale_locked(self) -> None:
        self._stale = True
        self._dirty = False
        self.last_error = OSError("live state changed by another publisher")
        self._cancel_timer_locked()

    def _check_disk_baseline_locked(self) -> bool:
        """Refuse to adopt a sequence or owner published after the last owned write."""
        current = self._read_current()
        highwater = self._read_highwater()
        current_seq = current.get("seq") if current is not None else None
        expected_seq = self._last_published_seq if self._published_full is not None else self._baseline_seq
        expected_owner = (self._published_full.get("request_id") if self._published_full is not None
                          else self._baseline_owner)
        if highwater > expected_seq or (type(current_seq) is int and current_seq > expected_seq):
            self._mark_stale_locked()
            return False
        if type(current_seq) is int and current_seq == expected_seq:
            if current.get("request_id") != expected_owner:
                self._mark_stale_locked()
                return False
        return True

    def _capture_baseline_locked(self) -> None:
        current = self._read_current()
        self._baseline_seq = self._seq
        self._baseline_owner = (current.get("request_id") if current is not None
                                and isinstance(current.get("request_id"), str) else None)

    def _release_stale_locked(self) -> None:
        self._active = False
        self._active_tool = None
        self._request_id = None
        self._tools = {}
        self._starts = {}
        self._dirty = False
        self._generation += 1
        self._cancel_timer_locked()

    def start(self, request_id: str | None = None) -> None:
        try:
            with self._lock:
                if self._active:
                    return
                self._refresh_seq_locked()
                if self._seq >= MAX_SEQUENCE:
                    raise OverflowError("live-turn sequence exhausted; refusing to write")
                # Capture ownership before the initial write, including when that write fails.
                self._capture_baseline_locked()
                self._active = True
                self._stale = False
                self._request_id = _safe_text(request_id) or None
                self._started_at = _finite(self.clock())
                self._progress = []
                self._progress_parts = ""
                self._progress_dropping = False
                self._text = ""
                self._tools = {}
                self._starts = {}
                self._terminal_tools = collections.OrderedDict()
                self._active_tool = None
                self._active_started = self._started_at
                self._published = None
                self._published_full = None
                self._last_published_seq = self._seq
                self._dirty = True
                self._generation += 1
                self._cancel_timer_locked()
                self._write_locked(immediate=True, force=True)
        except Exception as exc:  # noqa: BLE001  (live metadata is advisory)
            self.last_error = exc
            self._active = False
            self._dirty = False

    def progress(self, chunk: Any, *, complete: bool = False) -> None:
        """Publish only bounded, redacted complete sentences, never raw thought fragments."""
        try:
            raw = _redact(_safe_text(chunk))
            with self._lock:
                if not self._active:
                    return
                if not raw and not complete:
                    return
                changed = False
                if complete:
                    # A complete unit explicitly ends the preceding thought part.
                    changed = self._drain_progress(final=True)
                    self._progress_parts = ""
                    self._progress_dropping = False
                self._progress_parts += raw
                changed = self._drain_progress(final=complete) or changed
                if complete:
                    self._progress_parts = ""
                    self._progress_dropping = False
                if changed:
                    self._dirty = True
                    self._write_locked()
        except Exception as exc:  # noqa: BLE001
            self.last_error = exc
            self._dirty = False

    def progress_part_end(self) -> None:
        """Finish a thought part without joining it to the next part or agent message."""
        try:
            with self._lock:
                if not self._active:
                    return
                changed = self._drain_progress(final=True)
                self._progress_parts = ""
                self._progress_dropping = False
                if changed:
                    self._dirty = True
                    self._write_locked()
        except Exception as exc:  # noqa: BLE001
            self.last_error = exc
            self._dirty = False

    def _drain_progress(self, *, final: bool) -> bool:
        """Drain whole units and discard an overlong unit through its next boundary."""
        changed = False
        while self._progress_parts:
            end = _sentence_end(self._progress_parts, final=final)
            if self._progress_dropping:
                if end is None:
                    # Retain only enough context to recognise a boundary spanning two chunks.
                    self._progress_parts = self._progress_parts[-2:]
                    return changed
                self._progress_parts = self._progress_parts[end:]
                self._progress_dropping = False
                continue
            if end is not None:
                candidate = _sentence(self._progress_parts[:end])
                if _utf16_len(candidate) > MAX_PROGRESS_CHARS:
                    # Discard an overlong complete unit without exposing its suffix.
                    self._progress_parts = self._progress_parts[end:]
                    continue
                if _valid_sentence(candidate) and self._progress[-1:] != [candidate]:
                    self._progress = [*(self._progress + [candidate])[-MAX_PROGRESS:]]
                    changed = True
                self._progress_parts = self._progress_parts[end:]
                continue
            # Leading separators belong to the prior sentence, not this unit's length budget.
            self._progress_parts = self._progress_parts.lstrip()
            if _utf16_len(self._progress_parts) > MAX_PROGRESS_CHARS:
                # No boundary yet: discard the whole overlong unit through its next boundary.
                self._progress_dropping = True
                self._progress_parts = self._progress_parts[-2:]
            return changed
        return changed

    def text(self, text: Any, *, force: bool = False) -> None:
        try:
            value = _utf16_trim(_redact(_safe_text(text)), MAX_TEXT)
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
                value = _utf16_trim(_redact(_safe_text(text)), MAX_TEXT)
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
                if tool_id in self._terminal_tools or (
                        prior and prior.get("status") in ("completed", "failed", "cancelled")):
                    return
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
                if status in ("completed", "failed", "cancelled"):
                    self._terminal_tools[tool_id] = None
                    self._terminal_tools.move_to_end(tool_id)
                    while len(self._terminal_tools) > MAX_TERMINAL_TOOLS:
                        self._terminal_tools.popitem(last=False)
                self._dirty = True
                lifecycle = prior is None or status != (prior or {}).get("status") or active != (
                    (prior or {}).get("status") in ("pending", "in_progress"))
                self._write_locked(immediate=lifecycle)
        except Exception as exc:  # noqa: BLE001
            self.last_error = exc
            self._dirty = False

    def _append_progress(self, sentence: str) -> None:
        text = _sentence(sentence)
        if _valid_sentence(text) and self._progress[-1:] != [text]:
            self._progress = [*(self._progress + [text])[-MAX_PROGRESS:]]

    def _read_current(self) -> dict[str, Any] | None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) and data.get("session_id") == self.session_id else None
        except (OSError, ValueError, TypeError, UnicodeError):
            return None

    def finish(self) -> None:
        try:
            with self._lock:
                if self._stale or not self._check_disk_baseline_locked():
                    self._release_stale_locked()
                    return
                self._active = False
                self._active_tool = None
                self._request_id = None
                self._tools = {}
                self._starts = {}
                self._terminal_tools = collections.OrderedDict()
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

    def _clock_now(self) -> float:
        now = _finite(self.clock())
        if self._started_at:
            now = max(now, self._started_at)
        if self._published_full is not None:
            now = max(now, _finite(self._published_full.get("updated_at", 0.0)))
        return now

    def _write_locked(self, *, immediate: bool = False, force: bool = False) -> None:
        if not self._dirty or self._stale:
            return
        delay = WRITE_INTERVAL_S - (time.monotonic() - self._last_write_mono)
        if immediate or delay <= 0:
            self._cancel_timer_locked()
            self._write_now_locked(self._clock_now(), force=force)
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
                explicit = generation is None and token is None
                if generation is not None and generation != self._generation:
                    return
                if token is not None and token is not self._timer_token:
                    return
                if token is not None:
                    self._timer = None
                    self._timer_token = None
                if explicit and self._active:
                    # Only an explicit flush makes a trailing punctuation mark final; timer writes do not.
                    changed = self._drain_progress(final=True)
                    self._progress_parts = ""
                    self._progress_dropping = False
                    if changed:
                        self._dirty = True
                if self._dirty and not self._stale:
                    self._write_now_locked(self._clock_now())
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
        if self._stale or not self._check_disk_baseline_locked():
            return
        self._refresh_seq_locked()
        if self._seq >= MAX_SEQUENCE:
            self.last_error = OverflowError("live-turn sequence exhausted; refusing to write")
            self._dirty = False
            self._cancel_timer_locked()
            return
        # A newer on-disk publisher owns the file even if this publisher never published its first write.
        current = self._read_current()
        if current is not None and type(current.get("seq")) is int and current["seq"] > self._seq:
            self._mark_stale_locked()
            return
        if self._published is not None and self._seq > self._last_published_seq:
            self._mark_stale_locked()
            return
        active_tool = None
        if self._active and self._active_tool in self._tools:
            item = self._tools[self._active_tool]
            started = self._starts.get(self._active_tool, self._active_started)
            elapsed = _finite(now - started) if now > started else 0.0
            active_tool = {"title": _utf16_trim(item["title"], MAX_TOOL_TITLE), "kind": item["tool_kind"],
                           "elapsed_s": round(elapsed, 3)}
        data = {
            "schema": SCHEMA, "session_id": _safe_text(self.session_id), "seq": self._seq + 1,
            "active": self._active, "started_at": _finite(self._started_at),
            "updated_at": max(_finite(now), _finite(self._started_at)),
            "request_id": self._request_id, "progress": list(self._progress) if self._active else [],
            "text": _utf16_trim(self._text, MAX_TEXT) if self._active else "",
            "tool_summary": _utf16_trim(tool_summary(list(self._tools.values())), MAX_TOOL_SUMMARY)
            if self._active else "",
            "active_tool": active_tool,
        }
        visible = self._visible(data)
        if not force and visible == self._published:
            self._dirty = False
            return
        payload = self._encode_payload(data)
        if payload is None:
            # Find the largest scalar-safe prefix whose complete JSON is within the byte budget.  Each added
            # scalar adds a positive encoded contribution, so binary search avoids one full encode per scalar.
            original = data["text"]
            low, high = 0, len(original)
            best_payload = None
            best_text = ""
            while low <= high:
                middle = (low + high) // 2
                candidate = original[:middle]
                data["text"] = candidate
                candidate_payload = self._encode_payload(data)
                if candidate_payload is not None:
                    best_payload = candidate_payload
                    best_text = candidate
                    low = middle + 1
                else:
                    high = middle - 1
            if best_payload is not None:
                data["text"] = best_text
                payload = best_payload
            else:
                data["text"] = ""
                payload = self._encode_payload(data)
        if payload is None:
            self.last_error = ValueError("live-turn metadata exceeded the encoded JSON budget")
            self._dirty = False
            self._cancel_timer_locked()
            return
        visible = self._visible(data)
        try:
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
                    return
            else:
                self._dirty = True
                self._cancel_timer_locked()
                return
        # A successful retry follows the same bookkeeping as the initial successful write.
        self._seq = data["seq"]
        self._last_published_seq = self._seq
        self._last_write_mono = time.monotonic()
        self._dirty = False
        self._published = visible
        self._published_full = dict(data)
        self.last_error = None
        self._write_highwater()

    @staticmethod
    def _encode_payload(data: dict[str, Any]) -> bytes | None:
        try:
            payload = (json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode(
                "utf-8", errors="replace")
        except (ValueError, TypeError, UnicodeError):
            return None
        return payload if len(payload) <= MAX_JSON_BYTES else None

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


ACTIVITY_SCHEMA = "agents-turn-activity-v1"
ACTIVITY_SUMMARY_SCHEMA = "agents-turn-activity-summary-v1"
ACTIVITY_HISTORY_SCHEMA = "agents-turn-activity-history-v1"
ACTIVITY_MAX_OPS = 64
ACTIVITY_SHOWN_OPS = 32
ACTIVITY_MAX_JSON_BYTES = 16384
ACTIVITY_HISTORY = 64
ACTIVITY_HISTORY_BYTES = 16384
ACTIVITY_BINDING_SCHEMA = "agents-turn-activity-binding-v1"
ACTIVITY_MAX_EVICTED = 256
ACTIVITY_MAX_LATE_TERMINAL = 256
MAX_PURPOSE_BYTES = 48
MAX_LABEL_BYTES = 24
MAX_SUMMARY_BYTES = 80
ACTIVITY_STATUSES = frozenset({"pending", "running", "completed", "failed", "cancelled", "interrupted", "unknown"})
TERMINAL_ACTIVITY_STATUSES = frozenset({"completed", "failed", "cancelled", "interrupted", "unknown"})
_ACTIVITY_PURPOSES = frozenset({
    "Working", "Using tool", "Reading files", "Editing files", "Running command", "Running tests",
})
_SHELL_OPERATORS = re.compile(r"(?:&&|\|\||[;|&`<>{}]|\$\(|\$\{|>>?|<|\n|\r)")
_SHELL_EXPANSION = re.compile(r"(?:\$\w|\$\(|\$\{|`|[?*~])")
_SAFE_WORD = re.compile(r"^[A-Za-z0-9_.=/+-]+$")
_OPAQUE_ID = re.compile(r"^[0-9a-f]{32}$")
_SUMMARY_TEXT = re.compile(
    r"(?:[0-9]+ operations? · [0-9]+s|Failed|Cancelled|Interrupted|Working)"
    r"(?: · [0-9]+ (?:failed|cancelled|interrupted))*"
)


def _utf8_trim(value: str, limit: int) -> str:
    encoded = value.encode("utf-8", errors="replace")
    return value if len(encoded) <= limit else encoded[:limit].decode("utf-8", errors="ignore")


def classify_command(command: Any) -> tuple[str, str | None, str]:
    """Classify a small command grammar without retaining arguments or paths."""
    if not isinstance(command, str) or not command or len(command.encode("utf-8", errors="replace")) > 4096:
        return "bash", None, "Running command"
    if _SHELL_OPERATORS.search(command) or _SHELL_EXPANSION.search(command):
        return "bash", None, "Running command"
    try:
        words = shlex.split(command, posix=True)
    except (ValueError, TypeError):
        return "bash", None, "Running command"
    if not words or any(not _SAFE_WORD.fullmatch(word) for word in words):
        return "bash", None, "Running command"
    if len(words) == 2 and words[0] == "git" and words[1] in ("status", "diff"):
        return "git", words[1], "Running command"
    if words[0] in ("pytest", "py.test") and all(
            word in ("-q", "--quiet", "-x", "--exitfirst") for word in words[1:]):
        return "pytest", None, "Running tests"
    if ((len(words) == 2 and words[0] in ("python", "python3", "py") and words[1] == "unittest")
            or (len(words) == 3 and words[0] in ("python", "python3", "py")
                and words[1:] == ["-m", "unittest"])):
        return "python", "unittest", "Running tests"
    if len(words) == 2 and words[0] == "cargo" and words[1] in ("test", "check", "build"):
        return "cargo", words[1], "Running tests" if words[1] == "test" else "Running command"
    return "bash", None, "Running command"


def classify_tool(tool_kind: Any, command: Any = None) -> tuple[str, str | None, str]:
    kind = _kind(tool_kind) if isinstance(tool_kind, str) else "other"
    if kind == "execute" and isinstance(command, str) and command:
        return classify_command(command)
    if kind in ("read", "search", "fetch"):
        return "read", None, "Reading files"
    if kind in ("edit", "delete", "move"):
        return "edit", None, "Editing files"
    if kind == "execute":
        return "bash", None, "Running command"
    if kind == "think":
        return "think", None, "Working"
    return "tool", None, "Using tool"


def _activity_json(data: dict[str, Any]) -> bytes:
    return (json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")


def _atomic_activity_write(path: Path, payload: bytes, *, before_replace: Callable[[], bool] | None = None) -> None:
    directory = path.parent
    if directory.is_symlink() or directory.parent.is_symlink() or path.is_symlink():
        raise OSError("unsafe activity state path")
    directory.mkdir(parents=True, exist_ok=True)
    if directory.is_symlink() or directory.parent.is_symlink() or not directory.is_dir() or path.is_symlink():
        raise OSError("unsafe activity state path")
    fd, temporary = tempfile.mkstemp(prefix=".activity.", suffix=".tmp", dir=str(directory))
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        else:
            os.chmod(temporary, 0o600)
        with os.fdopen(fd, "wb") as stream:
            fd = -1
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if path.is_symlink():
            raise OSError("activity state path became a symlink")
        if before_replace is not None and not before_replace():
            raise OSError(errno.ELOOP, "activity lock name changed")
        os.replace(temporary, path)
        temporary = ""
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
            raise OSError("unsafe activity state permissions")
    finally:
        if fd >= 0:
            os.close(fd)
        if temporary:
            try:
                os.unlink(temporary)
            except OSError:
                pass


class TurnActivity:
    """Private bounded display activity; provider payloads never enter its records or files."""

    def __init__(self, session_dir: Path, session_id: str | None = None,
                 wall_clock: Callable[[], float] = time.time, mono_clock: Callable[[], float] = time.monotonic) -> None:
        self.session_dir = Path(session_dir).resolve()
        self.session_id = self.session_dir.name if session_id is None else _safe_text(session_id)
        self._activity_enabled = bool(self.session_id) and not any(
            ord(char) < 32 or ord(char) == 127 for char in self.session_id)
        if len(self.session_id.encode("utf-8", errors="replace")) > 128:
            self._activity_enabled = False
        self.path = self.session_dir / ".state" / "activity.json"
        self.history_path = self.session_dir / ".state" / "activity-history.json"
        self.binding_path = self.session_dir / ".state" / "activity-binding.json"
        self.lock_path = self.session_dir / ".state" / "activity.lock"
        self.wall_clock = wall_clock
        self.mono_clock = mono_clock
        self._lock = threading.RLock()
        self._file_lock_state = threading.local()
        self._turn_id = uuid.uuid4().hex
        self._records: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []
        self._starts: dict[str, float] = {}
        self._seen: set[str] = set()
        self._evicted: collections.OrderedDict[str, None] = collections.OrderedDict()
        self._evicted_open: collections.OrderedDict[str, None] = collections.OrderedDict()
        self._late_terminal: collections.OrderedDict[str, str] = collections.OrderedDict()
        self._open: set[str] = set()
        self._total = 0
        self._failed = 0
        self._cancelled = 0
        self._started_wall = 0.0
        self._started_mono = 0.0
        self._last_turn_elapsed_ms = 0
        self._last_operation_elapsed: dict[str, int] = {}
        self._updated_wall = 0.0
        self._revision = 0
        self._state = "running"
        self._started = False
        self._finished = False
        self._available = False
        self._final_snapshot: dict[str, Any] | None = None
        self._final_summary: dict[str, Any] | None = None
        self._history_published = False
        self._history: list[dict[str, Any]] = []
        self.last_error: Exception | None = None
        self._history = self._read_history()

    def _open_safe_read(self, path: Path, *, strict: bool = False) -> int | None:
        try:
            relative = path.relative_to(self.session_dir)
            return _open_session_regular(self.session_dir, relative.parts, os.O_RDONLY)
        except (OSError, ValueError):
            if strict:
                raise
            return None

    def _safe_read_path(self, path: Path) -> bool:
        fd = self._open_safe_read(path)
        if fd is None:
            return False
        os.close(fd)
        return True

    def _read_private_json(self, path: Path, max_bytes: int, *, strict: bool = False) -> Any:
        if not strict and not path.exists() and not path.is_symlink():
            raise FileNotFoundError(path)
        fd = self._open_safe_read(path, strict=strict)
        if fd is None:
            raise ValueError("unsafe activity input")
        with _fdopen_checked(fd, "r", encoding="utf-8") as stream:
            if os.fstat(stream.fileno()).st_size > max_bytes:
                raise ValueError("activity input is too large")
            return json.load(stream)

    def _read_history(self, *, strict: bool = False) -> list[dict[str, Any]]:
        try:
            value = self._read_private_json(self.history_path, ACTIVITY_HISTORY_BYTES)
            summaries = value.get("summaries") if isinstance(value, dict) else None
            if (not isinstance(value, dict) or value.get("schema") != ACTIVITY_HISTORY_SCHEMA
                    or not isinstance(summaries, list)):
                if strict:
                    raise ValueError("invalid activity history")
                return []
            retained = summaries[-ACTIVITY_HISTORY:]
            valid = [item for item in retained if self._valid_summary(item)]
            if strict and len(valid) != len(retained):
                raise ValueError("invalid activity history summary")
            return valid
        except FileNotFoundError:
            return []
        except (OSError, ValueError, TypeError, UnicodeError, RecursionError):
            if strict:
                raise
            return []

    @staticmethod
    def _valid_summary(value: Any) -> bool:
        if not isinstance(value, dict) or set(value) != {
                "schema", "turn_id", "revision", "state", "summary", "counts", "detail"}:
            return False
        if value["schema"] != ACTIVITY_SUMMARY_SCHEMA or value["state"] not in {
                "running", "final", "failed", "cancelled", "interrupted", "unknown"}:
            return False
        if not isinstance(value["turn_id"], str) or not _OPAQUE_ID.fullmatch(value["turn_id"]):
            return False
        if type(value["revision"]) is not int or value["revision"] < 1:
            return False
        summary = value["summary"]
        if (not isinstance(summary, str) or len(summary.encode("utf-8", errors="replace")) > MAX_SUMMARY_BYTES
                or not _SUMMARY_TEXT.fullmatch(summary)):
            return False
        counts = value["counts"]
        if not isinstance(counts, dict) or set(counts) != {
                "total", "shown", "failed", "cancelled", "truncated"}:
            return False
        if any(type(counts[key]) is not int or counts[key] < 0 for key in
               ("total", "shown", "failed", "cancelled")):
            return False
        if type(counts["truncated"]) is not bool:
            return False
        if counts["shown"] > ACTIVITY_SHOWN_OPS or counts["shown"] > counts["total"]:
            return False
        if counts["failed"] + counts["cancelled"] > counts["total"]:
            return False
        if counts["truncated"] != (counts["total"] > counts["shown"]):
            return False
        detail = value["detail"]
        return (isinstance(detail, dict) and set(detail) == {"available", "revision"}
                and type(detail["available"]) is bool and type(detail["revision"]) is int
                and detail["revision"] == value["revision"])

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self._started and not self._finished:
                return self.snapshot()
            if not self._activity_enabled:
                self._started = True
                self._disable_locked()
                return self.snapshot()
            self._turn_id = uuid.uuid4().hex
            self._records, self._order, self._starts = {}, [], {}
            self._seen, self._open = set(), set()
            self._evicted, self._evicted_open = collections.OrderedDict(), collections.OrderedDict()
            self._late_terminal = collections.OrderedDict()
            self._total = self._failed = self._cancelled = 0
            self._started_wall = _finite(self.wall_clock())
            self._started_mono = _finite(self.mono_clock())
            self._last_turn_elapsed_ms = 0
            self._last_operation_elapsed = {}
            self._updated_wall = self._started_wall
            self._revision += 1
            self._state = "running"
            self._started = True
            self._finished = False
            self._available = True
            self._final_snapshot = None
            self._final_summary = None
            self._history_published = False

            def publish() -> bool:
                try:
                    if not self._write_locked(force=True):
                        raise OSError("activity snapshot was not published")
                except Exception as exc:  # noqa: BLE001  (activity is advisory)
                    self.last_error = exc
                    self._disable_locked()
                    return False
                try:
                    self._retire_all_history_locked()
                except Exception as exc:  # noqa: BLE001  (history eviction is advisory)
                    self.last_error = exc
                return True

            try:
                completed = self._with_file_lock(publish)
                if not completed and self._available:
                    raise OSError("activity lock was not available")
            except Exception as exc:  # noqa: BLE001  (activity is advisory)
                self.last_error = exc
                self._disable_locked()
            return self.snapshot()

    def _disable_locked(self) -> None:
        self._finished = True
        self._available = False
        self._records = {}
        self._order = []
        self._starts = {}
        self._seen = set()
        self._evicted = collections.OrderedDict()
        self._evicted_open = collections.OrderedDict()
        self._late_terminal = collections.OrderedDict()
        self._open = set()
        self._history_published = False

    def _ensure_started(self) -> None:
        if not self._started:
            self.start()

    def _elapsed_ms(self, occurrence: str | None = None, now: float | None = None) -> int:
        if now is None:
            now = _finite(self.mono_clock())
        start = self._starts.get(occurrence, self._started_mono) if occurrence else self._started_mono
        elapsed = max(0, int((now - start) * 1000)) if now >= start else 0
        elapsed = min(elapsed, 2**63 - 1)
        if occurrence is None:
            self._last_turn_elapsed_ms = max(self._last_turn_elapsed_ms, elapsed)
            return self._last_turn_elapsed_ms
        previous = self._last_operation_elapsed.get(occurrence, 0)
        self._last_operation_elapsed[occurrence] = max(previous, elapsed)
        return self._last_operation_elapsed[occurrence]

    def _counts(self, shown: int) -> dict[str, Any]:
        return {"total": self._total, "shown": shown, "failed": self._failed,
                "cancelled": self._cancelled, "truncated": self._total > shown}

    def _summary_text(self, state: str | None = None, now: float | None = None) -> str:
        state = state or self._state
        if state in ("failed", "interrupted") or (state == "cancelled" and not self._failed):
            return state.capitalize()
        noun = "operation" if self._total == 1 else "operations"
        base = f"{self._total} {noun} · {self._elapsed_ms(now=now) // 1000}s"
        suffixes = []
        if self._failed:
            suffixes.append(f"{self._failed} failed")
        if self._cancelled:
            suffixes.append(f"{self._cancelled} cancelled")
        candidate = base + "".join(" · " + suffix for suffix in suffixes)
        while suffixes and (len(candidate.encode("utf-8", errors="replace")) > MAX_SUMMARY_BYTES
                            or not _SUMMARY_TEXT.fullmatch(candidate)):
            suffixes.pop()
            candidate = base + "".join(" · " + suffix for suffix in suffixes)
        return candidate if len(candidate.encode("utf-8", errors="replace")) <= MAX_SUMMARY_BYTES \
            and _SUMMARY_TEXT.fullmatch(candidate) else "Working"

    def _snapshot_locked_at(self, now: float) -> dict[str, Any]:
        ops = []
        for occurrence in self._order[-ACTIVITY_SHOWN_OPS:]:
            item = self._records[occurrence]
            duration = (self._elapsed_ms(occurrence, now) if item["status"] in ("pending", "running")
                        else item["duration_ms"])
            ops.append({"call_id": occurrence, "verb": item["verb"], "subcommand": item["subcommand"],
                        "purpose": item["purpose"], "status": item["status"], "duration_ms": duration,
                        "result_code": item["result_code"]})
        data = {"schema": ACTIVITY_SCHEMA, "session_id": self.session_id, "turn_id": self._turn_id,
                "revision": self._revision, "started_at": self._started_wall, "updated_at": self._updated_wall,
                "state": self._state, "summary": self._summary_text(now=now), "ops": ops,
                "counts": self._counts(len(ops)),
                "detail": {"available": self._available, "revision": self._revision}}
        while len(_activity_json(data)) > ACTIVITY_MAX_JSON_BYTES and data["ops"]:
            data["ops"].pop(0)
            data["counts"]["shown"] = len(data["ops"])
            data["counts"]["truncated"] = data["counts"]["total"] > len(data["ops"])
        if len(_activity_json(data)) > ACTIVITY_MAX_JSON_BYTES:
            data.update(session_id="unknown", ops=[], summary="Working")
            data["counts"] = self._counts(0)
            data["detail"] = {"available": False, "revision": self._revision}
        return data

    def _snapshot_locked(self) -> dict[str, Any]:
        if self._final_snapshot is not None:
            return copy.deepcopy(self._final_snapshot)
        return self._snapshot_locked_at(_finite(self.mono_clock()))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()

    def _write_locked(self, *, force: bool = False) -> bool:
        if not self._available or self._finished:
            return False
        payload = _activity_json(self._snapshot_locked_at(_finite(self.mono_clock())))
        if len(payload) > ACTIVITY_MAX_JSON_BYTES:
            raise ValueError("activity snapshot exceeded its byte budget")
        attempted = False

        def write() -> bool:
            nonlocal attempted
            attempted = True
            if not force:
                try:
                    persisted = self._read_private_json(self.path, ACTIVITY_MAX_JSON_BYTES)
                except FileNotFoundError:
                    persisted = None
                if persisted is not None:
                    if not isinstance(persisted, dict) or persisted.get("turn_id") != self._turn_id:
                        return False
                    if type(persisted.get("revision")) is int and persisted["revision"] > self._revision:
                        return False
            _atomic_activity_write(self.path, payload)
            return True

        completed = self._with_snapshot_lock(write)
        if not attempted:
            raise OSError("activity lock was not available")
        return completed

    def _complete(self, occurrence: str, status: str, result_code: Any = None) -> None:
        item = self._records.get(occurrence)
        if item is None or item["status"] in TERMINAL_ACTIVITY_STATUSES:
            return
        item["status"] = status
        item["duration_ms"] = self._elapsed_ms(occurrence)
        item["result_code"] = (result_code if type(result_code) is int
                               and item["result_code_allowed"] and status != "unknown"
                               and -2147483648 <= result_code <= 2147483647
                               and status in TERMINAL_ACTIVITY_STATUSES else None)
        self._open.discard(occurrence)
        if status == "failed":
            self._failed += 1
        elif status == "cancelled":
            self._cancelled += 1

    def operation(self, occurrence: str, kind: Any = None, *, command: Any = None, status: str = "running",
                  result_code: Any = None, started: float | None = None) -> str:
        """Start one actual operation; only an opaque runtime ID is accepted as public identity."""
        with self._lock:
            self._ensure_started()
            if self._finished or not self._available:
                return occurrence if isinstance(occurrence, str) else uuid.uuid4().hex
            if not isinstance(occurrence, str) or not _OPAQUE_ID.fullmatch(occurrence):
                occurrence = uuid.uuid4().hex
            if occurrence in self._late_terminal:
                return occurrence
            if occurrence in self._evicted_open:
                self.update(occurrence, status=status, result_code=result_code)
                return occurrence
            if occurrence in self._evicted:
                return occurrence
            if occurrence in self._seen:
                self.update(occurrence, status=status, result_code=result_code)
                return occurrence
            if not isinstance(status, str):
                status = "unknown"
            if status == "in_progress":
                status = "running"
            if status not in ACTIVITY_STATUSES:
                status = "unknown"
            self._total += 1
            verb, subcommand, purpose = classify_tool(kind, command)
            purpose = purpose if purpose in _ACTIVITY_PURPOSES else "Working"
            self._records[occurrence] = {
                "verb": _utf8_trim(verb, MAX_LABEL_BYTES),
                "subcommand": _utf8_trim(subcommand or "", MAX_LABEL_BYTES) or None,
                "purpose": _utf8_trim(purpose, MAX_PURPOSE_BYTES),
                "status": status if status in ("pending", "running") else "running", "duration_ms": 0,
                "result_code": None,
                "result_code_allowed": isinstance(kind, str) and kind in ("execute", "bash"),
            }
            self._order.append(occurrence)
            self._starts[occurrence] = _finite(self.mono_clock()) if started is None else _finite(started)
            self._seen.add(occurrence)
            self._open.add(occurrence)
            while len(self._order) > ACTIVITY_MAX_OPS:
                dropped = self._order.pop(0)
                self._records.pop(dropped, None)
                self._starts.pop(dropped, None)
                self._last_operation_elapsed.pop(dropped, None)
                was_open = dropped in self._open
                self._open.discard(dropped)
                self._seen.discard(dropped)
                self._evicted[dropped] = None
                self._evicted.move_to_end(dropped)
                if was_open:
                    self._evicted_open[dropped] = None
                    self._evicted_open.move_to_end(dropped)
                while len(self._evicted) > ACTIVITY_MAX_EVICTED:
                    self._evicted.popitem(last=False)
                while len(self._evicted_open) > ACTIVITY_MAX_EVICTED:
                    self._evicted_open.popitem(last=False)
            if status in TERMINAL_ACTIVITY_STATUSES:
                self._late_terminal.pop(occurrence, None)
                self._complete(occurrence, status, result_code)
            self._revision += 1
            self._updated_wall = max(_finite(self.wall_clock()), self._updated_wall)
            try:
                self._write_locked()
            except Exception as exc:  # noqa: BLE001
                self.last_error = exc
                self._disable_locked()
            return occurrence

    def update(self, occurrence: str, *, status: str, result_code: Any = None) -> None:
        with self._lock:
            if not isinstance(occurrence, str):
                return
            if occurrence in self._evicted_open:
                if isinstance(status, str) and status in TERMINAL_ACTIVITY_STATUSES:
                    self._record_evicted_terminal(occurrence, status)
                return
            if occurrence not in self._records or occurrence not in self._open:
                return
            if not isinstance(status, str):
                status = "unknown"
            if status == "in_progress":
                status = "running"
            if status not in ACTIVITY_STATUSES:
                status = "unknown"
            if status in ("pending", "running"):
                self._records[occurrence]["status"] = status
            else:
                self._complete(occurrence, status, result_code)
            self._revision += 1
            self._updated_wall = max(_finite(self.wall_clock()), self._updated_wall)
            try:
                self._write_locked()
            except Exception as exc:  # noqa: BLE001
                self.last_error = exc
                self._disable_locked()

    def _record_evicted_terminal(self, occurrence: str, status: str) -> None:
        if occurrence in self._late_terminal:
            return
        self._evicted_open.pop(occurrence, None)
        if status == "failed":
            self._failed += 1
        elif status == "cancelled":
            self._cancelled += 1
        self._late_terminal[occurrence] = status
        self._late_terminal.move_to_end(occurrence)
        while len(self._late_terminal) > ACTIVITY_MAX_LATE_TERMINAL:
            self._late_terminal.popitem(last=False)
        self._revision += 1
        self._updated_wall = max(_finite(self.wall_clock()), self._updated_wall)
        try:
            self._write_locked()
        except Exception as exc:  # noqa: BLE001
            self.last_error = exc
            self._disable_locked()

    def finish(self, state: str = "final") -> dict[str, Any]:
        with self._lock:
            if not self._started:
                self.start()
            if self._finished:
                if self._final_summary is not None:
                    return copy.deepcopy(self._final_summary)
                return self._unavailable_summary()
            if state not in ("final", "failed", "cancelled", "interrupted"):
                state = "failed"
            self._state = state
            for occurrence in list(self._open):
                terminal = ("interrupted" if state == "interrupted" else "cancelled" if state == "cancelled"
                            else "unknown")
                self._complete(occurrence, terminal)
            self._revision += 1
            self._updated_wall = max(_finite(self.wall_clock()), self._updated_wall)
            now = _finite(self.mono_clock())
            snapshot = self._snapshot_locked_at(now)
            snapshot["state"] = state
            snapshot["summary"] = self._summary_text(state, now=now)
            summary = {"schema": ACTIVITY_SUMMARY_SCHEMA, "turn_id": self._turn_id, "revision": self._revision,
                       "state": state, "summary": snapshot["summary"], "counts": snapshot["counts"],
                       "detail": dict(snapshot["detail"])}
            self._final_snapshot = snapshot
            self._final_summary = summary
            self._finished = True
            self._available = False
            attempted = False

            def publish() -> bool:
                nonlocal attempted
                attempted = True
                try:
                    written = self._write_final_activity(snapshot)
                    if not written:
                        # A newer owner retains its detail; this summary must not retire it.
                        self._mark_unpublished(snapshot, summary)
                        self._history_published = self._append_history_locked(summary, available=False)
                        return True
                    self._history_published = self._append_history_locked(summary)
                    if not self._history_published:
                        self._mark_unpublished(snapshot, summary)
                        self._retire_unpublished_detail(snapshot)
                except Exception as exc:  # noqa: BLE001  (publication is advisory)
                    self.last_error = exc
                    self._history_published = False
                    self._mark_unpublished(snapshot, summary)
                    self._retire_unpublished_detail(snapshot)
                return True

            try:
                completed = self._with_file_lock(publish)
                if not completed and not attempted:
                    # A symlinked or missing lock cannot protect history or bindings. A
                    # guarded snapshot correction is still safe for our own old snapshot.
                    self.last_error = OSError("activity lock was not available")
                    self._history_published = False
                    self._mark_unpublished(snapshot, summary)
                    self._retire_unpublished_detail(snapshot)
                elif not completed:
                    raise OSError("activity publication was not completed")
            except Exception as exc:  # noqa: BLE001  (publication is advisory, never reopens the turn)
                self.last_error = exc
                self._history_published = False
                self._mark_unpublished(snapshot, summary)
                self._retire_unpublished_detail(snapshot)
            return copy.deepcopy(self._final_summary)

    def _mark_unpublished(self, snapshot: dict[str, Any], summary: dict[str, Any]) -> None:
        detail = {"available": False, "revision": self._revision}
        snapshot["detail"] = detail
        summary["detail"] = dict(detail)
        self._final_summary["detail"] = dict(detail)
        self._final_snapshot["detail"] = dict(detail)

    def _write_final_activity(self, snapshot: dict[str, Any]) -> bool:
        attempted = False

        def write() -> bool:
            nonlocal attempted
            attempted = True
            try:
                persisted = self._read_private_json(self.path, ACTIVITY_MAX_JSON_BYTES)
            except FileNotFoundError:
                persisted = None
            if persisted is not None:
                if not isinstance(persisted, dict) or persisted.get("turn_id") != self._turn_id:
                    return False
                if type(persisted.get("revision")) is int and persisted["revision"] > self._revision:
                    return False
            _atomic_activity_write(self.path, _activity_json(snapshot))
            return True

        completed = self._with_snapshot_lock(write)
        if not attempted:
            raise OSError("activity lock was not available")
        return completed

    def _retire_unpublished_detail(self, snapshot: dict[str, Any] | None = None) -> None:
        def retire() -> bool:
            try:
                persisted = self._read_private_json(self.path, ACTIVITY_MAX_JSON_BYTES)
            except FileNotFoundError:
                return False
            if not isinstance(persisted, dict) or persisted.get("turn_id") != self._turn_id:
                return False
            revision = persisted.get("revision")
            if snapshot is None:
                if revision != self._revision:
                    return False
                corrected = dict(persisted)
            else:
                if type(revision) is int and revision > self._revision:
                    return False
                corrected = snapshot
            corrected["detail"] = {"available": False, "revision": self._revision}
            _atomic_activity_write(self.path, _activity_json(corrected))
            return True

        try:
            self._with_snapshot_lock(retire)
        except Exception as exc:  # noqa: BLE001  (availability is advisory)
            self.last_error = exc

    def _unavailable_summary(self) -> dict[str, Any]:
        return {"schema": ACTIVITY_SUMMARY_SCHEMA, "turn_id": self._turn_id, "revision": self._revision,
                "state": self._state, "summary": "Working", "counts": self._counts(0),
                "detail": {"available": False, "revision": self._revision}}

    def summary(self, state: str | None = None) -> dict[str, Any]:
        with self._lock:
            if self._final_summary is not None:
                return copy.deepcopy(self._final_summary)
            if self._finished:
                return self._unavailable_summary()
            snapshot = self._snapshot_locked()
            state = state or self._state
            return {"schema": ACTIVITY_SUMMARY_SCHEMA, "turn_id": self._turn_id, "revision": self._revision,
                    "state": state, "summary": snapshot["summary"] if state == self._state
                    else self._summary_text(state), "counts": snapshot["counts"], "detail": snapshot["detail"]}

    def _write_history_entries_locked(self, history: list[dict[str, Any]]) -> None:
        if not self._activity_lock_valid():
            raise OSError(errno.ELOOP, "activity lock name changed")
        self._history = history[-ACTIVITY_HISTORY:]
        payload = _activity_json({"schema": ACTIVITY_HISTORY_SCHEMA, "summaries": self._history})
        while len(payload) > ACTIVITY_HISTORY_BYTES and self._history:
            self._history.pop(0)
            payload = _activity_json({"schema": ACTIVITY_HISTORY_SCHEMA, "summaries": self._history})
        _atomic_activity_write(self.history_path, payload, before_replace=self._activity_lock_valid)

    def _retire_detail_locked(self, turn_id: str, summary: dict[str, Any] | None,
                              snapshot: dict[str, Any] | None) -> None:
        """A newer full snapshot evicts old detail rather than advertising false availability."""
        if summary is not None and summary.get("turn_id") == turn_id:
            summary["detail"] = {"available": False, "revision": summary.get("revision")}
        if snapshot is not None and snapshot.get("turn_id") == turn_id:
            snapshot["detail"] = {"available": False, "revision": snapshot.get("revision")}
        self._with_file_lock(lambda: self._retire_history_locked(turn_id))

    def _retire_all_history_locked(self) -> None:
        def retire() -> bool:
            history = self._read_history(strict=True)
            changed = False
            for index, item in enumerate(history):
                if item.get("detail", {}).get("available") is True:
                    item = dict(item)
                    item["detail"] = {"available": False, "revision": item["revision"]}
                    history[index] = item
                    changed = True
            if changed:
                self._write_history_entries_locked(history)
            return True

        self._with_file_lock(retire)

    def _retire_history_locked(self, turn_id: str) -> None:
        history = self._read_history(strict=True)
        changed = False
        for index, item in enumerate(history):
            if item.get("turn_id") == turn_id and item.get("detail", {}).get("available") is True:
                item = dict(item)
                item["detail"] = {"available": False, "revision": item["revision"]}
                history[index] = item
                changed = True
        if changed:
            self._write_history_entries_locked(history)

    def _with_snapshot_lock(self, operation: Callable[[], Any]) -> bool:
        return self._with_file_lock(operation, snapshot=True)

    def _activity_lock_matches(self, identity: Any) -> bool:
        if identity is None:
            return False
        try:
            info = self.lock_path.lstat()
            return (stat.S_ISREG(info.st_mode) and stat.S_ISREG(identity.st_mode)
                    and (info.st_dev, info.st_ino) == (identity.st_dev, identity.st_ino))
        except (OSError, ValueError):
            return False

    def _activity_lock_valid(self) -> bool:
        state = self._file_lock_state
        return (bool(getattr(state, "activity_locked", False))
                and self._activity_lock_matches(getattr(state, "activity_lock_identity", None)))

    def _with_file_lock(self, operation: Callable[[], Any], *, snapshot: bool = False) -> bool:
        state = self._file_lock_state
        depth = getattr(state, "depth", 0)
        if depth:
            # History and bindings must never run under the directory-only snapshot fallback.
            if not snapshot and not self._activity_lock_valid():
                return False
            state.depth = depth + 1
            try:
                return operation() is True
            finally:
                state.depth = depth
        owner = (threading.get_ident(), self.session_dir)
        with _ACTIVITY_LOCK_OWNERS_GUARD:
            if owner in _ACTIVITY_LOCK_OWNERS:
                return False
        root_fd = None
        directory_fd = None
        directory_locked = False
        completed = False
        try:
            if self.session_dir.is_symlink():
                return False
            self.session_dir.mkdir(parents=True, exist_ok=True)
            if not self.session_dir.is_dir() or self.session_dir.is_symlink():
                return False
            root_fd = os.open(self.session_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            directory_fd = _open_directory_at(root_fd, ".state", create=True)
            if fcntl is not None:
                # Every publisher uses this order: state directory, then activity.lock.
                fcntl.flock(directory_fd, fcntl.LOCK_EX)
            directory_locked = True
            with _ACTIVITY_LOCK_OWNERS_GUARD:
                # Same-thread callbacks cannot re-enter another instance while this lock is held.
                _ACTIVITY_LOCK_OWNERS.add(owner)
            state.depth = 1
            state.activity_locked = False
            lock_stream = None
            try:
                lock_fd = _open_regular_at(directory_fd, ("activity.lock",), os.O_RDWR | os.O_CREAT)
                lock_stream = _fdopen_checked(lock_fd, "a+")
                if fcntl is not None:
                    fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
                state.activity_lock_identity = os.fstat(lock_stream.fileno())
                if not self._activity_lock_matches(state.activity_lock_identity):
                    raise OSError(errno.ELOOP, "activity lock name changed")
            except OSError:
                if lock_stream is not None:
                    lock_stream.close()
                # Only an unsafe named lock may use the directory-only snapshot fallback.
                # Other I/O errors must fail closed rather than publishing without reconciliation.
                if not snapshot or not self.lock_path.is_symlink():
                    raise
                lock_stream = None
            if lock_stream is None:
                completed = operation() is True
            else:
                state.activity_locked = True
                try:
                    if not self._activity_lock_matches(state.activity_lock_identity):
                        raise OSError(errno.ELOOP, "activity lock name changed")
                    completed = operation() is True
                finally:
                    state.activity_locked = False
                    state.activity_lock_identity = None
                    try:
                        if fcntl is not None:
                            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
                    finally:
                        lock_stream.close()
        except FileNotFoundError:
            return False
        except OSError as exc:
            if exc.errno not in (errno.ENOENT, errno.ENOTDIR, errno.EISDIR, errno.ELOOP):
                raise
            return False
        finally:
            state.depth = 0
            state.activity_locked = False
            state.activity_lock_identity = None
            with _ACTIVITY_LOCK_OWNERS_GUARD:
                _ACTIVITY_LOCK_OWNERS.discard(owner)
            try:
                if directory_locked and fcntl is not None:
                    fcntl.flock(directory_fd, fcntl.LOCK_UN)
            finally:
                if directory_fd is not None:
                    os.close(directory_fd)
                if root_fd is not None:
                    os.close(root_fd)
        return completed

    @staticmethod
    def _valid_binding(value: Any) -> bool:
        if not isinstance(value, dict) or set(value) != {"turn_id", "revision", "journal"}:
            return False
        if not isinstance(value["turn_id"], str) or not _OPAQUE_ID.fullmatch(value["turn_id"]):
            return False
        if type(value["revision"]) is not int or value["revision"] < 1:
            return False
        journal = value["journal"]
        if not isinstance(journal, dict) or set(journal) != {"kind", "turn", "ts", "offset", "sha256"}:
            return False
        if journal["kind"] != "assistant" or type(journal["turn"]) is not int or journal["turn"] < 0:
            return False
        if not _finite_timestamp(journal["ts"]):
            return False
        if type(journal["offset"]) is not int or journal["offset"] < 0:
            return False
        return isinstance(journal["sha256"], str) and len(journal["sha256"]) == 64 \
            and all(char in "0123456789abcdef" for char in journal["sha256"])

    def _read_bindings(self) -> list[dict[str, Any]] | None:
        try:
            value = self._read_private_json(self.binding_path, ACTIVITY_HISTORY_BYTES, strict=True)
            bindings = value.get("bindings") if isinstance(value, dict) else None
            if (not isinstance(value, dict) or set(value) != {"schema", "bindings"}
                    or value.get("schema") != ACTIVITY_BINDING_SCHEMA or not isinstance(bindings, list)
                    or any(not self._valid_binding(item) for item in bindings)):
                return []
            return bindings[-32:]
        except FileNotFoundError:
            return []
        except OSError:
            return None
        except (ValueError, TypeError, UnicodeError, RecursionError):
            return []

    def bind_assistant_row(self, row: dict[str, Any], offset: int, raw_line: bytes,
                           turn_id: str | None = None, revision: int | None = None) -> bool:
        """Bind a frozen final summary to one exact append-only assistant journal row."""
        owner = (threading.get_ident(), self.session_dir)
        if getattr(self._file_lock_state, "depth", 0) == 0:
            with _ACTIVITY_LOCK_OWNERS_GUARD:
                if owner in _ACTIVITY_LOCK_OWNERS:
                    return False
        explicit_identity = turn_id is not None
        if (turn_id is None) != (revision is None):
            return False
        if not isinstance(row, dict):
            return False
        if explicit_identity:
            if (not isinstance(turn_id, str) or not _OPAQUE_ID.fullmatch(turn_id)
                    or type(revision) is not int or revision < 1):
                return False
        else:
            with self._lock:
                summary = self._final_summary
                turn_id = self._turn_id
                revision = summary.get("revision") if isinstance(summary, dict) else None
                detail = copy.deepcopy(summary.get("detail")) if isinstance(summary, dict) else None
                state = self._state
                history_published = self._history_published
            if (not isinstance(turn_id, str) or not _OPAQUE_ID.fullmatch(turn_id)
                    or type(revision) is not int or revision < 1 or state != "final" or not history_published
                    or not isinstance(detail, dict) or set(detail) != {"available", "revision"}
                    or type(detail.get("available")) is not bool or detail.get("available") is not True
                    or type(detail.get("revision")) is not int or detail.get("revision") != revision):
                return False
        digest = hashlib.sha256(raw_line).hexdigest()
        record = {"turn_id": turn_id, "revision": revision,
                  "journal": {"kind": "assistant", "turn": row.get("turn"), "ts": row.get("ts"),
                              "offset": offset, "sha256": digest}}

        if not explicit_identity:
            with self._lock:
                if (self._turn_id != turn_id or self._state != state
                        or self._final_summary is not summary or not self._history_published):
                    return False

        def write() -> bool:
            if not self._activity_lock_valid():
                return False
            bindings = self._read_bindings()
            if bindings is None:
                return False
            if any(item["turn_id"] == turn_id and item["revision"] > revision for item in bindings):
                return False
            same_identity = [item for item in bindings
                             if item["turn_id"] == turn_id and item["revision"] == revision]
            if same_identity and (len(same_identity) != 1 or same_identity[0]["journal"] != record["journal"]):
                return False
            try:
                history = self._read_history(strict=True)
            except (OSError, ValueError, TypeError, UnicodeError, RecursionError):
                return False
            eligible = [item for item in history if item.get("turn_id") == turn_id
                        and item.get("revision") == revision
                        and item.get("state") == "final"
                        and item.get("detail", {}).get("available") is True
                        and item.get("detail", {}).get("revision") == revision]
            if len(eligible) != 1:
                return False
            try:
                persisted = self._read_private_json(self.path, ACTIVITY_MAX_JSON_BYTES)
            except (OSError, ValueError, TypeError, UnicodeError, RecursionError):
                return False
            detail = persisted.get("detail") if isinstance(persisted, dict) else None
            if (not isinstance(persisted, dict) or persisted.get("turn_id") != turn_id
                    or type(persisted.get("revision")) is not int or persisted.get("revision") != revision
                    or persisted.get("state") != "final"
                    or not isinstance(detail, dict) or set(detail) != {"available", "revision"}
                    or type(detail.get("available")) is not bool or detail.get("available") is not True
                    or type(detail.get("revision")) is not int or detail.get("revision") != revision):
                return False
            journal_fd = self._open_safe_read(self.session_dir / "log" / "journal.jsonl")
            if journal_fd is None:
                return False
            with _fdopen_checked(journal_fd, "rb") as journal:
                journal.seek(offset)
                if journal.read(len(raw_line)) != raw_line \
                        or hashlib.sha256(raw_line).hexdigest() != digest:
                    return False
            if not self._activity_lock_valid():
                return False
            if same_identity:
                return True
            bindings = [item for item in bindings if item["turn_id"] != turn_id]
            bindings.append(record)
            bindings = bindings[-32:]
            payload = _activity_json({"schema": ACTIVITY_BINDING_SCHEMA, "bindings": bindings})
            while len(payload) > ACTIVITY_HISTORY_BYTES and bindings:
                bindings.pop(0)
                payload = _activity_json({"schema": ACTIVITY_BINDING_SCHEMA, "bindings": bindings})
            _atomic_activity_write(self.binding_path, payload, before_replace=self._activity_lock_valid)
            return True

        return self._with_file_lock(write)

    def _append_history_locked(self, summary: dict[str, Any], *, available: bool = True) -> bool:
        def append() -> bool:
            history = self._read_history(strict=True)
            history = [item for item in history if item.get("turn_id") != summary["turn_id"]
                       or (not available and type(item.get("revision")) is int
                           and item["revision"] > summary["revision"])]
            reconciled = []
            for item in history:
                if available and item.get("detail", {}).get("available") is True:
                    item = dict(item)
                    item["detail"] = {"available": False, "revision": item["revision"]}
                reconciled.append(item)
            current = dict(summary)
            current["detail"] = {"available": available, "revision": current["revision"]}
            reconciled.append(current)
            self._write_history_entries_locked(reconciled)
            self._final_summary = copy.deepcopy(current)
            self._final_snapshot["detail"] = dict(current["detail"])
            return True

        return self._with_file_lock(append)
