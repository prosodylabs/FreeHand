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
MAX_TOOL_SUMMARY = 240
MAX_ACTIVE_TOOLS = 64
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
