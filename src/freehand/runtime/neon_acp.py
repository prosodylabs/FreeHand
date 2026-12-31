"""Antigravity as an ACP v1 server. One child per active Freehand agent, never a shared account pool."""
from __future__ import annotations

import base64
import collections
import difflib
import hashlib
import json
import os
import queue
import re
import signal
import sqlite3
import subprocess
import threading
import time
import uuid
import weakref
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, NamedTuple
try:
    from .providers import image_mime
except ImportError:
    from providers import image_mime

VALID_TOOL_KINDS = frozenset({"read", "edit", "delete", "move", "search", "execute", "think", "fetch",
                              "switch_mode", "other"})
MUTATING_TOOL_KINDS = frozenset({"edit", "delete", "move", "execute"})
VALID_STATUSES = frozenset({"in_progress", "pending", "completed", "failed", "cancelled"})
TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
# Bare "quota" diagnostics are not exhaustion; require an explicit limit or exhaustion phrase.
_QUOTA_RE = re.compile(
    r"(?:resource[_\s-]*exhausted|quota(?:\s+exceeded|\s+exhausted|\s+limit|\s+reached)|rate[_\s-]*limit|"
    r"usage[_\s-]*limit|too\s+many\s+requests|http\s*429|\b429\b|limit\s+reached)",
    re.I,
)


class WorkerKey(NamedTuple):
    home: str
    account: Path | None
    cwd: str
    settings_mtime: int | None
    sandbox: bool
    yolo: bool
    mcp_key: str


class ProtocolError(Exception):
    """Only local diagnostics, never the server's raw JSON or credentials."""

    def __init__(self, message: str, *, code: int | None = None, detail: str = "",
                 mutated: bool = False, quota_exhausted: bool = False,
                 conversation_id: str = "", tools: list[dict] | None = None,
                 has_children: bool = False, has_running_child: bool = False,
                 has_wakes: bool = False, wakes: list[tuple[str, Path]] | None = None,
                 has_chats: bool = False, timed_out: bool = False, disconnected: bool = False,
                 partial_text: str = "", chats: list | None = None,
                 prompt_dispatched: bool = False, setup_rejected: bool = False,
                 has_terminal_tool: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.detail = detail
        self.mutated = mutated
        self.quota_exhausted = quota_exhausted
        self.conversation_id = conversation_id
        self.tools = list(tools) if tools else []
        self.has_children = has_children
        self.has_running_child = has_running_child
        self.has_wakes = has_wakes
        self.has_chats = has_chats
        self.has_terminal_tool = has_terminal_tool
        self.wakes = list(wakes) if wakes else []
        self.timed_out = timed_out
        self.disconnected = disconnected
        self.partial_text = partial_text
        self.chats = list(chats) if chats else []
        self.prompt_dispatched = prompt_dispatched
        self.setup_rejected = setup_rejected


def _is_quota_error(code: int | None, detail: str, message: str, stderr_tail: collections.deque) -> bool:
    if code in (429, -32029):
        return True
    sample = " ".join(part for part in (detail, message, *(list(stderr_tail)[-4:])) if part)
    return bool(sample and _QUOTA_RE.search(sample))


class SessionUnavailable(ProtocolError):
    """The server could not resume or fork the requested session ID."""


def _read(proc: subprocess.Popen, inbox: queue.Queue) -> None:
    try:
        while True:
            line = proc.stdout.readline(16 * 1024 * 1024)
            if not line.endswith(b"\n"):
                return
            msg = json.loads(line)
            if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
                return
            inbox.put(msg)
    except (ValueError, OSError, RecursionError):
        pass
    finally:
        inbox.put(None)


def _read_stderr(proc: subprocess.Popen, tail: collections.deque) -> None:
    try:
        assert proc.stderr is not None
        while True:
            line = proc.stderr.readline(4096)
            if not line:
                return
            text = " ".join(line.decode("utf-8", errors="replace").split())[:240]
            if text:
                tail.append(text)
    except OSError:
        pass


def _kill(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except OSError:
            pass


def _stop(proc: subprocess.Popen) -> None:
    try:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        proc.wait(timeout=1)
    except (OSError, subprocess.TimeoutExpired):
        _kill(proc)
        proc.wait()
    for pipe in (proc.stdout, proc.stderr):
        if pipe and not pipe.closed:
            try:
                pipe.close()
            except OSError:
                pass


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _sanitize_error(raw: Any) -> str:
    text = " ".join(_text(raw).split())[:240]
    # Strip any token-like strings just in case a backend echoes bearer credentials.
    return re.sub(r"(?i)(?:bearer\s+|ya29\.[A-Za-z0-9._-]+|sk-[A-Za-z0-9._-]{12,})[^\s]*", "[redacted]", text)


def _format_diff(path: str, old_text: Any, new_text: Any) -> str:
    if not isinstance(new_text, str):
        return ""
    old_lines = old_text.splitlines(keepends=True) if isinstance(old_text, str) else []
    new_lines = new_text.splitlines(keepends=True)
    name = path or "file"
    lines = list(difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{name}", tofile=f"b/{name}", n=2))
    if not lines and new_lines:
        lines = [f"+++ b/{name}\n", *(f"+{ln}" for ln in new_lines)]
    return "".join(lines)[:6000]


def _tool(update: dict, prior: dict) -> dict:
    """Extract allowlisted human-facing fields. Never forward arbitrary raw inputs or private metadata."""
    raw = update.get("rawInput") if isinstance(update.get("rawInput"), dict) else None
    if raw is None:
        raw = update.get("args") if isinstance(update.get("args"), dict) else {}
    title = (_text(raw.get("toolSummary")) or _text(raw.get("description"))
             or _text(update.get("title")) or prior.get("title")
             or _text(update.get("name")) or _text(update.get("kind")) or "Tool")
    current_command = _text(raw.get("CommandLine")) or _text(raw.get("command"))
    raw_command = current_command or prior.get("command", "")
    command = raw_command[:2000]
    command_truncated = bool(current_command and len(current_command) > 2000) or bool(
        not current_command and prior.get("_command_truncated"))
    raw_kind = _text(update.get("kind"))
    kind = raw_kind if raw_kind in VALID_TOOL_KINDS else prior.get("tool_kind", "other")
    status = update.get("status", prior.get("status", "in_progress"))
    if status not in VALID_STATUSES:
        status = "in_progress"
    # A late content-only update must not make a completed tool look active again.
    if prior.get("status") in TERMINAL_STATUSES and status not in TERMINAL_STATUSES:
        status = prior["status"]
    paths = [_text(loc.get("path")) for loc in (update.get("locations") or []) if isinstance(loc, dict)]
    for path_key in ("Path", "path", "TargetFile", "target_file"):
        p = _text(raw.get(path_key))
        if p:
            paths.append(p)
    output = []
    diffs = []
    for block in update.get("content") or []:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "content":
            inner = block.get("content")
            if isinstance(inner, dict) and inner.get("type") == "text":
                text = _text(inner.get("text"))
                if text:
                    output.append(text)
        elif btype == "diff":
            path = _text(block.get("path"))
            if path:
                paths.append(path)
            rendered = _format_diff(path, block.get("oldText"), block.get("newText"))
            if rendered:
                diffs.append(rendered)
    if diffs and kind == "other":
        kind = "edit"
    elif command and kind == "other":
        kind = "execute"
    paths = list(dict.fromkeys(p for p in paths if p))
    return {
        "title": " ".join(title.split())[:180],
        "tool_kind": kind,
        "status": status,
        "paths": [p[:500] for p in paths[:10]] or prior.get("paths", []),
        "command": command,
        "_command_truncated": command_truncated,
        "diff": "\n".join(diffs)[:6000] if diffs else prior.get("diff", ""),
        "output": "\n".join(output)[:8000] if output else prior.get("output", ""),
    }


def tool_label(title: str, paths: list[str] | tuple[str, ...],
               rel: Callable[[str], str] | None = None) -> str:
    """Format an ACP tool heading with any paths not already named in *title*."""
    head = str(title or "Tool")
    slash_tokens = [tok.strip(".,:;()[]{}'\"`") for tok in head.split() if "/" in tok]
    extra: list[str] = []
    for raw in paths or ():
        p = str(raw or "").strip()
        if not p:
            continue
        shown = rel(p) if rel else p
        norm_raw = p[2:] if p.startswith("./") else p
        norm_shown = shown[2:] if shown.startswith("./") else shown
        if norm_shown in head or norm_raw in head:
            continue
        if any(norm_raw.endswith("/" + tok) or norm_shown.endswith("/" + tok)
               for tok in slash_tokens if tok):
            continue
        if shown not in extra:
            extra.append(shown)
    return f"{head} · {', '.join(extra)}" if extra else head


def _permission_request(req_id: Any, body: dict) -> dict:
    tc = body.get("toolCall") if isinstance(body.get("toolCall"), dict) else {}
    empty = {"title": "Tool action", "tool_kind": "other", "paths": [], "command": "", "diff": ""}
    tool = _tool(tc, {}) if tc else empty
    raw_opts = body.get("options") if isinstance(body.get("options"), list) else []
    options = []
    for opt in raw_opts[:8]:
        if isinstance(opt, dict) and isinstance(opt.get("optionId"), str) and opt["optionId"]:
            options.append({
                "id": opt["optionId"],
                "name": " ".join(_text(opt.get("name") or opt["optionId"]).split())[:80],
                "kind": _text(opt.get("kind"))[:40],
            })
    return {
        "id": str(req_id),
        "tool_call_id": _text(tc.get("toolCallId")),
        "title": tool["title"],
        "tool_kind": tool["tool_kind"],
        "paths": tool["paths"],
        "command": tool["command"],
        "options": options,
    }


def _usage(data: dict) -> dict[str, int]:
    out: dict[str, int] = {}
    if not isinstance(data, dict):
        return out
    # Standard ACP v1 usage_update reports live context window occupancy (used / size).
    for name, keys in (("context_used", ("used",)), ("context_size", ("size",))):
        for k in keys:
            v = data.get(k)
            if type(v) is int and v >= 0:
                out[name] = v
                break
    meta = data.get("_meta") if isinstance(data.get("_meta"), dict) else {}
    agy = meta.get("antigravity") if isinstance(meta.get("antigravity"), dict) else {}
    source = agy.get("turnUsage") or data.get("usage") or agy.get("usage") or {}
    if isinstance(source, dict):
        fields = {
            "input_tokens": ("inputTokens", "input_tokens"),
            "output_tokens": ("outputTokens", "output_tokens"),
            "cache_read_tokens": ("cachedReadTokens", "cacheReadTokens", "cache_read_tokens"),
            "thinking_tokens": ("thoughtTokens", "thinkingTokens", "thinking_tokens"),
        }
        for name, keys in fields.items():
            for k in keys:
                v = source.get(k)
                if type(v) is int and v >= 0:
                    out[name] = v
                    break
    return out


_SAFE_CID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_MCP_HELPER_RE = re.compile(r"(?:^|/)(?:[^/\s]*mcp[^/\s]*)(?:\.py)?$", re.I)


def _proc_children(pid: int) -> list[int]:
    task_dir = Path("/proc") / str(pid) / "task"
    if not task_dir.is_dir():
        return []
    found: list[int] = []
    seen: set[int] = set()
    try:
        for tid in task_dir.iterdir():
            try:
                raw = (tid / "children").read_text(encoding="ascii", errors="ignore").split()
            except OSError:
                continue
            for token in raw:
                if token.isdecimal():
                    cid = int(token)
                    if cid not in seen:
                        seen.add(cid)
                        found.append(cid)
    except OSError:
        return []
    return found


def _is_idle_mcp_helper_argv(argv: list[str]) -> bool:
    if not argv:
        return False
    return any(_MCP_HELPER_RE.search(arg) for arg in argv[:3])


def _is_idle_mcp_helper(pid: int) -> bool:
    try:
        raw = (Path("/proc") / str(pid) / "cmdline").read_bytes()
    except OSError:
        return False
    argv = [part.decode("utf-8", errors="ignore") for part in raw.split(b"\0") if part]
    return _is_idle_mcp_helper_argv(argv)


def _active_command_children(pid: int | None) -> set[int]:
    """Return live non-MCP child command PIDs executing under the ACP process (Linux /proc)."""
    if not pid or pid <= 1 or os.name != "posix" or not Path("/proc").is_dir():
        return set()
    uid = os.getuid()
    queue_pids: collections.deque[tuple[int, int]] = collections.deque((c, 1) for c in _proc_children(pid))
    visited: set[int] = {pid}
    active: set[int] = set()
    budget = 64
    while queue_pids and budget > 0:
        cid, depth = queue_pids.popleft()
        if cid in visited or cid <= 1:
            continue
        visited.add(cid)
        budget -= 1
        proc_dir = Path("/proc") / str(cid)
        try:
            if proc_dir.stat().st_uid != uid:
                continue
            stat_text = (proc_dir / "stat").read_text(encoding="ascii", errors="ignore")
            state = stat_text.rsplit(")", 1)[1].split()[0]
        except (OSError, IndexError):
            continue
        if state in ("Z", "X", "x"):
            continue
        if depth == 1 and _is_idle_mcp_helper(cid):
            for grand in _proc_children(cid):
                queue_pids.append((grand, depth + 1))
            continue
        active.add(cid)
    return active


def _has_active_command_child(pid: int | None, *, ignore_pids: frozenset[int] | set[int] = frozenset()) -> bool:
    """Detect live non-MCP child commands started during this turn under the ACP process."""
    return bool(_active_command_children(pid) - set(ignore_pids))


class _ChildProgress:
    """ACP streams the parent only. Check native children and local running tasks when silent."""

    def __init__(self, home: str, parent: str, *, proc_pid: int | None = None) -> None:
        self.root = (Path(home) if home else Path.home()) / ".gemini" / "antigravity-cli"
        self.parent = parent
        self.started = time.time()
        self.steps: dict[str, int] = {}
        self._task_stamps: dict[str, tuple[int, int]] = {}
        self._initial_running_steps: set[int] = self._query_parent_running_steps(check_fresh=False)
        self._initial_child_pids: set[int] = _active_command_children(proc_pid)

    def _children(self) -> list[str]:
        # The summary index can lag or stay RUNNING after cancellation. Use it only to establish ownership.
        index = self.root / "conversation_summaries.db"
        if index.is_symlink() or not index.is_file():
            return []
        db = sqlite3.connect(index.as_uri() + "?mode=ro", uri=True, timeout=0.02)
        try:
            rows = db.execute("SELECT conversation_id FROM conversation_summaries WHERE parent_conversation_id=? "
                              "AND status='CASCADE_RUN_STATUS_RUNNING' AND killed=0 ORDER BY rowid DESC LIMIT 64",
                              (self.parent,))
            return [cid for cid, in rows if isinstance(cid, str) and re.fullmatch(r"[0-9a-f-]{36}", cid)]
        finally:
            db.close()

    def _advanced_at(self, cid: str) -> float | None:
        path = self.root.resolve() / "brain" / cid / ".system_generated" / "logs" / "transcript.jsonl"
        if not path.is_file() or path.resolve() != path:
            return None
        stamp = path.stat()
        if stamp.st_mtime <= self.started:
            return None
        # Never copy child text into the parent's events or transcript. Skip a partial append at EOF.
        with path.open("rb") as stream:
            stream.seek(max(0, stamp.st_size - 65536))
            lines = stream.read(65536).split(b"\n")
        if len(lines) < 2:
            return None
        step = json.loads(lines[-2])
        if not isinstance(step, dict) or step.get("status") not in ("DONE", "RUNNING", "IN_PROGRESS"):
            return None
        index = step.get("step_index")
        if type(index) is not int or index <= self.steps.get(cid, 0):
            return None
        # Profile handoff may have copied a previous turn's log with a fresh mtime. Native timestamps
        # give the step start (whole seconds); the file write records when the step actually finished.
        created = datetime.fromisoformat(_text(step.get("created_at")).replace("Z", "+00:00"))
        if created.tzinfo is None or created.timestamp() < int(self.started):
            return None
        self.steps[cid] = index
        return stamp.st_mtime

    def _query_parent_running_steps(self, *, check_fresh: bool = True) -> set[int]:
        if not isinstance(self.parent, str) or not _SAFE_CID.fullmatch(self.parent):
            return set()
        conv_dir = self.root / "conversations"
        db_path = conv_dir / f"{self.parent}.db"
        if self.root.is_symlink() or conv_dir.is_symlink() or db_path.is_symlink() or not db_path.is_file():
            return set()
        if check_fresh:
            try:
                latest_mtime = db_path.stat().st_mtime
                wal_path = conv_dir / f"{self.parent}.db-wal"
                if not wal_path.is_symlink() and wal_path.is_file():
                    latest_mtime = max(latest_mtime, wal_path.stat().st_mtime)
            except OSError:
                return set()
            if latest_mtime < int(self.started):
                return set()
        try:
            db = sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True, timeout=0.02)
        except sqlite3.Error:
            return set()
        try:
            rows = db.execute(
                "SELECT idx FROM steps WHERE status = 2 AND step_format = 0 "
                "AND step_type NOT IN (14, 15, 23, 101) LIMIT 64"
            ).fetchall()
            return {idx for idx, in rows if type(idx) is int}
        except sqlite3.Error:
            return set()
        finally:
            db.close()

    def _parent_running_step(self) -> bool:
        """True when the parent conversation DB has a new active non-planner step started in this turn."""
        return bool(self._query_parent_running_steps(check_fresh=True) - self._initial_running_steps)

    def _task_log_advanced_at(self) -> float | None:
        """Return newest mtime if any parent background task log grew after turn start."""
        if not isinstance(self.parent, str) or not _SAFE_CID.fullmatch(self.parent):
            return None
        try:
            tasks_dir = self.root.resolve() / "brain" / self.parent / ".system_generated" / "tasks"
            if tasks_dir.is_symlink() or not tasks_dir.is_dir():
                return None
            latest = 0.0
            for idx, path in enumerate(tasks_dir.iterdir()):
                if idx >= 64:
                    break
                if path.suffix != ".log" or path.is_symlink() or not path.is_file():
                    continue
                st = path.stat()
                if st.st_mtime <= self.started:
                    continue
                stamp = (st.st_mtime_ns, st.st_size)
                if stamp != self._task_stamps.get(path.name):
                    self._task_stamps[path.name] = stamp
                    if st.st_mtime > latest:
                        latest = st.st_mtime
            return latest or None
        except OSError:
            return None

    def has_running_child(self) -> bool:
        try:
            return bool(self._children())
        except (OSError, ValueError, sqlite3.Error):
            return False

    def remaining(self, timeout: float) -> float:
        try:
            children = self._children()
        except (OSError, ValueError, sqlite3.Error):
            return 0
        latest = 0.0
        for cid in children:
            try:
                latest = max(latest, self._advanced_at(cid) or 0.0)
            except (OSError, RuntimeError, ValueError, OverflowError):
                continue
        # Only the unused part of the normal idle period, never another full interval for an old step.
        if not latest:
            return 0.0
        age = max(0.0, time.time() - latest)
        return max(0.0, timeout - age)

    def active_wait(self, timeout: float, *, proc_pid: int | None = None,
                    max_wait_s: float = 7200.0) -> tuple[float, str | None]:
        """Extend silent ACP waits only when primary local evidence proves active work."""
        subagent = self.remaining(timeout)
        if subagent > 0:
            return subagent, "subagent"
        if max_wait_s <= 0:
            return 0.0, None
        elapsed = max(0.0, time.time() - self.started)
        budget = max_wait_s - elapsed
        if budget <= 0:
            return 0.0, None
        if self._parent_running_step():
            return min(timeout, budget), "running_step"
        task_at = self._task_log_advanced_at()
        if task_at:
            age = max(0.0, time.time() - task_at)
            rem = max(0.0, timeout - age)
            if rem > 0:
                return min(rem, budget), "task_log"
        if _has_active_command_child(proc_pid, ignore_pids=self._initial_child_pids):
            return min(timeout, budget), "running_command"
        return 0.0, None


def _journal_tool(agent: Any, key: str, tool: dict, *, logical_id: str | None = None) -> None:
    """Append one compact terminal record per stable conversation/tool-call identity."""
    identity = logical_id or _text(tool.get("_acp_id")) or key
    recorded = getattr(agent, "_acp_journaled_tools", None)
    if not isinstance(recorded, set):
        recorded = agent._acp_journaled_tools = set()
    if identity in recorded:
        return
    agent.journal("agy_tool", id=identity, title=tool.get("title", "Tool"),
                  tool_kind=tool.get("tool_kind", "other"), status=tool.get("status", "completed"),
                  paths=tool.get("paths") or [],
                  **({"command": tool["command"]} if tool.get("command") else {}),
                  **({"diff": tool["diff"]} if tool.get("diff") else {}))
    # A failed append remains retryable by an explicit replay, but never by prompt replay.
    recorded.add(identity)


def _publish_live_tool(agent: Any, key: str, tool: dict, *, immediate: bool = True,
                       flush: bool = False, logical_id: str | None = None,
                       journal: bool | None = None, record_activity: bool = True,
                       activity_start: bool = True) -> None:
    """Keep preview advisory; persistence failures become non-replayable evidence."""
    identity = logical_id or _text(tool.get("_acp_id")) or key
    publisher = getattr(agent, "live_turn", None)
    if publisher is not None:
        try:
            publisher.tool(identity, tool, immediate=immediate)
        except Exception:  # noqa: BLE001
            pass
    activity = getattr(agent, "turn_activity", None)
    if activity is not None and record_activity:
        try:
            raw_status = tool.get("status")
            status = ({"pending": "pending", "in_progress": "running", "completed": "completed",
                       "failed": "failed", "cancelled": "cancelled"}.get(raw_status, "unknown")
                      if isinstance(raw_status, str) else "unknown")
            command = tool.get("command") if tool.get("tool_kind") == "execute" else None
            if tool.get("_command_truncated"):
                command = None
            if activity_start:
                activity.operation(identity, tool.get("tool_kind"), command=command, status=status)
            else:
                activity.update(identity, status=status)
        except Exception:  # noqa: BLE001  (activity is advisory and never changes ACP authority)
            pass
    if journal is None:
        journal = flush or tool.get("status") not in ("pending", "in_progress")
    if not journal:
        return
    try:
        _journal_tool(agent, key, tool, logical_id=identity)
    except Exception as exc:  # noqa: BLE001
        agent._acp_persistence_failed = True
        agent._acp_persistence_error = exc
        failed = getattr(agent, "_acp_failed_tool_ids", None)
        if not isinstance(failed, set):
            failed = agent._acp_failed_tool_ids = set()
        failed.add(identity)
        recorded = getattr(agent, "_acp_journaled_tools", None)
        if isinstance(recorded, set):
            recorded.discard(identity)


class Client:
    def __init__(self, env: dict, identity: WorkerKey) -> None:
        self.identity = identity
        self.session = ""
        self.model = ""
        self.mode = ""
        self.capabilities: dict[str, Any] = {}
        self.sequence = 0
        self._occurrences: collections.OrderedDict[str, collections.OrderedDict[int, str]] = collections.OrderedDict()
        self._dispatch_tools: collections.OrderedDict[tuple[int, str], str] = collections.OrderedDict()
        self._terminal_occurrences: collections.OrderedDict[str, str] = collections.OrderedDict()
        self._ambiguous_raw: collections.OrderedDict[str, None] = collections.OrderedDict()
        self._ambiguous_overflow: collections.OrderedDict[str, None] = collections.OrderedDict()
        self._ambiguity_overflowed = False
        self._retired_raw: collections.OrderedDict[str, str] = collections.OrderedDict()
        # Logical ID -> raw ACP ID. Open tools are bounded independently of terminal history.
        self._open_occurrences: collections.OrderedDict[str, str] = collections.OrderedDict()
        self._active_dispatches: set[int] = set()
        self._dispatch_prompts: collections.OrderedDict[int, int] = collections.OrderedDict()
        self._prompt_generation = 0
        self._matching_turn_id: str | None = None
        self.inbox: queue.Queue = queue.Queue()
        self.stderr_tail: collections.deque = collections.deque(maxlen=30)
        self.proc = None
        cmd = ["agy", "acp", "--include-default-customizations=false"]
        if identity.yolo:
            cmd.append("--dangerously-skip-permissions")
        if identity.sandbox:
            cmd.append("--sandbox")
        if identity.home:
            cmd.extend(["--gemini-dir", str(Path(identity.home) / ".gemini")])
        try:
            self.proc = subprocess.Popen(cmd, cwd=identity.cwd, env=env, start_new_session=True,
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except FileNotFoundError:
            raise ProtocolError("Antigravity CLI (`agy`) was not found on PATH.") from None
        except OSError as exc:
            raise ProtocolError("Antigravity worker could not be started.") from exc
        self.close = weakref.finalize(self, _stop, self.proc)
        threading.Thread(target=_read, args=(self.proc, self.inbox), daemon=True, name="neon-acp").start()
        self._stderr_thread = threading.Thread(target=_read_stderr, args=(self.proc, self.stderr_tail), daemon=True,
                                               name="neon-acp-err")
        self._stderr_thread.start()

    def _register_dispatch(self, serial: int) -> None:
        self._dispatch_prompts[serial] = self._prompt_generation
        self._dispatch_prompts.move_to_end(serial)
        self._active_dispatches.add(serial)
        self._bounded(self._dispatch_prompts)

    def _send(self, **msg: Any) -> None:
        self.proc.stdin.write((json.dumps({"jsonrpc": "2.0", **msg}) + "\n").encode())
        self.proc.stdin.flush()

    def shutdown(self) -> None:
        if self.proc is None:
            return
        session_caps = self.capabilities.get("sessionCapabilities") or {}
        if self.session and "close" in session_caps and self.proc.poll() is None:
            try:
                self.sequence += 1
                self._send(id=self.sequence, method="session/close", params={"sessionId": self.session})
            except (OSError, ValueError):
                pass
        self.close()

    def _call(self, agent: Any, method: str, params: dict, update: Any = None,
              children: _ChildProgress | None = None, wakes: dict[int, tuple[str, Path]] | None = None,
              chats: dict[int, tuple[str, list[tuple[str, bytes]], str]] | None = None,
              acknowledged: dict[str, tuple[str, list[tuple[str, bytes]], str]] | None = None) -> dict:
        self.sequence += 1
        primary = self.sequence
        outstanding = {primary}
        latest_id = 0
        latest: dict | None = None
        handoff_ready = True
        stream_chat: str | None = None
        prompt_serials: dict[int, int] = {}
        chat_parts: dict[str, list[str]] = {}
        take_wake = agent.take_acp_wake if wakes is not None else None
        take_chat = agent.take_acp_chat if chats is not None else None
        if agent.cfg.get("mid_turn_steering") in (False, "off"):
            take_wake = take_chat = None
        if method == "session/prompt":
            agent._acp_prompt_serial += 1
            prompt_serials[primary] = agent._acp_prompt_serial
            self._register_dispatch(agent._acp_prompt_serial)
            # Mark the attempt before I/O: a write or flush error has an ambiguous outcome.
            agent._acp_prompt_dispatched = True
        self._send(id=primary, method=method, params=params)
        timeout = float(agent.cfg.get("stream_idle_timeout_ms") or 300000) / 1000 if update else 35
        raw_max_wait = agent.cfg.get("acp_active_wait_max_s", 7200)
        max_wait = float(raw_max_wait) if raw_max_wait is not None else 7200.0
        deadline = time.monotonic() + timeout
        while True:
            agent._check_cancel()
            if time.monotonic() > deadline:
                if children and self.proc.poll() is None:
                    remaining, reason = children.active_wait(timeout, proc_pid=self.proc.pid, max_wait_s=max_wait)
                else:
                    remaining, reason = 0.0, None
                if remaining <= 0:
                    raise ProtocolError(f"ACP timed out during {method}.", timed_out=True)
                if reason == "subagent":
                    agent.journal("agy_subagent_progress", remaining_s=round(remaining, 3))
                else:
                    agent.journal("agy_active_wait", reason=reason, remaining_s=round(remaining, 3))
                deadline = time.monotonic() + remaining
            # The prompt thread is the only writer. Drain buffered replies first: an already finished
            # turn must leave the notice for normal idle dispatch. Never steer during session setup.
            if take_wake and wakes is not None and self.inbox.empty():
                wake = take_wake()
                if wake is not None:
                    text, receipt = wake
                    agent.acp_receipts.add(receipt)
                    agent.acp_prompt_order.append(("wake", wake))
                    self.sequence += 1
                    outstanding.add(self.sequence)
                    wakes[self.sequence] = wake
                    agent._check_cancel()
                    agent._acp_prompt_serial += 1
                    prompt_serials[self.sequence] = agent._acp_prompt_serial
                    self._register_dispatch(agent._acp_prompt_serial)
                    self._send(id=self.sequence, method=method, params={
                        "sessionId": self.session, "prompt": [{"type": "text", "text": text}],
                    })
                    agent.observe("agy_wake", text=text)
            if (take_chat and chats is not None and self.inbox.empty() and handoff_ready):
                chat = take_chat()
                if chat is not None:
                    text, images, request_id = chat
                    prompt = [{"type": "text", "text": text}]
                    for _, data in images:
                        mime = image_mime(data)
                        if not mime:
                            agent.observe("agy_chat_unconfirmed", request_id=request_id)
                            take_chat = None
                            continue
                        prompt.append({"type": "image", "mimeType": mime,
                                       "data": base64.b64encode(data).decode("ascii")})
                    try:
                        agent._check_cancel()
                    except BaseException:
                        agent.release_acp_chat(request_id)
                        raise
                    if not self.inbox.empty():
                        agent.release_acp_chat(request_id)
                        continue
                    stream_chat = request_id
                    self.sequence += 1
                    outstanding.add(self.sequence)
                    chats[self.sequence] = chat
                    agent.acp_chats[request_id] = chat
                    agent.acp_chat_attempted.add(request_id)
                    agent._acp_prompt_serial += 1
                    prompt_serials[self.sequence] = agent._acp_prompt_serial
                    self._register_dispatch(agent._acp_prompt_serial)
                    self._send(id=self.sequence, method=method, params={
                        "sessionId": self.session, "prompt": prompt,
                    })
                    agent.acp_prompt_order.append(("chat", chat))
                    agent.observe("agy_chat_attempted", request_id=request_id)
                    handoff_ready = False
            try:
                msg = self.inbox.get(timeout=0.15)
            except queue.Empty:
                continue
            if msg is None:
                self._stderr_thread.join(timeout=0.25)
                hint = self.stderr_tail[-1] if self.stderr_tail else ""
                suffix = f" ({hint})" if hint else ""
                raise ProtocolError(f"ACP disconnected during {method}{suffix}.", detail=hint, disconnected=True)
            if "method" in msg:
                active = [serial for request_id, serial in prompt_serials.items() if request_id in outstanding]
                if "id" in msg:
                    active_serial = prompt_serials.get(msg.get("id"))
                else:
                    active_serial = active[0] if len(active) == 1 else None
                body = msg.get("params") if isinstance(msg.get("params"), dict) else {}
                if "id" in msg:
                    if msg["method"] == "session/request_permission":
                        req = _permission_request(msg["id"], body)
                        handler = getattr(agent, "permission_handler", None)
                        if callable(handler) and req["options"] and body.get("sessionId") == self.session:
                            try:
                                answer = handler(req)
                            except BaseException:
                                try:
                                    self._send(id=msg["id"], result={"outcome": {"outcome": "cancelled"}})
                                except (OSError, ValueError):
                                    pass
                                raise
                            deadline = time.monotonic() + timeout
                            option_id = _text((answer or {}).get("option_id")) if isinstance(answer, dict) else ""
                            valid_ids = {opt["id"] for opt in req["options"]}
                            if option_id and option_id in valid_ids:
                                self._send(id=msg["id"],
                                           result={"outcome": {"outcome": "selected", "optionId": option_id}})
                                agent.observe("agy_permission_resolved", id=req["id"], option_id=option_id,
                                              title=req["title"])
                            else:
                                self._send(id=msg["id"], result={"outcome": {"outcome": "cancelled"}})
                                agent.observe("agy_permission_resolved", id=req["id"], cancelled=True,
                                              title=req["title"])
                        else:
                            # Never grant a request on the user's behalf when no interactive prompt is attached.
                            self._send(id=msg["id"], result={"outcome": {"outcome": "cancelled"}})
                            if update and body.get("sessionId") == self.session:
                                update({"sessionUpdate": "permission_required", "title": req["title"],
                                        "paths": req["paths"]})
                    else:
                        self._send(id=msg["id"], error={"code": -32601, "message": "Unsupported client method"})
                elif update and msg["method"] == "session/update" and body.get("sessionId") == self.session:
                    item = body.get("update")
                    if isinstance(item, dict):
                        deadline = time.monotonic() + timeout
                        if item.get("sessionUpdate") in ("tool_call", "tool_call_update"):
                            item = {**item, "_freehand_active_serials": active,
                                    "_freehand_prompt_generation": self._prompt_generation}
                        if active_serial is not None:
                            item = {**item, "_freehand_prompt_serial": active_serial,
                                    "_freehand_prompt_serial_inferred": "id" not in msg}
                        if stream_chat is not None:
                            item = {**item, "_freehand_chat_request_id": stream_chat}
                        produced = update(item)
                        if stream_chat is not None and isinstance(produced, str):
                            chat_parts.setdefault(stream_chat, []).append(produced)
                            agent.observe("agy_chat_delta", request_id=stream_chat, delta=produced)
                        # A slow UI observer is not an ACP peer idle period.
                        deadline = time.monotonic() + timeout
                continue
            key = msg.get("id")
            if type(key) is not int or key not in outstanding:
                continue
            outstanding.remove(key)
            if method == "session/prompt":
                serial = prompt_serials.pop(key, None)
                if serial is not None:
                    self._active_dispatches.discard(serial)
                    self._dispatch_prompts.pop(serial, None)
            if "error" in msg:
                err = msg.get("error") if isinstance(msg.get("error"), dict) else {}
                code = err.get("code") if isinstance(err.get("code"), int) else None
                if key != primary and code in (-32601, -32602) and (wakes is not None or chats is not None):
                    # A peer rejecting the extra prompt must not cancel the original request. Leave
                    # the receipt for review, and defer later notices to the next turn.
                    if wakes is not None and key in wakes:
                        wakes.pop(key, None)
                        take_wake = None
                    if chats is not None and key in chats:
                        chat = chats.pop(key)
                        agent.acp_chats.pop(chat[2], None)
                        agent.acp_chat_attempted.discard(chat[2])
                        agent.acp_chat_acknowledged.discard(chat[2])
                        chat_parts.pop(chat[2], None)
                        if stream_chat == chat[2]:
                            stream_chat = None
                        agent.observe("agy_chat_rejected", request_id=chat[2])
                        take_chat = None
                    handoff_ready = True
                    if outstanding:
                        continue
                    if latest is not None:
                        return latest
                detail = _sanitize_error(err.get("message"))
                if (method == "session/prompt" and key == primary
                        and not agent._acp_prompt_dispatched and "incompatible trajectory" in detail.lower()):
                    agent._acp_prompt_rejected = True
                suffix = f": {detail}" if detail else "."
                raise ProtocolError(f"ACP failed during {method}{suffix}", code=code, detail=detail)
            if not isinstance(msg.get("result"), dict):
                raise ProtocolError(f"ACP returned an invalid result during {method}.")
            result = msg["result"]
            if method == "session/prompt" and result.get("stopReason") == "end_turn":
                handoff_ready = True
                if key < self.sequence:
                    agent.observe("agy_stream_handoff", request_id=stream_chat)
            if method == "session/prompt" and chats is not None and key in chats:
                chat = chats.pop(key)
                if result.get("stopReason") == "end_turn":
                    agent.acp_chat_acknowledged.add(chat[2])
                    if stream_chat == chat[2]:
                        stream_chat = None
                    output = "".join(chat_parts.pop(chat[2], []))
                    if hasattr(agent, "acp_chat_output"):
                        agent.acp_chat_output[chat[2]] = output
                    if acknowledged is not None:
                        acknowledged[chat[2]] = chat
                    agent.observe("agy_chat_stream_end", request_id=chat[2],
                                  output=output)
                    if not chat[1] and hasattr(agent, "flush_acp_text_chats"):
                        agent.flush_acp_text_chats()
                else:
                    chat_parts.pop(chat[2], None)
                    agent.observe("agy_chat_unconfirmed", request_id=chat[2])
            if (method == "session/prompt" and result.get("stopReason") != "end_turn"
                    and key not in (chats or {})):
                return result
            if key > latest_id:
                latest_id, latest = key, result
            if not outstanding:
                if latest is None:
                    raise ProtocolError(f"ACP returned no final result during {method}.")
                return latest
            deadline = time.monotonic() + timeout

    def reset_turn_matching(self) -> None:
        """Drop raw-ID provenance at a user-turn boundary."""
        self._occurrences = collections.OrderedDict()
        self._dispatch_tools = collections.OrderedDict()
        self._terminal_occurrences = collections.OrderedDict()
        self._ambiguous_raw = collections.OrderedDict()
        self._ambiguous_overflow = collections.OrderedDict()
        self._ambiguity_overflowed = False
        self._retired_raw = collections.OrderedDict()
        self._open_occurrences = collections.OrderedDict()
        self._active_dispatches = set()
        self._dispatch_prompts = collections.OrderedDict()
        self._prompt_generation = 0
        self._matching_turn_id = None

    def _prepare_prompt(self, agent: Any) -> None:
        if not hasattr(self, "_prompt_generation"):
            self.reset_turn_matching()
        activity = getattr(agent, "turn_activity", None)
        turn_id = getattr(activity, "_turn_id", None)
        if getattr(self, "_matching_turn_id", None) != turn_id:
            self.reset_turn_matching()
            self._matching_turn_id = turn_id
        self._prompt_generation += 1
        # A new Client.prompt cannot complete tools from an earlier prompt. Steering within one
        # Client.prompt retains its dispatch provenance.
        self._occurrences.clear()
        self._dispatch_tools.clear()
        self._terminal_occurrences.clear()
        self._ambiguous_raw.clear()
        self._ambiguous_overflow.clear()
        self._ambiguity_overflowed = False
        self._retired_raw.clear()
        self._open_occurrences.clear()
        self._dispatch_prompts.clear()
        self._active_dispatches.clear()

    @staticmethod
    def _bounded(table: collections.OrderedDict, limit: int = 256) -> None:
        while len(table) > limit:
            table.popitem(last=False)

    def _poison_raw(self, key: str) -> None:
        self._ambiguous_overflow[key] = None
        self._ambiguous_overflow.move_to_end(key)
        while len(self._ambiguous_overflow) > 256:
            self._ambiguous_overflow.popitem(last=False)
            # If even the overflow set cannot retain every poisoned ID, fail closed globally.
            self._ambiguity_overflowed = True

    def _mark_ambiguous(self, key: str) -> None:
        self._ambiguous_raw[key] = None
        self._ambiguous_raw.move_to_end(key)
        while len(self._ambiguous_raw) > 256:
            ambiguous, _ = self._ambiguous_raw.popitem(last=False)
            # Once ambiguous, a raw ID must never become attributable merely through cache eviction.
            self._poison_raw(ambiguous)

    def _register_open(self, key: str, logical_id: str) -> None:
        self._open_occurrences[logical_id] = key
        self._open_occurrences.move_to_end(logical_id)
        while len(self._open_occurrences) > 256:
            _evicted, evicted_key = self._open_occurrences.popitem(last=False)
            # An evicted open tool must not be confused with a sole remaining tool with the same raw ID.
            self._poison_raw(evicted_key)

    def _raw_open(self, key: str) -> set[str]:
        return {logical_id for logical_id, raw_key in self._open_occurrences.items() if raw_key == key}

    def _track_occurrence(self, key: str, serial: int | None, logical_id: str) -> None:
        if serial is None or serial not in self._active_dispatches:
            self._mark_ambiguous(key)
            self._register_open(key, logical_id)
            return
        candidates = self._occurrences.get(key)
        if candidates is None:
            candidates = self._occurrences[key] = collections.OrderedDict()
        elif not isinstance(candidates, collections.OrderedDict):
            candidates = self._occurrences[key] = collections.OrderedDict(candidates)
        candidates[serial] = logical_id
        candidates.move_to_end(serial)
        while len(candidates) > 32:
            candidates.popitem(last=False)
        self._dispatch_tools[(serial, key)] = logical_id
        self._dispatch_tools.move_to_end((serial, key))
        self._bounded(self._occurrences)
        self._bounded(self._dispatch_tools)
        self._register_open(key, logical_id)
        prior_terminal = (any(raw_key == key for raw_key in self._terminal_occurrences.values())
                          or key in self._retired_raw.values())
        if len(self._raw_open(key)) > 1 or prior_terminal:
            # Reuse after a dispatch handoff is not proof that a later untagged update belongs here.
            self._mark_ambiguous(key)
        if len(candidates) > 1:
            self._mark_ambiguous(key)

    def _forget_terminal(self, logical_id: str, raw_key: str | None = None) -> None:
        self._retired_raw[logical_id] = raw_key or ""
        while len(self._retired_raw) > 256:
            self._retired_raw.popitem(last=False)
        open_key = self._open_occurrences.pop(logical_id, None)
        raw_key = raw_key or open_key
        if raw_key:
            self._poison_raw(raw_key)
        for pair, recorded in list(self._dispatch_tools.items()):
            if recorded == logical_id:
                self._dispatch_tools.pop(pair, None)
        for key, candidates in list(self._occurrences.items()):
            for serial, recorded in list(candidates.items()):
                if recorded == logical_id:
                    candidates.pop(serial, None)
            if not candidates:
                self._occurrences.pop(key, None)

    def _track_terminal(self, logical_id: str, raw_key: str) -> None:
        self._terminal_occurrences[logical_id] = raw_key
        self._terminal_occurrences.move_to_end(logical_id)
        while len(self._terminal_occurrences) > 256:
            oldest, oldest_key = self._terminal_occurrences.popitem(last=False)
            self._forget_terminal(oldest, oldest_key)
        self._bounded(self._dispatch_prompts)

    def _raw_update_owner(self, key: str, candidates: collections.OrderedDict,
                          serial: int | None, deterministic_id: str | None,
                          tools: dict[str, dict], active_serials: list[int],
                          serial_inferred: bool = False) -> str | None:
        raw_open = self._raw_open(key)
        poisoned = (self._ambiguity_overflowed or key in self._ambiguous_raw
                    or key in self._ambiguous_overflow)
        if serial is not None and serial_inferred and poisoned:
            # The last active request is not evidence for an ID already seen under another dispatch.
            serial = None
        logical_id = self._dispatch_tools.get((serial, key)) if serial is not None else None
        if serial is not None:
            # An exact dispatch mapping remains useful even when the raw ID is ambiguous.
            if logical_id is None and serial in candidates:
                logical_id = candidates[serial]
            if logical_id is None and not poisoned:
                if deterministic_id in tools:
                    logical_id = deterministic_id
                if logical_id is None and len(raw_open) == 1:
                    # Terminal/occurrence caches may evict the mapping, but a unique open tool remains
                    # recoverable across handoff. Completed tools have already left this set.
                    logical_id = next(iter(raw_open))
                if logical_id is None and len(candidates) == 1:
                    logical_id = next(iter(candidates.values()))
            if logical_id not in tools or logical_id not in raw_open:
                return None
            return logical_id
        # A sole active request is not provenance after an earlier ambiguous ID or retired raw ID.
        if poisoned or len(active_serials) != 1 or len(raw_open) != 1:
            return None
        logical_id = next(iter(raw_open))
        if logical_id not in tools or logical_id in self._retired_raw:
            return None
        return logical_id

    @staticmethod
    def _logical_id(serial: int, key: str) -> str:
        digest = hashlib.sha256(f"{serial}\0{key}".encode("utf-8", errors="surrogatepass")).hexdigest()
        return digest[:32]

    def connect(self, agent: Any, resume: str | None, *, fork_from: str | None = None, model: str,
                mode: str = "auto", mcp_servers: list[dict[str, Any]] | None = None,
                system_append: str = "") -> bool:
        """Open or resume an ACP session. Returns True if resume/fork succeeded, False if a fresh session opened."""
        info = self._call(agent, "initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        if info.get("protocolVersion") != 1:
            raise ProtocolError("Antigravity does not support ACP v1.")
        caps = info.get("agentCapabilities") if isinstance(info.get("agentCapabilities"), dict) else {}
        self.capabilities = caps
        session_caps = caps.get("sessionCapabilities") if isinstance(caps.get("sessionCapabilities"), dict) else {}
        mcp_caps = caps.get("mcpCapabilities") if isinstance(caps.get("mcpCapabilities"), dict) else {}
        meta_caps = caps.get("_meta") if isinstance(caps.get("_meta"), dict) else {}
        agy_caps = meta_caps.get("antigravity") if isinstance(meta_caps.get("antigravity"), dict) else {}

        servers = []
        for srv in mcp_servers or []:
            if srv.get("type") == "http" and not mcp_caps.get("http"):
                continue
            servers.append(srv)

        base_options: dict[str, Any] = {"cwd": agent.cfg["workdir"], "mcpServers": servers}
        if system_append and isinstance(agy_caps.get("systemPrompt"), dict) and agy_caps["systemPrompt"].get("append"):
            base_options["_meta"] = {"antigravity": {"systemPrompt": {"append": system_append}}}

        attached = False
        if resume:
            method = "session/resume" if "resume" in session_caps else "session/load"
            try:
                # session/load may replay the whole history. Only a session/prompt can produce new output.
                result = self._call(agent, method, {**base_options, "sessionId": resume})
                self.session = _text(result.get("sessionId", resume))
                if not self.session or self.session != resume:
                    raise SessionUnavailable("Antigravity did not confirm the requested session.", setup_rejected=True)
                attached = True
            except ProtocolError as exc:
                quota_error = exc.quota_exhausted or _is_quota_error(
                    exc.code, exc.detail, str(exc), self.stderr_tail)
                rejected = (
                    not exc.prompt_dispatched and not exc.mutated and not exc.tools and not exc.partial_text
                    and not exc.has_children and not exc.has_running_child and not exc.has_wakes
                    and not exc.has_chats and not exc.chats and not exc.disconnected and not exc.timed_out
                    and not quota_error
                    and (exc.setup_rejected or exc.code in (-32001, -32002, -32003)
                         or (exc.code == -32000 and "incompatible trajectory" in exc.detail.lower()))
                )
                raise SessionUnavailable(
                    str(exc), code=exc.code, detail=exc.detail, setup_rejected=rejected,
                    quota_exhausted=quota_error, disconnected=exc.disconnected, timed_out=exc.timed_out,
                ) from None
        elif fork_from and "fork" in session_caps:
            try:
                result = self._call(agent, "session/fork", {**base_options, "sessionId": fork_from})
                self.session = _text(result.get("sessionId"))
                if not self.session:
                    raise SessionUnavailable("Antigravity did not return a forked session ID.", setup_rejected=True)
                attached = True
            except ProtocolError as exc:
                quota_error = exc.quota_exhausted or _is_quota_error(
                    exc.code, exc.detail, str(exc), self.stderr_tail)
                rejected = (
                    not exc.prompt_dispatched and not exc.mutated and not exc.tools and not exc.partial_text
                    and not exc.has_children and not exc.has_running_child and not exc.has_wakes
                    and not exc.has_chats and not exc.chats and not exc.disconnected and not exc.timed_out
                    and not quota_error
                    and (exc.setup_rejected or exc.code in (-32001, -32002, -32003)
                         or (exc.code == -32000 and "incompatible trajectory" in exc.detail.lower()))
                )
                raise SessionUnavailable(
                    str(exc), code=exc.code, detail=exc.detail, setup_rejected=rejected,
                    quota_exhausted=quota_error, disconnected=exc.disconnected, timed_out=exc.timed_out,
                ) from None
        else:
            result = self._call(agent, "session/new", base_options)
            self.session = _text(result.get("sessionId"))
            if not self.session:
                raise ProtocolError("Antigravity did not confirm the new session.")

        self.ensure_model(agent, model)
        self.ensure_mode(agent, mode)
        return attached

    def ensure_model(self, agent: Any, model: str) -> None:
        if model and model != self.model:
            self._call(agent, "session/set_model", {"sessionId": self.session, "modelId": model})
            self.model = model

    def ensure_mode(self, agent: Any, mode: str) -> None:
        if mode and mode != self.mode:
            self._call(agent, "session/set_mode", {"sessionId": self.session, "modeId": mode})
            self.mode = mode

    def prompt(self, agent: Any, blocks: list[dict[str, Any]]) -> dict:
        self._prepare_prompt(agent)
        parts: list[str] = []
        tools: dict[str, dict] = {}
        tool_order: list[str] = []
        terminal_tool_ids: set[str] = set()
        occurrences = getattr(self, "_occurrences", None)
        if not isinstance(occurrences, collections.OrderedDict):
            occurrences = self._occurrences = collections.OrderedDict()
        terminal_occurrences = getattr(self, "_terminal_occurrences", None)
        if not isinstance(terminal_occurrences, collections.OrderedDict):
            terminal_occurrences = self._terminal_occurrences = collections.OrderedDict()
        dispatch_tools = getattr(self, "_dispatch_tools", None)
        if not isinstance(dispatch_tools, collections.OrderedDict):
            dispatch_tools = self._dispatch_tools = collections.OrderedDict()
        ambiguous_raw = getattr(self, "_ambiguous_raw", None)
        if not isinstance(ambiguous_raw, collections.OrderedDict):
            ambiguous_raw = self._ambiguous_raw = collections.OrderedDict()
        if not hasattr(self, "_ambiguous_overflow"):
            self._ambiguous_overflow = collections.OrderedDict()
        if not hasattr(self, "_ambiguity_overflowed"):
            self._ambiguity_overflowed = False
        if not hasattr(self, "_retired_raw"):
            self._retired_raw = collections.OrderedDict()
        if not hasattr(self, "_open_occurrences"):
            self._open_occurrences = collections.OrderedDict()
        self._active_dispatches = getattr(self, "_active_dispatches", set())
        if not hasattr(self, "_dispatch_prompts"):
            self._dispatch_prompts = collections.OrderedDict()
        usage: dict[str, int] = {}
        blocked_title: str | None = None
        boundary = False
        in_thought = False
        mutated = False
        has_terminal_tool = False

        def close_thought() -> None:
            nonlocal in_thought
            if in_thought:
                in_thought = False
                try:
                    agent._on_stream("response.reasoning_summary_part.done", {})
                except Exception as exc:  # noqa: BLE001  (diagnostic publication must not replay a dispatched prompt)
                    agent._acp_persistence_failed = True
                    agent._acp_persistence_error = exc

        def update(item: dict) -> None:
            nonlocal blocked_title, boundary, in_thought, mutated, has_terminal_tool
            kind = _text(item.get("sessionUpdate"))
            if kind == "agent_thought_chunk":
                content = item.get("content")
                if isinstance(content, dict) and content.get("type") == "text":
                    chunk = _text(content.get("text"))
                    if chunk:
                        if not in_thought:
                            in_thought = True
                            agent._on_stream("response.reasoning_summary_part.added", {})
                        agent._on_stream("response.reasoning_summary_text.delta", {"delta": chunk})
            elif kind == "agent_message_chunk":
                content = item.get("content")
                if isinstance(content, dict) and content.get("type") == "text":
                    chunk = _text(content.get("text"))
                    if chunk:
                        close_thought()
                        chunk = ("\n\n" if boundary and parts else "") + chunk
                        boundary = False
                        parts.append(chunk)
                        event = {"delta": chunk}
                        if item.get("_freehand_chat_request_id"):
                            event["request_id"] = item["_freehand_chat_request_id"]
                        agent._on_stream("response.output_text.delta", event)
                        return chunk
            elif kind in ("tool_call", "tool_call_update"):
                close_thought()
                key = _text(item.get("toolCallId"))
                if not key:
                    raise ProtocolError("ACP tool update has no identifier.")
                serial = item.get("_freehand_prompt_serial")
                serial_inferred = item.get("_freehand_prompt_serial_inferred") is True
                if type(serial) is not int or serial < 1:
                    serial = None
                    serial_inferred = False
                active_serials = item.get("_freehand_active_serials")
                if not isinstance(active_serials, list):
                    active_serials = list(self._active_dispatches)
                raw_kind = _text(item.get("kind"))
                raw = item.get("rawInput") if isinstance(item.get("rawInput"), dict) else {}
                raw_command = _text(raw.get("CommandLine")) or _text(raw.get("command"))
                if raw_kind in MUTATING_TOOL_KINDS or raw_command or item.get("content"):
                    mutated = True
                if item.get("status") in TERMINAL_STATUSES:
                    has_terminal_tool = True
                is_start = kind == "tool_call"
                candidates = occurrences.get(key, {})
                deterministic_id = self._logical_id(serial, key) if serial is not None else None
                if is_start:
                    if serial is None or serial not in self._active_dispatches:
                        # This is an untagged start while multiple dispatches are outstanding. Keep it
                        # visible as an independent occurrence and poison its raw ID for updates.
                        logical_id = uuid.uuid4().hex
                        self._track_occurrence(key, serial, logical_id)
                    else:
                        logical_id = dispatch_tools.get((serial, key))
                        if logical_id is None:
                            logical_id = deterministic_id
                        prior_start = tools.get(logical_id)
                        if ((prior_start and prior_start.get("status") in TERMINAL_STATUSES)
                                or logical_id in terminal_occurrences or logical_id in self._retired_raw):
                            return None
                        self._track_occurrence(key, serial, logical_id)
                else:
                    logical_id = self._raw_update_owner(
                        key, candidates, serial, deterministic_id, tools, active_serials, serial_inferred)
                    if logical_id is None:
                        return None
                if logical_id in terminal_occurrences or logical_id in self._retired_raw:
                    return None
                prior = tools.get(logical_id, {})
                tool = _tool(item, prior)
                if tool != prior:
                    if not prior:
                        agent.meta["tool_calls"] += 1
                        tool_order.append(logical_id)
                    if tool["tool_kind"] == "execute" and prior.get("tool_kind") != "execute":
                        agent.meta["bash_calls"] += 1
                    if tool["tool_kind"] in MUTATING_TOOL_KINDS or tool.get("command") or tool.get("diff"):
                        mutated = True
                    tool["_acp_id"] = logical_id
                    tools[logical_id] = tool
                    boundary = True
                    terminal = tool["status"] in TERMINAL_STATUSES
                    if terminal:
                        terminal_tool_ids.add(logical_id)
                        has_terminal_tool = True
                        self._track_terminal(logical_id, key)
                        self._open_occurrences.pop(logical_id, None)
                    was_active = prior.get("status") in ("pending", "in_progress")
                    _publish_live_tool(agent, logical_id, tool, immediate=not prior or terminal or was_active,
                                       logical_id=logical_id, activity_start=not prior)
                    public_tool = {name: value for name, value in tool.items() if not name.startswith("_")}
                    agent.observe("agy_tool", id=logical_id, first=not prior, **public_tool)
            elif kind == "plan":
                raw_entries = item.get("entries") if isinstance(item.get("entries"), list) else []
                entries = []
                for entry in raw_entries[:20]:
                    if isinstance(entry, dict) and _text(entry.get("content")):
                        entries.append({
                            "content": " ".join(_text(entry.get("content")).split())[:200],
                            "status": _text(entry.get("status")) or "pending",
                            "priority": _text(entry.get("priority")),
                        })
                if entries:
                    agent.observe("agy_plan", entries=entries)
            elif kind == "permission_required":
                close_thought()
                title = _text(item.get("title")) or "a tool action"
                blocked_title = title
                agent.observe("agy_permission",
                              message=f"Antigravity requested approval for {title}. Tool not approved.")
            elif kind == "usage_update":
                got = _usage(item)
                if got:
                    usage.update(got)
                    if "context_used" in got:
                        agent.meta["last_context_tokens"] = got["context_used"]
                        if got.get("context_size") and not agent.cfg.get("context_window"):
                            agent.cfg["context_window"] = got["context_size"]
                        agent.notify_route()

        agent._acp_prompt_dispatched = False
        agent._acp_prompt_rejected = False
        agent._acp_persistence_failed = False
        agent._acp_persistence_error = None
        agent._acp_prompt_evidence = {}
        children = _ChildProgress(self.identity.home, self.session, proc_pid=self.proc.pid)
        params = {"sessionId": self.session, "prompt": blocks}
        wakes: dict[int, tuple[str, Path]] = {}
        chats: dict[int, tuple[str, list[tuple[str, bytes]], str]] = {}
        acknowledged_chats: dict[str, tuple[str, list[tuple[str, bytes]], str]] = {}
        def evidence() -> dict[str, Any]:
            running_child = children.has_running_child()
            has_children = bool(children.steps) or running_child
            has_wakes = bool(agent.acp_receipts)
            has_chats = bool(agent.acp_chat_attempted or agent.acp_chats or acknowledged_chats)
            result = {
                "mutated": mutated or has_children or has_wakes or has_chats or agent._acp_persistence_failed,
                "conversation_id": self.session,
                "tools": [tools[k] for k in tool_order if k in tools],
                "has_children": has_children,
                "has_running_child": running_child,
                "has_wakes": has_wakes,
                "wakes": list(wakes.values()),
                "has_chats": has_chats,
                "has_terminal_tool": has_terminal_tool or bool(terminal_tool_ids),
                "chats": list(acknowledged_chats.values()),
                "partial_text": "".join(parts).strip(),
                "prompt_dispatched": agent._acp_prompt_dispatched,
            }
            agent._acp_prompt_evidence = dict(result)
            return result

        def cancel() -> None:
            try:
                self._send(method="session/cancel", params={"sessionId": self.session})
            except Exception:
                pass

        try:
            result = self._call(agent, "session/prompt", params, update, children, wakes, chats, acknowledged_chats)
            missing = agent.acp_chat_attempted - agent.acp_chat_acknowledged
            if missing:
                raise ProtocolError("ACP ended with an unacknowledged phone chat; review before retrying.",
                                    **dict(evidence(), mutated=True))
        except ProtocolError as exc:
            close_thought()
            details = evidence()
            for key, value in details.items():
                if key == "mutated":
                    exc.mutated = exc.mutated or value
                elif key == "conversation_id":
                    exc.conversation_id = exc.conversation_id or value
                elif key == "partial_text":
                    exc.partial_text = exc.partial_text or value
                elif key == "tools":
                    if not exc.tools:
                        exc.tools = value
                elif key == "wakes":
                    if not exc.wakes:
                        exc.wakes = value
                elif key == "chats":
                    exc.chats = value
                elif key != "prompt_dispatched":
                    setattr(exc, key, getattr(exc, key) or value)
            # Preserve evidence carried by the exception as well as the agent's current run state.
            exc.prompt_dispatched = bool(agent._acp_prompt_dispatched or exc.prompt_dispatched)
            # A peer rejection after dispatch or a tool result is not a setup rejection and must never authorize replay.
            exc.setup_rejected = bool(
                (exc.setup_rejected or agent._acp_prompt_rejected)
                and not exc.prompt_dispatched and not exc.mutated and not details["tools"]
            )
            exc.quota_exhausted = exc.quota_exhausted or _is_quota_error(
                exc.code, exc.detail, str(exc), self.stderr_tail)
            if agent._acp_prompt_dispatched:
                for key in tool_order:
                    if key in tools:
                        try:
                            _publish_live_tool(agent, key, tools[key], immediate=False, flush=False,
                                               logical_id=tools[key].get("_acp_id"), journal=True,
                                               record_activity=False)
                        except Exception:
                            agent._acp_persistence_failed = True
                            exc.mutated = True
                            exc.conversation_id = exc.conversation_id or self.session
                if agent._acp_persistence_failed:
                    exc.mutated = True
                    exc.conversation_id = exc.conversation_id or self.session
                    exc.setup_rejected = False
                    exc.tools = exc.tools or details["tools"]
                    exc.partial_text = exc.partial_text or details["partial_text"]
                cancel()
            raise
        except BaseException as exc:
            close_thought()
            if agent._acp_prompt_dispatched:
                protocol = ProtocolError("Invalid or interrupted ACP exchange after prompt dispatch.", **evidence())
                protocol.prompt_dispatched = bool(
                    protocol.prompt_dispatched or getattr(exc, "prompt_dispatched", False))
                protocol.setup_rejected = False
                protocol.disconnected = isinstance(exc, OSError)
                for key in tool_order:
                    if key in tools:
                        try:
                            _publish_live_tool(agent, key, tools[key], immediate=False, flush=False,
                                               logical_id=tools[key].get("_acp_id"), journal=True,
                                               record_activity=False)
                        except Exception:
                            agent._acp_persistence_failed = True
                            protocol.mutated = True
                if agent._acp_persistence_failed:
                    protocol.mutated = True
                    protocol.setup_rejected = False
                cancel()
                raise protocol from exc
            cancel()
            raise
        close_thought()
        # Flush before stopped-result handling so persistence errors cannot hide partial output or tools.
        for key in tool_order:
            if key in tools:
                try:
                    _publish_live_tool(agent, key, tools[key], immediate=False, flush=True,
                                       logical_id=tools[key].get("_acp_id"), record_activity=False)
                except Exception:
                    agent._acp_persistence_failed = True
        details = evidence()
        if blocked_title is not None:
            if agent._acp_persistence_failed:
                cancel()
            raise ProtocolError(f"Tool approval required for {blocked_title}. Freehand did not grant it.", **details)
        if result.get("stopReason") != "end_turn":
            reason = _text(result.get("stopReason"))
            extra = f" ({reason})" if reason else ""
            message = f"Antigravity stopped before completing the turn{extra}."
            if agent._acp_persistence_failed:
                message += " ACP tool journal also failed after prompt dispatch."
                cancel()
            raise ProtocolError(message, quota_exhausted=_is_quota_error(None, reason, reason, self.stderr_tail),
                                **details)
        usage.update(_usage(result))
        if agent._acp_persistence_failed:
            cancel()
            raise ProtocolError("ACP tool journal failed after prompt dispatch.", **evidence())
        return {
            "response": "".join(parts),
            "wakes": details["wakes"],
            "chats": details["chats"],
            "has_chats": details["has_chats"],
            "conversation_id": self.session,
            "usage": usage,
            "tools": details["tools"],
            "mutated": details["mutated"],
            "has_children": details["has_children"],
            "has_running_child": details["has_running_child"],
            "has_wakes": details["has_wakes"],
            "has_terminal_tool": details["has_terminal_tool"],
        }


def close(agent: Any) -> None:
    client, agent._neon_client = agent._neon_client, None
    if client:
        client.shutdown()


def run(agent: Any, env: dict, identity: WorkerKey, resume: str | None, blocks: list[dict[str, Any]], *,
        model: str, mode: str = "auto", fork_from: str | None = None,
        mcp_servers: list[dict[str, Any]] | None = None, system_append: str = "") -> dict:
    complete = False
    watchdog: threading.Timer | None = None
    client = None
    # Each ACP run owns its dispatch evidence; a setup failure must not inherit the previous turn's prompt.
    agent._acp_prompt_dispatched = False
    agent._acp_prompt_rejected = False
    agent._acp_prompt_evidence = {}
    try:
        if not agent._neon_client:
            agent._neon_client = Client(env, identity)
        client = agent._neon_client
        # A full stdin pipe must not prevent cancellation. Allow a graceful session/cancel before killing the child.
        watchdog = threading.Timer(2, _kill, (client.proc,))
        watchdog.daemon = True
        agent._set_abort(watchdog.start)
        if not client.session:
            client.connect(agent, resume, fork_from=fork_from, model=model, mode=mode,
                           mcp_servers=mcp_servers, system_append=system_append)
        else:
            client.ensure_model(agent, model)
            client.ensure_mode(agent, mode)
        agent._check_cancel()
        reply = client.prompt(agent, blocks)
        complete = bool(reply["response"].strip())
        return reply
    except SessionUnavailable:
        raise
    except ProtocolError:
        raise
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError) as exc:
        dispatched = client is not None and getattr(agent, "_acp_prompt_dispatched", False)
        if dispatched and client.session:
            details = dict(getattr(agent, "_acp_prompt_evidence", {}) or {})
            details.update({
                "mutated": True, "conversation_id": client.session, "prompt_dispatched": True,
                "setup_rejected": False,
            })
            details.setdefault("has_wakes", bool(agent.acp_receipts))
            details.setdefault("wakes", [item for lane, item in agent.acp_prompt_order if lane == "wake"])
            details.setdefault("has_chats", bool(agent.acp_chat_attempted or agent.acp_chats))
            details.setdefault("chats", [item for lane, item in agent.acp_prompt_order if lane == "chat"])
            raise ProtocolError("Invalid or interrupted ACP exchange after prompt dispatch.", **details) from exc
        raise ProtocolError("Invalid or interrupted ACP exchange.") from exc
    finally:
        agent._set_abort(None)
        if watchdog is not None:
            watchdog.cancel()
        if not complete or getattr(agent, "cancelled", False):
            close(agent)
        agent._check_cancel()
