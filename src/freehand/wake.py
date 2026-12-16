"""Same-session side-chain wake channel for live Freehand sessions.

Each live interactive session (TUI or Web Controller) binds a private Unix domain socket
at ``<session_dir>/wake.sock`` (mode 0600, unlinked cleanly on exit). External triggers
(e.g. ``/when`` Slurm/Execute completion hooks or ``freehand wake <session_id> <msg>``)
deliver side-chain events directly into that running session:
  - When idle: start a new turn while preserving the draft. Terminal wakes are saved before acknowledgement.
  - When busy: steer the running response. Neon uses a second prompt on the same ACP session;
    notices not claimed by that transport remain pending for a separate turn.
  - When exited: ``wake.sock`` is gone and ``send_wake()`` raises ``WakeUnavailable`` cleanly.
"""
from __future__ import annotations

import json
import os
import socket
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

WAKE_SOCK_NAME = "wake.sock"
MAX_PAYLOAD_BYTES = 256 * 1024


class WakeUnavailable(RuntimeError):
    """Raised when a target Freehand session has no live wake socket."""


def format_wake_message(text: str, *, source: str = "external") -> str:
    """Wrap side-chain wake text with clear provenance distinct from direct user authorization."""
    tag = (source or "external").strip() or "external"
    body = (text or "").strip()
    return f"[wake · {tag}] (side-chain trigger notice, not new user authorization)\n{body}"


@dataclass(frozen=True)
class Notice:
    source: str
    text: str
    pending: Path | None = None

    @property
    def display(self) -> str:
        return f"[wake · {self.source}] {self.text}"

    @property
    def message(self) -> str:
        return format_wake_message(self.text, source=self.source)

    def save(self, directory: Path) -> Notice:
        """The socket may acknowledge the wake only once the full body is recoverable."""
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        stream = tempfile.NamedTemporaryFile(mode="w", dir=directory, prefix=f"{time.time_ns()}-",
                                             encoding="utf-8", delete=False)
        tmp = Path(stream.name)
        pending = tmp.with_suffix(".pending.json")
        try:
            with stream:
                json.dump({"source": self.source, "text": self.text}, stream, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            tmp.replace(pending)
        finally:
            tmp.unlink(missing_ok=True)
        return Notice(self.source, self.text, pending)

    def claim(self) -> Path | None:
        # A timeout or crash after submission does not mean the agent took no actions. Never auto-replay it.
        if self.pending is not None:
            return self.pending.rename(self.pending.with_name(self.pending.name.replace(".pending.", ".unconfirmed.")))
        return None

    @classmethod
    def load(cls, path: Path) -> Notice:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not all(isinstance(data.get(k), str) and data[k] for k in ("source", "text")):
            raise ValueError("invalid wake receipt")
        return cls(data["source"], data["text"], path)


def claim_for_acp(pending: deque[Notice]) -> tuple[str, Path] | None:
    """The caller holds the UI queue lock. Mark uncertain before the first byte can reach agy."""
    if not pending:
        return None
    notice = pending[0]
    try:
        receipt = notice.claim()
    except OSError:
        return None  # idle dispatch handles a missing/unwritable receipt separately
    if receipt is None:
        return None
    pending.popleft()
    return notice.message, receipt


def socket_path(session_dir: Path) -> Path:
    return Path(session_dir) / WAKE_SOCK_NAME


class WakeServer:
    """Background Unix-socket listener bound to ``<session_dir>/wake.sock``."""

    def __init__(self, session_dir: Path, on_wake: Callable[[dict[str, Any]], str]) -> None:
        self.session_dir = Path(session_dir)
        self.path = socket_path(self.session_dir)
        self._on_wake = on_wake
        self._stop = threading.Event()
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        if not hasattr(socket, "AF_UNIX"):
            return False
        self.session_dir.mkdir(parents=True, exist_ok=True)
        # Clean up any stale socket left by an ungraceful crash only if nothing listens on it.
        if self.path.exists():
            try:
                if probe_wake(self.session_dir, timeout=0.3):
                    return False
            except Exception:
                pass
            try:
                self.path.unlink()
            except OSError:
                return False
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.bind(str(self.path))
            os.chmod(self.path, 0o600)
            sock.listen(8)
            sock.settimeout(0.5)
        except OSError:
            sock.close()
            return False
        self._sock = sock
        self._thread = threading.Thread(target=self._serve, name=f"freehand-wake-{self.session_dir.name}", daemon=True)
        self._thread.start()
        return True

    def _serve(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                self._handle(conn)
            except Exception:
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def _handle(self, conn: socket.socket) -> None:
        conn.settimeout(2.0)
        chunks: list[bytes] = []
        total = 0
        while total < MAX_PAYLOAD_BYTES:
            data = conn.recv(4096)
            if not data:
                break
            chunks.append(data)
            total += len(data)
            if b"\n" in data:
                break
        raw = b"".join(chunks).split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
        if not raw:
            self._reply(conn, {"ok": False, "error": "empty payload"})
            return
        try:
            req = json.loads(raw)
        except ValueError:
            self._reply(conn, {"ok": False, "error": "invalid json"})
            return
        if not isinstance(req, dict):
            self._reply(conn, {"ok": False, "error": "payload must be an object"})
            return
        if req.get("ping"):
            self._reply(conn, {"ok": True, "alive": True, "session_id": self.session_dir.name})
            return
        text = str(req.get("text") or "").strip()
        if not text:
            self._reply(conn, {"ok": False, "error": "empty text"})
            return
        source = str(req.get("source") or "external").strip() or "external"
        try:
            status = self._on_wake({"text": text, "source": source})
            self._reply(conn, {"ok": True, "status": status, "session_id": self.session_dir.name})
        except Exception as exc:  # noqa: BLE001
            self._reply(conn, {"ok": False, "error": str(exc)})

    @staticmethod
    def _reply(conn: socket.socket, payload: dict[str, Any]) -> None:
        try:
            conn.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        except OSError:
            pass

    def close(self) -> None:
        if self._sock is None:  # Another terminal may already own the listener for this session.
            return
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        self._sock = None
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            pass


def _rpc(session_dir: Path, payload: dict[str, Any], *, timeout: float = 5.0) -> dict[str, Any]:
    path = socket_path(session_dir)
    if not path.exists():
        raise WakeUnavailable(f"No live wake socket for session {Path(session_dir).name} ({path})")
    if not hasattr(socket, "AF_UNIX"):
        raise WakeUnavailable("Unix domain sockets are unavailable on this platform")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(str(path))
        sock.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        chunks: list[bytes] = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
            if b"\n" in data:
                break
    except OSError as exc:
        raise WakeUnavailable(f"Session {Path(session_dir).name} is not listening on {path}: {exc}") from exc
    finally:
        sock.close()
    raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
    if not raw:
        raise WakeUnavailable(f"Session {Path(session_dir).name} closed wake socket without replying")
    return json.loads(raw)


def probe_wake(session_dir: Path, *, timeout: float = 1.0) -> bool:
    try:
        res = _rpc(session_dir, {"ping": True}, timeout=timeout)
        return bool(res.get("ok") and res.get("alive"))
    except (WakeUnavailable, ValueError):
        return False


def send_wake(session_dir: Path, text: str, *, source: str = "external", timeout: float = 5.0) -> dict[str, Any]:
    res = _rpc(session_dir, {"text": text, "source": source}, timeout=timeout)
    if not res.get("ok"):
        raise WakeUnavailable(str(res.get("error") or "wake rejected"))
    return res


def list_live_sessions(sessions_root: Path) -> list[dict[str, Any]]:
    """Return metadata dicts for every session under ``sessions_root`` with an active wake socket."""
    out: list[dict[str, Any]] = []
    if not sessions_root.is_dir():
        return out
    for sdir in sorted(sessions_root.iterdir(), reverse=True):
        if not sdir.is_dir() or not socket_path(sdir).exists():
            continue
        if not probe_wake(sdir, timeout=0.5):
            continue
        cwd, title = "", ""
        meta_p = sdir / "session.json"
        if meta_p.is_file():
            try:
                m = json.loads(meta_p.read_text(encoding="utf-8"))
                cwd = str(m.get("cwd") or "")
                title = str(m.get("title") or "")
            except (OSError, ValueError):
                pass
        out.append({"id": sdir.name, "path": str(sdir), "cwd": cwd, "title": title})
    return out
