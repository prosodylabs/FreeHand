"""Same-session side-chain wake channel for live Freehand sessions.

Each live interactive session (TUI or Web Controller) binds a private Unix domain socket
at ``<session_dir>/wake.sock`` (mode 0600, unlinked cleanly on exit). External triggers
(e.g. ``/when`` Slurm/Execute completion hooks or ``freehand wake <session_id> <msg>``)
deliver side-chain events directly into that running session:
  - When idle: start a new turn while preserving the draft. Terminal wakes are saved before acknowledgement.
  - When busy: tracked notices stay durable. Neon can use a second prompt on the same ACP session;
    notices not claimed by that transport remain pending for a separate turn.
  - When exited: ``wake.sock`` is gone and ``send_wake()`` raises ``WakeUnavailable`` cleanly.
"""
from __future__ import annotations

import atexit
import errno
import hashlib
import json
import math
import re
import os
import signal
import socket
import stat
import tempfile
import threading
import time
import weakref
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from freehand import phonechat
from freehand.session_contract import CAPABILITIES, SessionContract

WAKE_SOCK_NAME = "wake.sock"
RECOVERY_SECONDS = 0.5

_CLEANUP_LOCK = threading.Lock()
_LIVE_WAKE_SERVERS: tuple[weakref.ReferenceType["WakeServer"], ...] = ()
_ATEXIT_REGISTERED = False
_INSTALLED_SIGNALS: dict[int, Any] = {}


def _unlink_all_live_wake_servers() -> None:
    for server_ref in _LIVE_WAKE_SERVERS:
        srv = server_ref()
        if srv is not None:
            srv._unlink_owned()


def _shared_signal_handler(signum: int, frame: Any) -> None:
    try:
        _unlink_all_live_wake_servers()
    finally:
        try:
            signal.signal(signum, signal.SIG_DFL)
        except (OSError, ValueError):
            pass
        os.kill(os.getpid(), signum)


def _live_server_refs() -> tuple[weakref.ReferenceType["WakeServer"], ...]:
    return tuple(ref for ref in _LIVE_WAKE_SERVERS if ref() is not None)


def _publish_live_server_refs(srv: "WakeServer", *, register: bool) -> None:
    global _LIVE_WAKE_SERVERS
    refs = [ref for ref in _live_server_refs() if ref() is not srv]
    if register:
        refs.append(weakref.ref(srv))
    # The caller holds the writer lock; signal cleanup only reads this immutable tuple.
    _LIVE_WAKE_SERVERS = tuple(refs)


def _register_live_server(srv: "WakeServer") -> None:
    global _ATEXIT_REGISTERED
    with _CLEANUP_LOCK:
        _publish_live_server_refs(srv, register=True)
        if not _ATEXIT_REGISTERED:
            atexit.register(_unlink_all_live_wake_servers)
            _ATEXIT_REGISTERED = True
        if threading.current_thread() is not threading.main_thread():
            return
        for sig_name in ("SIGTERM", "SIGHUP"):
            sig = getattr(signal, sig_name, None)
            if sig is None or sig in _INSTALLED_SIGNALS:
                continue
            try:
                # Only wrap default terminating dispositions; never unlink on SIG_IGN or custom returning handlers.
                if signal.getsignal(sig) == signal.SIG_DFL:
                    signal.signal(sig, _shared_signal_handler)
                    _INSTALLED_SIGNALS[sig] = _shared_signal_handler
            except (OSError, ValueError):
                continue


def _unregister_live_server(srv: "WakeServer") -> None:
    with _CLEANUP_LOCK:
        _publish_live_server_refs(srv, register=False)
        if _live_server_refs() or threading.current_thread() is not threading.main_thread():
            return
        for sig, handler in list(_INSTALLED_SIGNALS.items()):
            try:
                if signal.getsignal(sig) is handler:
                    signal.signal(sig, signal.SIG_DFL)
            except (OSError, ValueError):
                pass
        _INSTALLED_SIGNALS.clear()
MAX_PAYLOAD_BYTES = 256 * 1024


class WakeUnavailable(RuntimeError):
    """Raised when a target Freehand session has no live wake socket."""


class WakeOffline(WakeUnavailable):
    """No connection was established; no request bytes could have been sent."""


def format_wake_message(text: str, *, source: str = "external") -> str:
    """Keep the source separate from the reminder text."""
    tag = (source or "external").strip() or "external"
    body = (text or "").strip()
    return f"[wake · {tag}]\n{body}"


def _stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _digest(source: str, text: str) -> str:
    return hashlib.sha256(json.dumps([source, text]).encode()).hexdigest()


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            json.dump(data, stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
        dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        tmp.unlink(missing_ok=True)


def _receipt(directory: Path, key: str) -> Path:
    if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{32}", key):
        raise ValueError("invalid wake ID")
    return directory.parent / "wake-receipts" / f"{key}.json"


def _mark(path: Path, state: str) -> None:
    # Old untracked notices keep their original two-file protocol.
    key = path.name.split('.')[0]
    if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{32}", key):
        return
    receipt = _receipt(path.parent, key)
    data = json.loads(receipt.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("wake_id") != key:
        raise ValueError("invalid wake metadata")
    data["state"] = state
    data.setdefault(state + "_at", _stamp())
    _write(receipt, data)


class TurnReceipts:
    """One worker's current turn. Only model dispatch, not a prompt interrupt, counts as started."""

    def __init__(self) -> None:
        self.primary: tuple[Path, ...] = ()
        self.steered: list[Path] = []
        self.started = False

    def model_call(self) -> None:
        if self.primary and not self.started:
            for path in self.primary:
                _mark(path, "started")
            self.started = True

    def steered_prompt_sent(self) -> None:
        if self.steered:
            _mark(self.steered[-1], "started")

    def run(self, receipt: Path | tuple[Path, ...] | None, submit: Callable[[], bool]) -> bool:
        self.primary = (receipt,) if isinstance(receipt, Path) else receipt or ()
        self.started = False
        ok = False
        try:
            ok = submit()
            # Observer exceptions are non-fatal. A partial started write must still retain the whole batch.
            if len(self.primary) > 1 and not self.started:
                ok = False
            return ok
        finally:
            primary, steered = self.primary, self.steered
            self.primary, self.steered = (), []
            # Success means submit returned *after* saving the reply. Until then every body is unconfirmed.
            for path in primary:
                _mark(path, "completed" if ok and self.started else "failed")
            # ACP deletes the claim only after committing the corresponding response to the transcript.
            for path in steered:
                _mark(path, "completed" if ok and not path.exists() else "failed")


def pending_paths(directory: Path) -> list[Path]:
    # Random wake IDs do not sort in delivery order. A claim may race directory enumeration.
    def order(path: Path) -> int:
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return 0
    return sorted(directory.glob("*.pending.json"), key=order)


@dataclass(frozen=True)
class Notice:
    source: str
    text: str
    pending: Path | None = None
    wake_id: str = ""

    @property
    def display(self) -> str:
        return f"[wake · {self.source}] {self.text}"

    @property
    def message(self) -> str:
        return format_wake_message(self.text, source=self.source)

    def save(self, directory: Path) -> Notice:
        """The socket may acknowledge the wake only once the full body is recoverable."""
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        key = self.wake_id or f"{time.time_ns()}-{os.urandom(4).hex()}"
        pending = directory / f"{key}.pending.json"
        data = {"source": self.source, "text": self.text}
        if self.wake_id:
            receipt = _receipt(directory, key)
            data.update(wake_id=key, delivered_at=_stamp())
        _write(pending, data)
        if self.wake_id:
            try:
                self._record_delivery(receipt, data["delivered_at"])
            except OSError:
                pending.unlink(missing_ok=True)
                raise
        return Notice(self.source, self.text, pending, self.wake_id)

    def _record_delivery(self, path: Path, delivered: str) -> None:
        _write(path, {"wake_id": self.wake_id, "session_id": path.parents[2].name,
                      "digest": _digest(self.source, self.text), "state": "delivered", "delivered_at": delivered})

    def is_delivered(self, directory: Path) -> bool:
        """Check both durable halves without repairing either or trusting an in-memory copy alone."""
        if not self.wake_id or not re.fullmatch("[0-9a-f]{32}", self.wake_id):
            return False
        if self.pending != directory / (self.wake_id + ".pending.json"):
            return False
        try:
            receipt = _receipt(directory, self.wake_id)
            if (directory.is_symlink() or receipt.parent.is_symlink() or self.pending.is_symlink()
                    or not self.pending.is_file() or self.pending.stat().st_size > MAX_PAYLOAD_BYTES + 1024
                    or (directory / (self.wake_id + ".unconfirmed.json")).exists()
                    or receipt.is_symlink() or not receipt.is_file() or receipt.stat().st_size > 4096):
                return False
            body = json.loads(self.pending.read_text(encoding="utf-8"), object_pairs_hook=phonechat._unique_fields)
            saved = json.loads(receipt.read_text(encoding="utf-8"), object_pairs_hook=phonechat._unique_fields)
            return (isinstance(saved, dict) and saved.get("state") == "delivered"
                    and not any(k in saved for k in ("claimed_at", "started_at", "completed_at", "failed_at"))
                    and isinstance(saved.get("delivered_at"), str) and bool(saved["delivered_at"])
                    and body == dict(source=self.source, text=self.text, wake_id=self.wake_id,
                                     delivered_at=saved["delivered_at"])
                    and saved.get("session_id") == directory.parents[1].name and saved.get("wake_id") == self.wake_id
                    and saved.get("digest") == _digest(self.source, self.text))
        except (OSError, ValueError, RecursionError):
            return False

    def claim(self) -> Path | None:
        # A timeout or crash after submission does not mean the agent took no actions. Never auto-replay it.
        if self.pending is not None:
            path = self.pending.rename(self.pending.with_name(self.pending.name.replace(".pending.", ".unconfirmed.")))
            try:
                _mark(path, "claimed")
            except ValueError as exc:
                raise OSError("invalid receipt") from exc
            return path
        return None

    @classmethod
    def load(cls, path: Path, *, verify: bool = False) -> Notice:
        if verify and (path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_PAYLOAD_BYTES + 1024):
            raise ValueError("invalid wake file")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not all(isinstance(data.get(k), str) and data[k] for k in ("source", "text")):
            raise ValueError("invalid wake receipt")
        key = data.get("wake_id", "")
        notice = cls(data["source"], data["text"], path, key)
        if verify and (key or re.fullmatch(r"[a-f0-9]{32}\.pending\.json", path.name)):
            if not isinstance(key, str) or not notice.is_delivered(path.parent):
                raise ValueError("unverified wake")
            return notice
        if key:
            receipt = _receipt(path.parent, key)
            if path.name != f"{key}.pending.json":
                raise ValueError("mismatched wake ID")
            if not isinstance(data.get("delivered_at"), str):
                raise ValueError("invalid delivery time")
            if not receipt.exists():
                notice._record_delivery(receipt, data["delivered_at"])
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            if (not isinstance(saved, dict) or saved.get("state") != "delivered" or saved.get("wake_id") != key
                    or saved.get("session_id") != path.parents[2].name
                    or saved.get("digest") != _digest(notice.source, notice.text)):
                raise ValueError("wake already claimed or changed")
        return notice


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

    def __init__(self, session_dir: Path, on_wake: Callable[[dict[str, Any]], str],
                 recover: Callable[[], None] | None = None, *,
                 on_chat: Callable[[phonechat.PhoneText], str] | None = None,
                 inspect: Callable[[], dict] | None = None, queue_lock=None,
                 notify: Callable[[], None] | None = None, interrupt: Callable[[], None] | None = None,
                 get_model: Callable[[], dict] | None = None,
                 set_model: Callable[[str, str | None, bool, bool], dict] | None = None,
                 on_resume: Callable[[], None] | None = None,
                 admission_check: Callable[[dict[str, Any]], bool] | None = None) -> None:
        self.session_dir = Path(session_dir)
        self.path = socket_path(self.session_dir)
        self._on_wake = on_wake
        self._recover = recover
        self._admission_check = admission_check
        self.chat = (phonechat.OwnerChat(self.session_dir.name, on_chat, inspect,
                                         on_guarded_note=self._guarded_note)
                     if on_chat and phonechat.enabled() else None)
        self.contract: SessionContract | None = None
        self._sock_stat: os.stat_result | None = None
        self._bound_pid: int | None = None
        self._options = dict(lock=queue_lock, notify=notify, interrupt=interrupt,
                             get_model=get_model, set_model=set_model, on_resume=on_resume)
        self._stop = threading.Event()
        self._closing = threading.Event()
        self._sock: socket.socket | None = None
        self._sock_stat: os.stat_result | None = None
        self._thread: threading.Thread | None = None
        self._close_lock = threading.Lock()

    def start(self) -> bool:
        if not hasattr(socket, "AF_UNIX"):
            return False
        self.session_dir.mkdir(parents=True, exist_ok=True)
        if self.chat and self.chat.inspect:
            try:
                self.contract = SessionContract(self.session_dir, self.chat.inspect, **self._options)
                self.chat.contract = self.contract
            except OSError:
                return False
        try:
            return self._bind()
        finally:
            if self._sock is None and self.contract:
                self.contract.close()

    def _bind(self) -> bool:
        # Clean up any stale socket left by an ungraceful crash only if nothing listens on it.
        if self.path.exists():
            # A connected but busy listener must never lose ownership merely because its ping timed out.
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                probe.settimeout(0.3)
                if probe.connect_ex(str(self.path)) != errno.ECONNREFUSED:
                    return False
            try:
                self.path.unlink()
            except OSError:
                return False
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.bind(str(self.path))
            self._bound_pid = os.getpid()
            os.chmod(self.path, 0o600)
            sock.listen(8)
            sock.settimeout(0.5)
            self._sock_stat = self.path.lstat()
        except OSError:
            sock.close()
            return False
        self._sock = sock
        _register_live_server(self)
        self._thread = threading.Thread(target=self._serve, name=f"freehand-wake-{self.session_dir.name}", daemon=True)
        self._thread.start()
        return True

    def _unlink_owned(self) -> None:
        """Unlink wake.sock only if it still matches the exact inode bound by this listener.

        Note: POSIX has no atomic unlink-by-inode syscall for AF_UNIX sockets; callers must
        not replace a bound session socket concurrently with listener shutdown.
        """
        if os.getpid() != self._bound_pid:
            return
        expected = self._sock_stat
        if expected is None:
            return
        try:
            current = self.path.lstat()
        except OSError:
            return
        if current.st_dev == expected.st_dev and current.st_ino == expected.st_ino:
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                pass

    def _serve(self) -> None:
        assert self._sock is not None
        try:
            check = time.monotonic() + RECOVERY_SECONDS
            while not self._stop.is_set():
                if self._recover and time.monotonic() >= check:
                    check = time.monotonic() + RECOVERY_SECONDS
                    try:
                        self._recover()
                    except Exception:
                        pass  # a closing prompt must not kill the listener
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
        finally:
            self._closing.set()
            if self.chat:
                self.chat.close()

    def _handle(self, conn: socket.socket) -> None:
        conn.settimeout(2.0)
        limit = MAX_PAYLOAD_BYTES
        frame = bytearray()
        while True:
            block = conn.recv(min(65536, limit + 1 - len(frame)))
            fragment, newline, _ = block.partition(b"\n")
            frame.extend(fragment)
            if len(frame) > limit:
                # Only the live hub may cross the ordinary wake limit. Check its identity again at admission.
                if limit != MAX_PAYLOAD_BYTES or self.chat is None or not phonechat.hub_peer(conn):
                    self._reply(conn, {"ok": False, "error": "payload too large"})
                    return
                limit = phonechat.MAX_IMAGE_FRAME
            if newline or not block:
                break
        line = bytes(frame)
        raw = line.decode("utf-8", errors="replace").strip()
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
        if "op" in req or "images" in req or len(line) > MAX_PAYLOAD_BYTES:
            try:
                if self.chat is None:
                    raise ValueError
                result = self.chat.receive(conn, line)
                if result is not None and result.get("op") == "wake.lookup":
                    result["state"] = self._lookup(result["requestId"])
            except (OSError, RuntimeError, ValueError, RecursionError):
                result = {"ok": False, "error": "chat refused"}
            if result is not None:  # An accepted preview owns the connection until EOF.
                self._reply(conn, result)
            return
        if req.get("ping"):
            self._reply(conn, {"ok": True, "alive": True, "receipts": 1, "session_id": self.session_dir.name,
                               **({"operator_chat": True, "operator_images": True} if self.chat is not None else {}),
                               **({"session_api": 2, "capabilities": CAPABILITIES} if self.contract else {}),
                               **({"guarded_project_note": "v1"} if self._guarded_enabled() else {})})
            return
        text = str(req.get("text") or "").strip()
        if not text:
            self._reply(conn, {"ok": False, "error": "empty text"})
            return
        source = str(req.get("source") or "external").strip() or "external"
        try:
            payload = {"text": text, "source": source}
            result: dict[str, Any] = {"ok": True, "session_id": self.session_dir.name}
            key = req.get("wake_id")
            if key is not None:
                directory = self.session_dir / ".state" / "wakes"
                receipt = _receipt(directory, key)
                result["wake_id"] = payload["wake_id"] = key
                # Requests are serialized by this socket owner. Once claimed, never enqueue the body again.
                if receipt.exists():
                    data = json.loads(receipt.read_text(encoding="utf-8"))
                    if data["digest"] != _digest(source, text):
                        raise ValueError("wake ID reused with different contents")
                    self._reply(conn, dict(result, duplicate=True, status=data["state"]))
                    return
                if any(directory.glob(f"{key}.*.json")):
                    raise ValueError("wake already pending or unconfirmed")
            status = self._on_wake(payload)
            if key and not receipt.exists():
                raise WakeUnavailable("No durable receipt; check before retrying.")
            if self.contract is not None:
                self.contract.revoke_admission()
            self._reply(conn, dict(result, status="delivered" if key else status))
        except Exception as exc:  # noqa: BLE001
            self._reply(conn, {"ok": False, "error": str(exc)})

    def _guarded_enabled(self) -> bool:
        contract = self.contract
        if (contract is None or self.chat is None or self.chat.inspect is None
                or contract.fd < 0 or self._sock is None or self._sock_stat is None):
            return False
        if (contract.db is not None or contract.root.exists()) and not contract._ledger_healthy():
            return False
        return self._generation() is not None

    def _generation(self) -> str | None:
        if self._sock_stat is None:
            return None
        try:
            info = self.path.lstat()
        except OSError:
            return None
        if (not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid()
                or not os.path.samestat(info, self._sock_stat)):
            return None
        return f"{os.getpid()}:{info.st_dev}:{info.st_ino}:{info.st_ctime_ns}"

    def _guarded_note(self, conn: socket.socket, line: bytes) -> dict[str, Any]:
        """Atomic compare-and-enqueue for project.note_if_settled v1."""
        contract = self.contract
        if contract is None or not self._guarded_enabled():
            return {"ok": False, "error": "unsupported"}
        if len(line) > MAX_PAYLOAD_BYTES:
            return {"ok": False, "error": "payload too large"}
        try:
            if not phonechat.hub_peer(conn):
                return {"ok": False, "error": "unauthorized"}
            req = json.loads(line.decode("utf-8"), object_pairs_hook=phonechat._unique_fields)
            if not isinstance(req, dict):
                return {"ok": False, "error": "invalid_request"}
            if set(req) != {"op", "version", "session_id", "source", "text", "wake_id", "expected"}:
                return {"ok": False, "error": "invalid_request"}
            if (req["op"] != "project.note_if_settled" or type(req["version"]) is not int or req["version"] != 1
                    or req["session_id"] != self.session_dir.name or req["source"] != "athena:project"):
                return {"ok": False, "error": "invalid_request"}
            text = req["text"]
            if (not isinstance(text, str) or not text.strip() or text != text.strip()
                    or len(text.encode("utf-8")) > 8192
                    or re.search(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", text)):
                return {"ok": False, "error": "invalid_request"}
            key = req["wake_id"]
            if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{32}", key):
                return {"ok": False, "error": "invalid_request"}
            expected = req["expected"]
            if (not isinstance(expected, dict)
                    or set(expected) != {"binding", "generation", "event_seq", "admission_epoch", "expires_at"}):
                return {"ok": False, "error": "invalid_request"}
            binding = expected["binding"]
            if (not isinstance(binding, dict) or set(binding) != {"project_id", "ownership_revision"}
                    or not isinstance(binding["project_id"], str) or not binding["project_id"].strip()
                    or type(binding["ownership_revision"]) is not int or binding["ownership_revision"] <= 0):
                return {"ok": False, "error": "invalid_request"}
            if (not isinstance(expected["generation"], str) or not expected["generation"]
                    or type(expected["event_seq"]) is not int or expected["event_seq"] < 0
                    or type(expected["admission_epoch"]) is not int or expected["admission_epoch"] <= 0
                    or type(expected["expires_at"]) not in (int, float)
                    or not math.isfinite(expected["expires_at"])):
                return {"ok": False, "error": "invalid_request"}
        except (OSError, ValueError, TypeError, RecursionError):
            return {"ok": False, "error": "invalid_request"}

        with contract.lock:
            try:
                if not self._guarded_enabled() or not contract._ledger_healthy():
                    return {"ok": False, "error": "unavailable"}
                if expected["generation"] != self._generation():
                    return {"ok": False, "error": "stale_generation"}
                if time.time() >= expected["expires_at"]:
                    return {"ok": False, "error": "expired"}
                ui = contract.inspect()
                view = contract._snapshot(ui)
                epoch = contract._read_epoch()
                if contract.recovery is not None:
                    return {"ok": False, "error": "recovery_required"}
                if view["binding"] is None or view["binding"] != binding:
                    return {"ok": False, "error": "stale_binding"}
                if view["event_seq"] != expected["event_seq"]:
                    return {"ok": False, "error": "stale_event_seq"}
                if type(epoch) is not int or epoch <= 0 or expected["admission_epoch"] != epoch:
                    return {"ok": False, "error": "stale_admission_epoch"}
                if (view["state"] != "ready" or view["readiness"] != "idle"
                        or view["can_start_turn"] is not True
                        or view["last_turn_result"] != "completed"
                        or ui.get("last_turn_result") not in (None, "completed")
                        or view["busy"] is not False
                        or view["draft"] is not False or view["has_draft"] is not False
                        or view["pending"] != 0 or view["pending_count"] != 0
                        or view["outstanding_tools"] != 0
                        or view["active_turn"] is not None
                        or view["interrupt_requested"] is not False
                        or view["waiting_capacity"] is not False
                        or view.get("quota_paused", False) is not False
                        or view["unresolved_effects"] is not False):
                    return {"ok": False, "error": "unsettled"}
                if self._admission_check is not None and not self._admission_check(req):
                    return {"ok": False, "error": "refused"}
                directory = self.session_dir / ".state" / "wakes"
                receipt = _receipt(directory, key)
                if directory.is_symlink() or receipt.parent.is_symlink() or receipt.is_symlink():
                    return {"ok": False, "error": "unavailable"}
                if receipt.exists():
                    try:
                        saved = json.loads(receipt.read_text(encoding="utf-8"),
                                           object_pairs_hook=phonechat._unique_fields)
                        if isinstance(saved, dict) and saved.get("digest") != _digest("athena:project", text):
                            return {"ok": False, "error": "conflict"}
                    except (OSError, ValueError, RecursionError):
                        return {"ok": False, "error": "conflict"}
                    return {"ok": False, "error": "duplicate"}
                if any(directory.glob(f"{key}.*.json")):
                    return {"ok": False, "error": "duplicate"}
                if time.time() >= expected["expires_at"]:
                    return {"ok": False, "error": "expired"}
                # Commit ledger admission BEFORE making the note dispatchable or restart-recoverable.
                with contract.db:
                    contract._event("guarded_note_admitted", key)
                    contract._bump_epoch()
                self._on_wake({"source": "athena:project", "text": text, "wake_id": key})
                if not receipt.is_file() or receipt.is_symlink() or receipt.stat().st_size > 4096:
                    return {"ok": False, "error": "unavailable"}
                saved = json.loads(receipt.read_text(encoding="utf-8"),
                                   object_pairs_hook=phonechat._unique_fields)
                if (not isinstance(saved, dict) or saved.get("wake_id") != key
                        or saved.get("session_id") != self.session_dir.name
                        or saved.get("digest") != _digest("athena:project", text)
                        or saved.get("state") != "delivered"):
                    return {"ok": False, "error": "unavailable"}
                return {"ok": True, "status": "delivered", "wake_id": key, "session_id": self.session_dir.name}
            except Exception:  # noqa: BLE001
                return {"ok": False, "error": "unavailable"}

    def _lookup(self, key: str) -> str:
        # A missing receipt may be a lost history, so absence is never permission to replay.
        path = _receipt(self.session_dir / ".state" / "wakes", key)
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 4096:
                return "unknown"
            data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=phonechat._unique_fields)
            if (isinstance(data, dict) and data.get("wake_id") == key
                    and isinstance(data.get("digest"), str) and re.fullmatch(r"[0-9a-f]{64}", data["digest"])
                    and isinstance(data.get("delivered_at"), str)
                    and data.get("session_id") == self.session_dir.name
                    and data.get("state") in ("delivered", "claimed", "started", "failed", "completed")):
                return data["state"]
        except (OSError, ValueError, RecursionError):
            pass
        return "unknown"

    @staticmethod
    def _reply(conn: socket.socket, payload: dict[str, Any]) -> None:
        try:
            conn.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        except OSError:
            pass

    def close(self) -> None:
        with self._close_lock:
            if self._sock is None:  # Another terminal may already own the listener for this session.
                _unregister_live_server(self)
                return
            self._stop.set()
            self._closing.set()
            if self.chat:
                self.chat.close()
            try:
                try:
                    self._sock.close()
                except OSError:
                    pass
                if self._thread is not None:
                    self._thread.join(timeout=3.0)
                    self._thread = None
            finally:
                # A callback blocked past the join may have completed after the first sweep.
                if self.chat:
                    self.chat.close()
                self._unlink_owned()
                self._sock = None
                self._sock_stat = None
                self._bound_pid = None
                _unregister_live_server(self)
                if self.contract:
                    self.contract.revoke_admission()
                    self.contract.close()


def _rpc(session_dir: Path, payload: dict[str, Any], *, timeout: float = 5.0) -> dict[str, Any]:
    path = socket_path(session_dir)
    if not path.exists():
        raise WakeOffline(f"No live wake socket for session {Path(session_dir).name} ({path})")
    if not hasattr(socket, "AF_UNIX"):
        raise WakeUnavailable("Unix domain sockets are unavailable on this platform")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        try:
            sock.connect(str(path))
        except (FileNotFoundError, ConnectionRefusedError) as exc:
            raise WakeOffline(f"No listener for {session_dir.name}") from exc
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


def send_wake(session_dir: Path, text: str, *, source: str = "external", timeout: float = 5.0,
              wake_id: str | None = None) -> dict[str, Any]:
    payload = {"text": text, "source": source}
    if wake_id is not None:
        payload["wake_id"] = wake_id
    res = _rpc(session_dir, payload, timeout=timeout)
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
