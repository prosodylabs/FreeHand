"""Authenticated owner turns over the terminal wake socket. Sender labels never establish authority."""
from __future__ import annotations

import json
import os
import re
import socket
import stat
import struct
import sys
from pathlib import Path
from typing import Callable

from freehand.session_contract import SessionContract

MAX_BYTES = 16 * 1024 + 256
_CREDENTIALS = struct.Struct("iII")


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate field")
    return fields


def _peer(sock: socket.socket) -> tuple[int, int]:
    pid, uid, _ = _CREDENTIALS.unpack(sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, _CREDENTIALS.size))
    return pid, uid


def _hub_dir() -> Path:
    state = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    return state / "agents/mobile"


def enabled() -> bool:
    if sys.platform != "linux" or not hasattr(socket, "SO_PEERCRED"):
        return False
    if "FREEHAND_PHONE_CHAT" in os.environ:
        return os.environ["FREEHAND_PHONE_CHAT"] == "1"
    # Explicit local opt-in for future terminals. Do not take settings from a project checkout.
    path = _hub_dir() / "allow-chat"
    try:
        info = path.lstat()
        return (stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o600
                and path.resolve(strict=True) == path)
    except (OSError, RuntimeError):
        return False


def _is_hub(peer: tuple[int, int]) -> bool:
    path = _hub_dir() / "hub.sock"
    info = path.lstat()
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid() or path.resolve(strict=True) != path:
        return False
    # Check the live listener on every delivery. Never send it data or trust a cached PID.
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        probe.connect(str(path))
        return _peer(probe) == peer and os.path.samestat(info, path.lstat())


class OwnerChat:
    """The wake server serialises requests; only a verified local hub may use this operation."""

    def __init__(self, sid: str, on_chat: Callable[[str], str],
                 inspect: Callable[[], dict] | None = None) -> None:
        self.sid = sid
        self.on_chat = on_chat
        self.seen: set[str] = set()
        self.inspect = inspect
        self.contract: SessionContract | None = None

    def receive(self, conn: socket.socket, raw: bytes) -> dict:
        if len(raw) > MAX_BYTES:
            raise ValueError
        req = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
        peer = _peer(conn)
        if peer[0] <= 0 or peer[1] != os.getuid():
            raise ValueError
        if req.get("version") == 2:
            if self.contract is None or req.get("session_id") != self.sid or not _is_hub(peer):
                raise ValueError
            return self.contract.receive(req)
        if req.get("op") in ("session.inspect", "wake.lookup"):
            fields = {"op", "session_id", "version"}
            if req["op"] == "wake.lookup":
                fields.add("requestId")
            if (self.inspect is None or set(req) != fields or req["session_id"] != self.sid
                    or type(req["version"]) is not int or req["version"] != 1 or not _is_hub(peer)):
                raise ValueError
            # Verify the terminal still owns this session, including for a receipt read.
            snapshot = self.inspect()
            if req["op"] == "session.inspect":
                fields = {k: snapshot[k] for k in ("busy", "draft", "pending", "readiness")}
                return dict(req, ok=True, capabilities=["session.inspect", "wake.lookup"], **fields)
            key = req["requestId"]
            if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key):
                raise ValueError
            return dict(req, ok=True)
        # No 'text' field: old receivers must reject a direct turn, not dispatch it as a generic wake.
        if (set(req) != {"op", "session_id", "requestId", "message"} or req["op"] != "chat"
                or req["session_id"] != self.sid):
            raise ValueError
        key, text = req["requestId"], req["message"]
        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key) or key in self.seen:
            raise ValueError
        if (not isinstance(text, str) or not text.strip() or len(text.encode()) > 8192
                or text.lstrip().startswith(("/", "!")) or re.search(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", text)):
            raise ValueError
        if not _is_hub(peer):
            raise ValueError
        self.seen.add(key)
        status = self.on_chat(text)
        return {"ok": True, "session_id": self.sid, "requestId": key, "status": status}
