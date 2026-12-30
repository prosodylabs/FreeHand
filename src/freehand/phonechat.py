"""Authenticated owner turns over the terminal wake socket. Sender labels never establish authority."""
from __future__ import annotations

import base64
import json
import os
import re
import socket
import stat
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from freehand.runtime.providers import image_mime
from freehand.session_contract import SessionContract

MAX_BYTES = 16 * 1024 + 256
MAX_IMAGE_BYTES = 1_200_000
# Base64 expansion plus up to four separately padded data URLs and the ordinary chat envelope.
MAX_IMAGE_FRAME = MAX_BYTES + 4 * (MAX_IMAGE_BYTES // 3) + 256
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


def hub_peer(conn: socket.socket) -> bool:
    peer = _peer(conn)
    return peer[0] > 0 and peer[1] == os.getuid() and _is_hub(peer)


def _images(urls: object) -> list[tuple[str, bytes]]:
    if not isinstance(urls, list) or not 1 <= len(urls) <= 4:
        raise ValueError
    result = []
    remaining = MAX_IMAGE_BYTES
    for url in urls:
        if not isinstance(url, str):
            raise ValueError
        prefix, _, payload = url.partition(',')
        if prefix not in ('data:image/png;base64', 'data:image/jpeg;base64'):
            raise ValueError
        data = base64.b64decode(payload, validate=True)
        remaining -= len(data)
        if (remaining < 0 or prefix != f'data:{image_mime(data)};base64'
                or base64.b64encode(data).decode('ascii') != payload):
            raise ValueError
        result.append((f'Phone image {len(result) + 1}', data))
    return result


class Reply:
    """A reconnectable read-only preview. A slow phone cannot block the terminal or its wake listener."""

    def __init__(self) -> None:
        self.changed = threading.Condition()
        self.text = ""
        self.closed = False

    def update(self, text: str) -> None:
        with self.changed:
            if not self.closed:
                self.text = text[:12000]
                self.changed.notify_all()

    def close(self) -> None:
        with self.changed:
            self.closed = True
            self.changed.notify_all()

    def attach(self, conn: socket.socket, header: dict) -> None:
        with self.changed:
            if self.closed:
                raise ValueError
        client = conn.dup()
        try:
            threading.Thread(target=self._write, args=(client, header), daemon=True).start()
        except RuntimeError:
            client.close()
            raise

    def _write(self, client: socket.socket, header: dict) -> None:
        def send(frame: dict) -> None:
            client.sendall((json.dumps(frame, ensure_ascii=False) + "\n").encode())

        previous = ""
        first = True
        deadline = time.monotonic() + 3600
        try:
            with client:
                client.settimeout(2)
                send(dict(header, ok=True))
                while time.monotonic() < deadline:
                    with self.changed:
                        self.changed.wait_for(lambda: self.closed or first or self.text != previous, 4)
                        current = self.text
                        initial = first
                        first = False
                        if self.closed and current == previous:
                            return
                    # A retry or a tool boundary replaces the provisional text, never the saved journal.
                    if current == previous:
                        if not initial:
                            send({})  # Heartbeat for the hub during a long model call.
                        continue
                    if not initial and not current.startswith(previous):
                        send({"reset": True})
                        previous = ""
                    start_at = 0 if initial else len(previous)
                    for i in range(start_at, len(current), 4096):
                        send({"delta": current[i:i + 4096]})
                    previous = current
        except (OSError, UnicodeError):
            pass  # The journal is the only recovery path; never restart the turn.
        finally:
            # A disconnected tab must not cancel the turn or the other subscribers.
            pass


class PhoneText(str):
    """Unchanged inbox text. The preview is terminal metadata, never part of the prompt."""

    reply: Reply
    images: list[tuple[str, bytes]]
    request_id: str


class OwnerChat:
    """The wake server serialises requests; only a verified local hub may use this operation."""

    def __init__(self, sid: str, on_chat: Callable[[PhoneText], str],
                 inspect: Callable[[], dict] | None = None,
                 on_guarded_note: Callable[[socket.socket, bytes], dict] | None = None) -> None:
        self.sid = sid
        self.on_chat = on_chat
        self.seen: set[str] = set()
        self.durable: set[str] = set()
        self.inspect = inspect
        self.contract: SessionContract | None = None
        self.replies: dict[str, Reply] = {}
        self._on_guarded_note = on_guarded_note
        self._closing = False
        self._registration_lock = threading.Lock()

    def receive(self, conn: socket.socket, raw: bytes) -> dict | None:
        if len(raw) > MAX_IMAGE_FRAME:
            raise ValueError
        req = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
        if not isinstance(req, dict) or (len(raw) > MAX_BYTES and "images" not in req):
            raise ValueError
        if req.get("op") == "project.note_if_settled":
            if self._on_guarded_note is None:
                raise ValueError
            return self._on_guarded_note(conn, raw)
        if req.get("version") == 2:
            if self.contract is None or req.get("session_id") != self.sid or not hub_peer(conn):
                raise ValueError
            return self.contract.receive(req)
        if req.get("op") in ("session.inspect", "wake.lookup"):
            fields = {"op", "session_id", "version"}
            if req["op"] == "wake.lookup":
                fields.add("requestId")
            if (self.inspect is None or set(req) != fields or req["session_id"] != self.sid
                    or type(req["version"]) is not int or req["version"] != 1 or not hub_peer(conn)):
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
        if req.get("op") == "reply":
            if (set(req) != {"op", "session_id", "requestId"} or req["session_id"] != self.sid
                    or not isinstance(req["requestId"], str) or not hub_peer(conn)):
                raise ValueError
            reply = self.replies.get(req["requestId"])
            if reply is None:
                raise ValueError
            reply.attach(conn, req)
            return None
        # No 'text' field: old receivers must reject a direct turn, not dispatch it as a generic wake.
        if (req.keys() - {"images"} != {"op", "session_id", "requestId", "message"} or req["op"] != "chat"
                or req["session_id"] != self.sid):
            raise ValueError
        key, text = req["requestId"], req["message"]
        if self._closing or not hub_peer(conn):
            raise ValueError
        if (not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key)
                or key in self.seen or key in self.durable):
            raise ValueError
        if (not isinstance(text, str) or not text.strip() or len(text.encode()) > 8192
                or text.lstrip().startswith(("/", "!")) or re.search(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", text)):
            raise ValueError
        message = PhoneText(text)
        message.images = _images(req["images"]) if "images" in req else []
        message.request_id = key
        message.reply = Reply()
        if len(self.replies) >= 32 and not any(reply.closed for reply in self.replies.values()):
            return {"ok": False, "error": "chat replies at capacity"}
        if self._closing:
            message.reply.close()
            raise ValueError
        try:
            # The application callback is intentionally outside the registration lock.
            status = self.on_chat(message)
        except BaseException:
            message.reply.close()
            raise
        if status in ("full", "storage"):
            message.reply.close()
            return {"ok": False, "error": "chat queue full" if status == "full" else "chat could not be preserved"}
        with self._registration_lock:
            if self._closing:
                message.reply.close()
                raise ValueError
            self.seen.add(key)
            self.replies[key] = message.reply
        while len(self.replies) > 32:
            oldest = next((request_id for request_id, reply in self.replies.items() if reply.closed), None)
            if oldest is None:
                self.replies.pop(key, None)
                message.reply.close()
                return {"ok": False, "error": "chat replies at capacity"}
            del self.replies[oldest]
        return {"ok": True, "session_id": self.sid, "requestId": key, "status": status}

    def close(self) -> None:
        with self._registration_lock:
            self._closing = True
            replies = list(self.replies.values())
        for reply in replies:
            reply.close()
