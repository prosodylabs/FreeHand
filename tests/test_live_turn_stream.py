"""Focused offline regressions for reconnectable replies and atomic live-turn state."""
from __future__ import annotations

import collections
import json
import queue
import socket
import stat
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from freehand.live_turn import LiveTurn, SCHEMA
from freehand.phonechat import Reply
pytest_plugins = ["test_phonechat"]


pytestmark = pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peers")




def rpc(path: Path, request: dict) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(2)
        client.connect(str(path))
        client.sendall(json.dumps(request).encode() + b"\n")
        return json.loads(client.recv(65536))


def next_frame(stream):
    while True:
        frame = json.loads(stream.readline())
        if frame:
            return frame


def attach(path: Path, request: dict):
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.settimeout(2)
    conn.connect(str(path))
    conn.sendall(json.dumps(request).encode() + b"\n")
    stream = conn.makefile("rb")
    assert json.loads(stream.readline()) == {**request, "ok": True}
    return conn, stream


def test_queued_followup_keeps_active_reply_open_and_attachable(terminal, hub):
    app = terminal
    app._listen_for_wakes()
    app.busy = True
    first = {"op": "chat", "session_id": "one", "requestId": "a" * 32, "message": "first"}
    second = {"op": "chat", "session_id": "one", "requestId": "b" * 32, "message": "follow up"}
    assert rpc(app.dir / "wake.sock", first)["status"] == "queued"
    active = app._chat_pending[0]
    assert rpc(app.dir / "wake.sock", second)["status"] == "queued"
    assert not active.reply.closed
    request = {"op": "reply", "session_id": "one", "requestId": first["requestId"]}
    conn, stream = attach(app.dir / "wake.sock", request)
    try:
        active.reply.update("still streaming")
        assert next_frame(stream) == {"delta": "still streaming"}
        assert app._wake_server.chat.replies[first["requestId"]] is active.reply
    finally:
        conn.close()
        app._close_listeners()


def test_reconnect_and_two_concurrent_subscribers_have_independent_cursors(terminal, hub):
    app = terminal
    app._listen_for_wakes()
    request = {"op": "chat", "session_id": "one", "requestId": "c" * 32, "message": "go"}
    assert rpc(app.dir / "wake.sock", request)["ok"]
    reply = app._chat_pending[0].reply
    reply.update("Hello")
    attach_request = {"op": "reply", "session_id": "one", "requestId": request["requestId"]}
    first = attach(app.dir / "wake.sock", attach_request)
    second = attach(app.dir / "wake.sock", attach_request)
    try:
        assert next_frame(first[1]) == {"delta": "Hello"}
        assert next_frame(second[1]) == {"delta": "Hello"}
        first[0].close()  # disconnecting one tab does not close the reply or the other tab
        reply.update("Hello world")
        assert next_frame(second[1]) == {"delta": " world"}
        third = attach(app.dir / "wake.sock", attach_request)
        try:
            assert next_frame(third[1]) == {"delta": "Hello world"}
        finally:
            third[0].close()
    finally:
        first[0].close()
        second[0].close()
        app._close_listeners()


def test_reply_does_not_close_after_120_seconds(monkeypatch):
    reply = Reply()
    now = [0.0]
    monkeypatch.setattr("freehand.phonechat.time.monotonic", lambda: now[0])
    left, right = socket.socketpair()
    try:
        reply.attach(left, {"op": "reply", "requestId": "d" * 32})
        right.settimeout(0.2)
        assert right.recv(4096)
        now[0] = 121  # the generous safety guard is 3600 seconds, not the old 120-second cutoff
        reply.update("after simulated 120s")
        right.settimeout(2)
        frames = right.makefile("rb")
        assert next_frame(frames) == {"delta": "after simulated 120s"}
        assert not reply.closed
    finally:
        left.close()
        right.close()
        reply.close()


def test_live_state_is_private_atomic_bounded_redacted_and_cleared(tmp_path):
    clock = [1000.0]
    publisher = LiveTurn(tmp_path, clock=lambda: clock[0])
    publisher.start("e" * 32)
    for index in range(10):
        publisher.progress(f"progress {index} " + "x" * 300)
    publisher.text("A" * 30000 + " token=supersecret")
    publisher.tool("one", {"title": "Read private", "tool_kind": "read", "status": "in_progress",
                           "command": "echo supersecret", "output": "raw output", "paths": ["/private"]})
    publisher.tool("two", {"title": "Run checks", "tool_kind": "execute", "status": "completed",
                           "command": "pytest -q", "output": "private output"})
    active = json.loads(publisher.path.read_text())
    assert active["active"] is True and active["request_id"] == "e" * 32
    assert len(active["progress"]) == 6 and all(len(item) <= 240 for item in active["progress"])
    assert len(active["text"]) <= 24000 and "supersecret" not in active["text"]
    assert set(active) == {"schema", "session_id", "seq", "active", "started_at", "updated_at", "request_id",
                           "progress", "text", "tool_summary", "active_tool"}
    assert set(active["active_tool"]) == {"title", "kind", "elapsed_s"}
    encoded = json.dumps(active)
    assert "raw output" not in encoded and "/private" not in encoded and "pytest -q" not in encoded
    replaced = []
    original_replace = __import__("os").replace
    def record_replace(source, destination):
        replaced.append((source, destination))
        return original_replace(source, destination)
    from unittest.mock import patch
    with patch("freehand.runtime.live_turn.os.replace", record_replace):
        publisher.tool("one", {"title": "Read private", "tool_kind": "read", "status": "completed"})
    assert replaced and replaced[-1][1] == publisher.path
    publisher.finish()
    path = publisher.path
    info = path.lstat()
    assert stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
    data = json.loads(path.read_text())
    assert data["schema"] == SCHEMA and data["active"] is False and data["active_tool"] is None
    assert data["progress"] == [] and data["text"] == "" and data["tool_summary"] == ""
    assert data["seq"] >= 3
    assert not list(path.parent.glob(".live.*.tmp"))
    before = data["seq"]
    publisher.start()
    assert json.loads(path.read_text())["seq"] > before
    publisher.finish()


def test_live_state_rate_limit_and_monotonic_sequence(tmp_path):
    publisher = LiveTurn(tmp_path)
    publisher.start()
    first = json.loads(publisher.path.read_text())["seq"]
    publisher.text("one")
    publisher.text("two")
    publisher.text("three")
    assert json.loads(publisher.path.read_text())["seq"] == first
    time.sleep(0.3)
    publisher._flush()
    assert json.loads(publisher.path.read_text())["seq"] > first
    publisher.finish()


def test_live_state_refuses_symlink_without_replacing_target(tmp_path):
    target = tmp_path / "target.json"
    target.write_text("keep")
    (tmp_path / ".state").mkdir()
    (tmp_path / ".state" / "live.json").symlink_to(target)
    publisher = LiveTurn(tmp_path)
    publisher.start()
    assert target.read_text() == "keep"
    assert (tmp_path / ".state" / "live.json").is_symlink()


def test_agy_tool_updates_populate_safe_live_metadata(tmp_path):
    from freehand.runtime import agent as runtime_agent
    agent = runtime_agent.Agent(tmp_path)
    agent.observe("model_call", turn=1)
    agent.live_turn.tool("call-1", {"title": "Read notes", "tool_kind": "read", "status": "in_progress",
                                    "command": "echo supersecret", "output": "raw private output",
                                    "paths": ["/private/notes"]})
    data = json.loads(agent.live_turn.path.read_text())
    assert data["active_tool"]["title"] == "Read notes"
    assert data["active_tool"]["kind"] == "read"
    assert set(data["active_tool"]) == {"title", "kind", "elapsed_s"}
    encoded = json.dumps(data)
    assert "supersecret" not in encoded and "raw private output" not in encoded and "/private" not in encoded
    from freehand.runtime import neon_acp
    neon_acp._publish_live_tool(agent, "call-1", {
        "title": "Read notes", "tool_kind": "read", "status": "completed",
        "command": "echo supersecret", "output": "raw private output", "paths": ["/private/notes"],
    })
    data = json.loads(agent.live_turn.path.read_text())
    assert data["active_tool"] is None and data["tool_summary"] == "Read 1 file"
    agent.finish_live_turn()
    assert json.loads(agent.live_turn.path.read_text())["active"] is False


def test_acp_prompt_publishes_tool_metadata_and_journals_once(tmp_path, monkeypatch):
    from freehand.runtime import agent as runtime_agent, neon_acp

    agent = runtime_agent.Agent(tmp_path)
    agent.cfg.update(stream_idle_timeout_ms=1000, acp_active_wait_max_s=0)
    agent.observe("model_call", turn=1)
    client = neon_acp.Client.__new__(neon_acp.Client)
    client.identity = neon_acp.WorkerKey(str(tmp_path), None, str(tmp_path), None, False, True, "")
    client.session = "conversation-test"
    client.model = "model"
    client.mode = ""
    client.capabilities = {}
    client.sequence = 0
    client.inbox = queue.Queue()
    client.stderr_tail = collections.deque(maxlen=30)
    client.proc = Mock(pid=999999)
    client._stderr_thread = Mock()
    client._send = Mock()

    messages = [
        {"method": "session/update", "params": {"sessionId": client.session, "update": {
            "sessionUpdate": "tool_call", "toolCallId": "call-1", "kind": "read", "title": "Read notes",
            "status": "in_progress", "rawInput": {"CommandLine": "supersecret", "Path": "/private/notes"}}}},
        {"method": "session/update", "params": {"sessionId": client.session, "update": {
            "sessionUpdate": "tool_call_update", "toolCallId": "call-1", "status": "completed",
            "content": [{"type": "content", "content": {"type": "text", "text": "raw private output"}}]}}},
        {"method": "session/update", "params": {"sessionId": client.session, "update": {
            "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "done"}}}},
        {"id": 1, "result": {"stopReason": "end_turn"}},
    ]
    for message in messages:
        client.inbox.put(message)
    client.inbox.put(None)
    monkeypatch.setattr(neon_acp, "_ChildProgress", lambda *args, **kwargs: Mock(
        has_running_child=lambda: False, steps={}, active_wait=lambda *args, **kwargs: (0, None)))
    result = client.prompt(agent, [{"type": "text", "text": "test"}])
    assert result["response"] == "done"
    time.sleep(0.3)  # assistant text deltas are coalesced at four writes per second
    data = json.loads(agent.live_turn.path.read_text())
    assert data["text"] == "done" and data["active_tool"] is None
    assert data["tool_summary"] == "Read 1 file"
    journal = [json.loads(line) for line in (tmp_path / "log" / "journal.jsonl").read_text().splitlines()]
    tools = [entry for entry in journal if entry["kind"] == "agy_tool"]
    assert len(tools) == 1 and tools[0]["id"] == "call-1" and tools[0]["status"] == "completed"
    assert "raw private output" not in json.dumps(tools)
    agent.finish_live_turn()
