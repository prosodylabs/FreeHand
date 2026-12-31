"""Focused offline regressions for reconnectable replies and atomic live-turn state."""
from __future__ import annotations

import collections
import json
import os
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
        stream.close()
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
        first[1].close()
        first[0].close()  # disconnecting one tab does not close the reply or the other tab
        reply.update("Hello world")
        assert next_frame(second[1]) == {"delta": " world"}
        third = attach(app.dir / "wake.sock", attach_request)
        try:
            assert next_frame(third[1]) == {"delta": "Hello world"}
        finally:
            third[1].close()
            third[0].close()
    finally:
        first[1].close()
        first[0].close()
        second[1].close()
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
        if "frames" in locals():
            frames.close()
        left.close()
        right.close()
        reply.close()


def test_live_state_is_private_atomic_bounded_redacted_and_cleared(tmp_path):
    clock = [1000.0]
    publisher = LiveTurn(tmp_path, clock=lambda: clock[0])
    publisher.start("e" * 32)
    for index in range(10):
        publisher.progress(f"Progress step {index}.", complete=True)
    publisher.text("A" * 30000 + " token=supersecret")
    publisher.tool("one", {"title": "Read private", "tool_kind": "read", "status": "in_progress",
                           "command": "echo supersecret", "output": "raw output", "paths": ["/private"]})
    publisher.tool("two", {"title": "Run checks", "tool_kind": "execute", "status": "completed",
                           "command": "pytest -q", "output": "private output"})
    active = json.loads(publisher.path.read_text())
    assert active["active"] is True and active["request_id"] == "e" * 32
    assert len(active["progress"]) == 6 and all(len(item) <= 240 for item in active["progress"])
    assert len(active["text"]) <= 24000 and "supersecret" not in active["text"]
    publisher.text("A" * 23970 + " token=supersecret")
    publisher._flush()
    active = json.loads(publisher.path.read_text())
    assert "supersecret" not in active["text"] and "[redacted]" in active["text"]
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
    assert data["active_tool"]["title"] == "Reading file"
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
    assert len(tools) == 1 and tools[0]["status"] == "completed"
    assert len(tools[0]["id"]) == 32 and tools[0]["id"] != "call-1"
    assert "raw private output" not in json.dumps(tools)
    agent.finish_live_turn()


def test_live_sequence_refreshes_across_open_publishers(tmp_path):
    publishers = [LiveTurn(tmp_path) for _ in range(3)]
    pairs = []
    for publisher, request in zip(publishers * 2, ("A", "B", "A", "C")):
        publisher.start(request)
        started = json.loads(publisher.path.read_text())["seq"]
        publisher.finish()
        ended = json.loads(publisher.path.read_text())["seq"]
        pairs.append((started, ended))
    assert pairs == [(1, 2), (3, 4), (5, 6), (7, 8)]
    assert all(start < end for start, end in pairs)


def test_live_failed_final_replace_is_bounded_and_closes_temp(tmp_path, monkeypatch):
    publisher = LiveTurn(tmp_path)
    publisher.start("one")
    publisher.finish()
    monkeypatch.setattr("freehand.runtime.live_turn.os.replace", Mock(side_effect=OSError("replace failed")))
    publisher.start("two")
    publisher.finish()
    assert publisher.last_error is not None
    assert not list((tmp_path / ".state").glob(".live.*.tmp"))


def test_live_non_finite_and_surrogate_values_are_safe(tmp_path):
    publisher = LiveTurn(tmp_path, clock=lambda: float("nan"))
    publisher.start("request")
    publisher.text("bad\ud800text")
    publisher.progress("bad\ud800progress.", complete=True)
    publisher.tool("one", {"tool_kind": "patch", "status": "completed"}, started=float("inf"))
    data = json.loads(publisher.path.read_text())
    assert data["started_at"] == 0 and data["updated_at"] == 0
    assert "\ud800" not in publisher.path.read_text()
    publisher.finish()


def test_live_output_churn_does_not_fsync_for_identical_projection(tmp_path, monkeypatch):
    publisher = LiveTurn(tmp_path, clock=lambda: 1000.0)
    publisher.start("request")
    fsyncs = []
    real_fsync = __import__("os").fsync
    def count(fd):
        fsyncs.append(fd)
        return real_fsync(fd)
    monkeypatch.setattr("freehand.runtime.live_turn.os.fsync", count)
    for index in range(100):
        publisher._tools["one"] = {"title": "Reading file", "tool_kind": "read", "status": "in_progress"}
        publisher._write_locked()
    assert len(fsyncs) <= 2
    publisher.finish()


def test_live_progress_assembles_sentences_without_raw_fragments(tmp_path):
    publisher = LiveTurn(tmp_path)
    publisher.start("request")
    for chunk in ("The tests", " passed. ", "All checks", " succeeded."):
        publisher.progress(chunk)
    publisher._flush()
    data = json.loads(publisher.path.read_text())
    assert data["progress"] == ["The tests passed.", "All checks succeeded."]
    publisher.finish()


def _acp_client(tmp_path, messages):
    from freehand.runtime import neon_acp

    client = neon_acp.Client.__new__(neon_acp.Client)
    client.identity = neon_acp.WorkerKey(str(tmp_path), None, str(tmp_path), None, False, True, "")
    client.session = "cid"
    client.sequence = 0
    client.inbox = queue.Queue()
    client.stderr_tail = collections.deque(maxlen=30)
    client.proc = Mock(pid=999999)
    client._stderr_thread = Mock()
    client._send = Mock()
    for message in messages:
        client.inbox.put(message)
    client.inbox.put(None)
    return client


def _acp_update(update_kind, **fields):
    return {"method": "session/update", "params": {"sessionId": "cid", "update": {
        "sessionUpdate": update_kind, **fields}}}


def _stub_child(monkeypatch, neon_acp):
    monkeypatch.setattr(neon_acp, "_ChildProgress", lambda *args, **kwargs: Mock(
        has_running_child=lambda: False, steps={}, active_wait=lambda *args, **kwargs: (0, None)))


def test_acp_journal_failure_is_non_replayable_and_retryable(tmp_path, monkeypatch):
    from freehand.runtime import agent as runtime_agent, neon_acp

    agent = runtime_agent.Agent(tmp_path)
    agent.cfg.update(stream_idle_timeout_ms=1000, acp_active_wait_max_s=0)
    agent.observe("model_call", turn=1)
    messages = [
        _acp_update("tool_call", toolCallId="call-1", kind="read", title="Read notes", status="in_progress"),
        _acp_update("tool_call_update", toolCallId="call-1", status="completed"),
        {"id": 1, "result": {"stopReason": "end_turn"}},
    ]
    client = _acp_client(tmp_path, messages)
    _stub_child(monkeypatch, neon_acp)
    original = agent.journal
    calls = []
    def flaky(kind, **fields):
        if kind == "agy_tool" and not calls:
            calls.append(fields)
            raise OSError("journal full")
        return original(kind, **fields)
    monkeypatch.setattr(agent, "journal", flaky)
    with pytest.raises(neon_acp.ProtocolError) as caught:
        client.prompt(agent, [{"type": "text", "text": "test"}])
    assert caught.value.mutated and caught.value.conversation_id == "cid"
    assert calls
    assert any(call.kwargs.get("method") == "session/cancel" for call in client._send.call_args_list)
    monkeypatch.undo()
    # Replay the same logical call, as subscription replay does, rather than starting a new prompt identity.
    tool = dict(caught.value.tools[0])
    from freehand.runtime import subscriptions
    subscriptions._record_agy_tools(agent, [tool])
    subscriptions._record_agy_tools(agent, [dict(tool, title="Revised title", output="new output")])
    rows = [json.loads(line) for line in (tmp_path / "log/journal.jsonl").read_text().splitlines()]
    assert len([row for row in rows if row["kind"] == "agy_tool"]) == 1


def test_acp_lone_surrogate_progress_cannot_replay_prompt(tmp_path, monkeypatch):
    from freehand.runtime import agent as runtime_agent, neon_acp

    agent = runtime_agent.Agent(tmp_path)
    agent.cfg.update(stream_idle_timeout_ms=1000, acp_active_wait_max_s=0)
    agent.observe("model_call", turn=1)
    messages = [
        _acp_update("agent_thought_chunk", content={"type": "text", "text": "bad\ud800progress"}),
        _acp_update("tool_call", toolCallId="call-1", kind="read", title="Read notes", status="completed"),
        {"id": 1, "result": {"stopReason": "end_turn"}},
    ]
    client = _acp_client(tmp_path, messages)
    _stub_child(monkeypatch, neon_acp)
    result = client.prompt(agent, [{"type": "text", "text": "test"}])
    assert result["response"] == ""
    assert client._send.call_count == 1


def test_acp_disconnect_and_failed_flush_preserves_protocol_error_and_cancel(tmp_path, monkeypatch):
    from freehand.runtime import agent as runtime_agent, neon_acp

    agent = runtime_agent.Agent(tmp_path)
    agent.cfg.update(stream_idle_timeout_ms=1000, acp_active_wait_max_s=0)
    agent.observe("model_call", turn=1)
    client = _acp_client(tmp_path, [None])
    _stub_child(monkeypatch, neon_acp)
    monkeypatch.setattr(agent, "journal", Mock(side_effect=OSError("flush failed")))
    sent = []
    def send(**message):
        sent.append(message)
        if message.get("method") == "session/cancel":
            raise OSError("cancel flush failed")
    monkeypatch.setattr(client, "_send", send)
    with pytest.raises(neon_acp.ProtocolError) as caught:
        client.prompt(agent, [{"type": "text", "text": "test"}])
    assert caught.value.disconnected
    assert caught.value.conversation_id == "cid"
    assert any(message.get("method") == "session/cancel" for message in sent)


def _utf16(value):
    return len(value.encode("utf-16-le")) // 2


def test_live_unicode_and_encoded_json_budgets(tmp_path):
    publisher = LiveTurn(tmp_path)
    publisher.start("request")
    publisher.text("🦉" * 12500)
    publisher._flush()
    raw = publisher.path.read_bytes()
    data = json.loads(raw)
    assert len(raw) <= 65536
    assert _utf16(data["text"]) == 24000
    assert data["text"] == "🦉" * 12000
    publisher.text("界" * 24000)
    publisher._flush()
    raw = publisher.path.read_bytes()
    data = json.loads(raw)
    assert len(raw) <= 65536
    assert _utf16(data["text"]) <= 24000
    assert data["text"]
    publisher.progress("🦉" * 125 + ".", complete=True)
    publisher._flush()
    data = json.loads(publisher.path.read_bytes())
    assert len(raw) <= 65536
    assert all(_utf16(item) <= 240 for item in data["progress"])
    assert data["progress"] == []
    publisher.finish()


def test_live_progress_preserves_chunks_filenames_decimals_and_whole_units(tmp_path):
    publisher = LiveTurn(tmp_path)
    publisher.start("request")
    for chunk in ("Check", "ing the re", "sults. Read config", ".json then run tests. Reviewing 3", ".14 seconds."):
        publisher.progress(chunk)
    publisher._flush()
    data = json.loads(publisher.path.read_bytes())
    assert data["progress"] == ["Checking the results.", "Read config.json then run tests.",
                                "Reviewing 3.14 seconds."]
    publisher.progress("x" * 250 + ".", complete=True)
    publisher._flush()
    assert json.loads(publisher.path.read_bytes())["progress"] == data["progress"]
    publisher.finish()


@pytest.mark.parametrize("text, expected", [
    ("I finished step 1. 2 files changed.", ["I finished step 1.", "2 files changed."]),
    ("x" * 241 + "1. 2 tests passed.", ["2 tests passed."]),
    ("Reviewing 3.14 seconds.", ["Reviewing 3.14 seconds."]),
])
def test_live_progress_digit_boundaries_are_chunk_independent(tmp_path, text, expected):
    split = text.index(". ") + 2 if ". " in text else text.rindex(" ") + 1
    for chunks in ((text,), (text[:split], text[split:]), tuple(text)):
        publisher = LiveTurn(tmp_path)
        publisher.start("request")
        for chunk in chunks:
            publisher.progress(chunk)
        publisher._flush()
        assert json.loads(publisher.path.read_text())["progress"] == expected
        publisher.finish()


@pytest.mark.parametrize("separator", ["  ", "\n\n"])
@pytest.mark.parametrize("units,expected", [(239, True), (240, True), (241, False)])
def test_live_progress_separator_whitespace_is_not_part_of_next_sentence_budget(
        tmp_path, separator, units, expected):
    first = "I finished step 1."
    second = "2 " + "x" * (units - 3) + "."
    assert len(second.encode("utf-16-le")) // 2 == units
    text = first + separator + second
    split = len(first) + 1
    for chunks in ((text,), (text[:split], text[split:]), tuple(text)):
        publisher = LiveTurn(tmp_path)
        publisher.start("request")
        for chunk in chunks:
            publisher.progress(chunk)
        publisher._flush()
        progress = json.loads(publisher.path.read_text())["progress"]
        assert progress == ([first, second] if expected else [first])
        publisher.finish()


def test_live_progress_holds_chunk_periods_and_discards_overflow_units(tmp_path):
    publisher = LiveTurn(tmp_path)
    publisher.start("request")
    for chunks, expected in (
            (tuple("Read config.json then run tests."), ["Read config.json then run tests."]),
            (("Reviewing 3.", "14 seconds."), ["Reviewing 3.14 seconds."])):
        for chunk in chunks:
            publisher.progress(chunk)
        publisher._flush()
        assert json.loads(publisher.path.read_bytes())["progress"] == expected
        publisher.finish()
        publisher = LiveTurn(tmp_path)
        publisher.start("request")
    publisher.progress("x" * 241)
    publisher.progress("yyyyyyyy.")
    publisher._flush()
    assert json.loads(publisher.path.read_bytes())["progress"] == []
    publisher.progress("🦉" * 121)
    publisher.progress("🦉" * 4 + ".")
    publisher._flush()
    assert json.loads(publisher.path.read_bytes())["progress"] == []
    publisher.progress("One. Two. Three.")
    publisher._flush()
    assert json.loads(publisher.path.read_bytes())["progress"] == ["One.", "Two.", "Three."]
    publisher.finish()
    publisher = LiveTurn(tmp_path)
    publisher.start("request")
    publisher.progress("Not done yet")
    publisher.progress_part_end()
    publisher.progress("Next task done.")
    publisher._flush()
    assert json.loads(publisher.path.read_bytes())["progress"] == ["Next task done."]
    publisher.finish()


def test_live_failed_initial_publication_cannot_steal_new_owner(tmp_path, monkeypatch):
    original_replace = __import__("os").replace
    for variant in ("text", "tool", "switch", "flush"):
        root = tmp_path / variant
        first, second = LiveTurn(root), LiveTurn(root)
        calls = [0]
        def fail_first(source, destination):
            calls[0] += 1
            if calls[0] == 1:
                raise OSError("A initial write failed")
            return original_replace(source, destination)
        monkeypatch.setattr("freehand.runtime.live_turn.os.replace", fail_first)
        first.start("A")
        assert first.last_error is not None and not first.path.exists()
        monkeypatch.setattr("freehand.runtime.live_turn.os.replace", original_replace)
        second.start("B")
        before = json.loads(first.path.read_bytes())
        if variant == "text":
            first.text("came late", force=True)
        elif variant == "tool":
            first.tool("late", {"tool_kind": "read", "status": "in_progress"})
        elif variant == "switch":
            first.switch_request("late", "came late")
        else:
            first._dirty = True
            first._flush()
        assert first._stale
        assert json.loads(first.path.read_bytes()) == before
        first.finish()
        assert not first._active
        assert json.loads(first.path.read_bytes()) == before
        second.finish()
        first.start("C")
        current = json.loads(first.path.read_bytes())
        assert current["request_id"] == "C" and current["text"] == ""
        first.finish()


def test_live_encoded_size_trimming_uses_binary_search(tmp_path, monkeypatch):
    import freehand.runtime.live_turn as runtime_live
    original = runtime_live.LiveTurn.__dict__["_encode_payload"].__func__
    for label, text in (("CJK", "界" * 24000), ("controls", "\x01" * 24000)):
        monkeypatch.setattr(runtime_live.LiveTurn, "_encode_payload", staticmethod(original), raising=True)
        publisher = LiveTurn(tmp_path / label)
        publisher.start("request")
        monkeypatch.setattr(runtime_live.LiveTurn, "_encode_payload", staticmethod(original))
        calls = [0]
        def counted(data):
            calls[0] += 1
            return original(data)
        monkeypatch.setattr(runtime_live.LiveTurn, "_encode_payload", staticmethod(counted))
        publisher.text(text, force=True)
        assert publisher.path.stat().st_size <= 65536
        assert calls[0] < 50, (label, calls[0])
        data = json.loads(publisher.path.read_bytes())
        assert data["text"]
        publisher.finish()


def test_live_owner_sequence_and_clock_are_fail_closed(tmp_path):
    with pytest.raises(ValueError):
        LiveTurn(tmp_path, session_id="wrong")
    publisher = LiveTurn(tmp_path)
    assert publisher.session_id == tmp_path.resolve().name
    (tmp_path / ".state").mkdir()
    (tmp_path / ".state/live.seq").write_text(str(9007199254740991))
    exhausted = LiveTurn(tmp_path)
    exhausted.start()
    assert isinstance(exhausted.last_error, OverflowError)
    assert not (tmp_path / ".state/live.json").exists()
    clock = [100.0, 99.0, float("nan")]
    timed = LiveTurn(tmp_path.parent / "timed", clock=lambda: clock.pop(0))
    timed.start()
    timed.text("one", force=True)
    data = json.loads(timed.path.read_bytes())
    assert data["updated_at"] >= data["started_at"]
    timed.finish()


def test_live_successful_retry_and_failed_initial_write_do_not_overwrite_newer_turn(tmp_path, monkeypatch):
    publisher = LiveTurn(tmp_path)
    publisher.start("A")
    original = __import__("os").replace
    calls = [0]
    def transient(source, destination):
        calls[0] += 1
        if calls[0] == 1:
            raise OSError("first replace failed")
        return original(source, destination)
    monkeypatch.setattr("freehand.runtime.live_turn.os.replace", transient)
    publisher.finish()
    assert publisher.last_error is None
    assert publisher._seq == publisher._last_published_seq
    assert not publisher._dirty
    assert json.loads(publisher.path.read_bytes())["active"] is False


def test_live_failed_initial_write_cannot_overwrite_newer_publisher(tmp_path, monkeypatch):
    first = LiveTurn(tmp_path)
    second = LiveTurn(tmp_path)
    original = __import__("os").replace
    calls = [0]
    def fail_first(source, destination):
        calls[0] += 1
        if calls[0] == 1:
            raise OSError("A initial write failed")
        return original(source, destination)
    monkeypatch.setattr("freehand.runtime.live_turn.os.replace", fail_first)
    first.start("A")
    assert first.last_error is not None and not first.path.exists()
    second.start("B")
    assert json.loads(first.path.read_bytes())["request_id"] == "B"
    first.finish()
    assert json.loads(first.path.read_bytes())["request_id"] == "B"
    assert json.loads(first.path.read_bytes())["active"] is True
    second.finish()


def test_acp_post_dispatch_keyerror_preserves_evidence_and_never_fresh_fallback(tmp_path, monkeypatch):
    from freehand.runtime import neon_acp, subscriptions
    from test_subscriptions import routed

    owner = routed(tmp_path, monkeypatch, "neon", agy_transport="acp", agy_homes=[str(tmp_path)],
                   reasoning_effort="xhigh", mid_turn_steering=True, openrouter_credits=False)
    owner.take_acp_chat = Mock(side_effect=KeyError("chat missing"))
    client = _acp_client(tmp_path, [
        _acp_update("tool_call", toolCallId="edit-1", kind="edit", title="Edit", status="completed",
                    content=[{"type": "diff", "path": "a.py", "oldText": "a", "newText": "b"}]),
        _acp_update("agent_message_chunk", content={"type": "text", "text": "partial"}),
        {"id": 1, "result": {"stopReason": "end_turn"}},
    ])
    _stub_child(monkeypatch, neon_acp)
    wire = []
    client._send = lambda **message: wire.append(message)
    home = str(tmp_path / "profile")
    Path(home).mkdir()
    owner.cfg["agy_homes"] = [home]
    owner._profile_keys[home] = None
    owner.items.append({"role": "user", "content": "do it"})
    owner.meta["antigravity"] = {"id": "cid", "home": home, "len": 1,
                                 "prefix": subscriptions._fingerprint(owner, home, owner.items[:-1])}
    monkeypatch.setattr(subscriptions, "login_status", lambda home: (True, None))
    monkeypatch.setattr(subscriptions, "select_profile", lambda *args, **kwargs: (home, None))
    monkeypatch.setattr(subscriptions, "_acp", lambda *args, **kwargs: client.prompt(owner, args[5]))
    monkeypatch.setattr(subscriptions, "_has_agy_conversation_db", lambda *args: False)
    monkeypatch.setattr(subscriptions, "_agy_db_stamp", lambda *args: None)
    monkeypatch.setattr(neon_acp, "close", lambda agent: None)
    owner.submit("do it")
    prompts = [m for m in wire if m.get("method") == "session/prompt"]
    assert len(prompts) == 1
    assert not any(m.get("method") == "session/new" for m in wire)


def test_acp_cancelled_result_failed_append_preserves_partial_and_persistence_error(tmp_path, monkeypatch):
    from freehand.runtime import agent as runtime_agent, neon_acp

    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    client = _acp_client(tmp_path, [
        _acp_update("tool_call", toolCallId="read-1", kind="read", title="Read", status="completed"),
        _acp_update("agent_message_chunk", content={"type": "text", "text": "done"}),
        {"id": 1, "result": {"stopReason": "cancelled"}},
    ])
    _stub_child(monkeypatch, neon_acp)
    monkeypatch.setattr(owner, "journal", Mock(side_effect=OSError("append failed")))
    with pytest.raises(neon_acp.ProtocolError) as caught:
        client.prompt(owner, [{"type": "text", "text": "test"}])
    assert caught.value.partial_text == "done"
    assert caught.value.conversation_id == "cid"
    assert caught.value.mutated
    assert "journal" in str(caught.value)
    assert any(call.kwargs.get("method") == "session/cancel" for call in client._send.call_args_list)


def test_acp_end_turn_journal_error_retains_partial_text(tmp_path, monkeypatch):
    from freehand.runtime import agent as runtime_agent, neon_acp

    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    client = _acp_client(tmp_path, [
        _acp_update("tool_call", toolCallId="read-1", kind="read", title="Read", status="completed"),
        _acp_update("agent_message_chunk", content={"type": "text", "text": "done"}),
        {"id": 1, "result": {"stopReason": "end_turn"}},
    ])
    _stub_child(monkeypatch, neon_acp)
    monkeypatch.setattr(owner, "journal", Mock(side_effect=OSError("append failed")))
    with pytest.raises(neon_acp.ProtocolError) as caught:
        client.prompt(owner, [{"type": "text", "text": "test"}])
    assert caught.value.partial_text == "done"
    assert caught.value.prompt_dispatched
    assert caught.value.conversation_id == "cid"


def test_legacy_tool_replay_has_no_identity_dedup(tmp_path):
    from freehand.runtime import agent as runtime_agent, subscriptions

    owner = runtime_agent.Agent(tmp_path)
    tool = {"title": "Tool", "tool_kind": "other", "status": "completed"}
    subscriptions._record_agy_tools(owner, [tool] * 2)
    for _ in range(100):
        subscriptions._record_agy_tools(owner, [{"title": "Tool", "tool_kind": "other", "status": "completed"}])
    rows = [json.loads(line) for line in (tmp_path / "log/journal.jsonl").read_text().splitlines()]
    assert len([row for row in rows if row["kind"] == "agy_tool"]) == 102


def test_acp_disconnect_persists_in_progress_tool_without_masking_protocol_error(tmp_path, monkeypatch):
    from freehand.runtime import agent as runtime_agent, neon_acp

    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    client = _acp_client(tmp_path, [
        _acp_update("tool_call", toolCallId="edit-1", kind="edit", title="Edit", status="in_progress"), None,
    ])
    _stub_child(monkeypatch, neon_acp)
    monkeypatch.setattr(owner, "journal", Mock(side_effect=OSError("secondary append failed")))
    with pytest.raises(neon_acp.ProtocolError) as caught:
        client.prompt(owner, [{"type": "text", "text": "test"}])
    assert caught.value.disconnected
    assert caught.value.conversation_id == "cid"
    assert caught.value.tools[0]["status"] == "in_progress"
    assert any(call.kwargs.get("method") == "session/cancel" for call in client._send.call_args_list)


def test_worker_popen_oserror_is_clean_setup_protocol_error(tmp_path, monkeypatch):
    from freehand.runtime import neon_acp

    key = neon_acp.WorkerKey(str(tmp_path), None, str(tmp_path), None, False, True, "")
    monkeypatch.setattr(neon_acp.subprocess, "Popen", Mock(side_effect=OSError("spawn failed")))
    with pytest.raises(neon_acp.ProtocolError, match="could not be started"):
        neon_acp.Client({}, key)


def _validate_live_turn_file(path: Path) -> dict | None:
    """Self-contained strict reader for the freehand-live-turn-v1 on-disk contract."""
    import math
    import re

    def reject_constant(_):
        raise ValueError("non-finite JSON")

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    try:
        path = path.resolve()
        raw = path.read_bytes()
        if len(raw) > 65536:
            return None
        value = json.loads(raw.decode("utf-8", errors="strict"), parse_constant=reject_constant,
                           object_pairs_hook=unique_object)
    except (OSError, UnicodeError, ValueError, TypeError, RecursionError):
        return None
    if not isinstance(value, dict) or set(value) != {
            "schema", "session_id", "seq", "active", "started_at", "updated_at", "request_id", "progress",
            "text", "tool_summary", "active_tool"}:
        return None
    if value["schema"] != SCHEMA or value["session_id"] != path.parent.parent.name:
        return None
    if type(value["seq"]) is not int or not 1 <= value["seq"] <= 9007199254740991:
        return None
    if type(value["active"]) is not bool:
        return None

    def number(item):
        if type(item) not in (int, float):
            return False
        try:
            return math.isfinite(item) and 0 <= item <= 253402300799
        except (OverflowError, ValueError):
            return False

    def scalar(value, limit):
        return (isinstance(value, str) and not any(0xD800 <= ord(char) <= 0xDFFF for char in value)
                and _utf16(value) <= limit)

    started, updated = value["started_at"], value["updated_at"]
    if not number(started) or not number(updated) or updated < started:
        return None
    request_id = value["request_id"]
    if request_id is not None and (not isinstance(request_id, str) or not re.fullmatch(r"[0-9a-f]{32}", request_id)):
        return None
    progress = value["progress"]
    if (not isinstance(progress, list) or len(progress) > 6
            or not all(scalar(item, 240) for item in progress)):
        return None
    if not scalar(value["text"], 24000) or not scalar(value["tool_summary"], 240):
        return None
    tool = value["active_tool"]
    if tool is not None and (not isinstance(tool, dict) or set(tool) != {"title", "kind", "elapsed_s"}
                             or not scalar(tool["title"], 180) or not scalar(tool["kind"], 80)
                             or not number(tool["elapsed_s"])):
        return None
    return value


def test_live_writer_matches_mobile_reader_contract(tmp_path, monkeypatch):
    publisher = LiveTurn(tmp_path)
    publisher.start("a" * 32)
    publisher.text("界" * 24000)
    publisher.progress("🦉" * 125 + ".", complete=True)
    publisher._flush()
    assert publisher.path.stat().st_size <= 65536
    assert _validate_live_turn_file(publisher.path) is not None
    data = json.loads(publisher.path.read_bytes())
    assert _utf16(data["text"]) <= 24000
    assert _utf16(data["tool_summary"]) <= 240
    publisher.finish()
    assert _validate_live_turn_file(publisher.path) is not None


def test_live_writer_matches_external_reader_when_configured(tmp_path, monkeypatch):
    agents_repo = os.environ.get("FREEHAND_AGENTS_REPO")
    if not agents_repo:
        pytest.skip("optional external reader integration; set FREEHAND_AGENTS_REPO to enable")
    import importlib.util
    reader_path = Path(agents_repo) / "mobile" / "node.py"
    monkeypatch.syspath_prepend(str(reader_path.parent.parent))
    spec = importlib.util.spec_from_file_location("mobile.node", reader_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    publisher = LiveTurn(tmp_path)
    publisher.start("a" * 32)
    publisher.text("界" * 24000)
    publisher.finish()
    assert module.read_live_turn(publisher.path) is not None


def test_acp_midstream_keyerror_is_non_replayable_with_full_evidence(tmp_path, monkeypatch):
    from freehand.runtime import agent as runtime_agent, neon_acp

    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    owner.take_acp_chat = Mock(side_effect=KeyError("chat missing"))
    client = _acp_client(tmp_path, [
        _acp_update("tool_call", toolCallId="edit-1", kind="edit", title="Edit", status="completed",
                    content=[{"type": "diff", "path": "a.py", "oldText": "a", "newText": "b"}]),
        _acp_update("agent_message_chunk", content={"type": "text", "text": "partial"}),
    ])
    _stub_child(monkeypatch, neon_acp)
    client.model = "m"
    client.mode = "auto"
    client.capabilities = {}
    client.close = Mock()
    owner._neon_client = client
    owner.cfg["mid_turn_steering"] = True
    sent = []
    client._send = lambda **message: sent.append(message)
    with pytest.raises(neon_acp.ProtocolError) as caught:
        neon_acp.run(owner, {}, client.identity, "cid", [{"type": "text", "text": "test"}], model="m")
    error = caught.value
    assert error.prompt_dispatched
    assert not error.setup_rejected
    assert error.conversation_id == "cid"
    assert error.mutated
    assert error.partial_text == "partial"
    assert error.tools and error.tools[0]["tool_kind"] == "edit"
    assert any(message.get("method") == "session/cancel" for message in sent)


def test_live_invalid_seed_and_backwards_clock_fail_closed(tmp_path):
    (tmp_path / ".state").mkdir()
    (tmp_path / ".state/live.seq").write_text("not-a-number")
    publisher = LiveTurn(tmp_path)
    publisher.start()
    assert isinstance(publisher.last_error, OverflowError)
    assert not publisher.path.exists()

    clock = [100.0, 99.0, 98.0]
    timed = LiveTurn(tmp_path.parent / "monotonic", clock=lambda: clock.pop(0))
    timed.start()
    timed.text("one", force=True)
    first = json.loads(timed.path.read_bytes())
    timed.text("two", force=True)
    second = json.loads(timed.path.read_bytes())
    assert second["updated_at"] >= first["updated_at"]
    timed.finish()
