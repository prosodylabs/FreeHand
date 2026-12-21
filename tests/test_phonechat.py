"""Offline terminal delivery with a dummy agent and the test process as the local Agents hub."""
from __future__ import annotations

import contextlib
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import Mock

import pytest

from freehand import ui, wake

pytestmark = pytest.mark.skipif(sys.platform != "linux" or not hasattr(socket, "SO_PEERCRED"), reason="Linux peers")
MESSAGE = {"op": "chat", "session_id": "one", "requestId": "ab" * 16, "message": "literal @notes [Image #1]\nhi 🦉"}
PING = {"ping": True}


def rpc(path, request):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(2)
        client.connect(str(path))
        raw = request if isinstance(request, bytes) else json.dumps(request).encode()
        client.sendall(raw + b"\n")
        return json.loads(client.recv(4096))


@pytest.fixture
def terminal(monkeypatch):
    # Keep both socket names within sockaddr_un, including on long CI paths.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        monkeypatch.setenv("HOME", tmp)
        monkeypatch.setenv("XDG_STATE_HOME", tmp)
        monkeypatch.setenv("FREEHAND_PHONE_CHAT", "1")
        monkeypatch.setenv("FREEHAND_SESSION_ID", "")
        monkeypatch.setattr(ui.session, "credentials_problem", lambda cfg: None)
        monkeypatch.setattr(ui.hooks, "attach", Mock())
        monkeypatch.setattr(ui.connections, "model_menu", Mock(return_value={}))
        monkeypatch.setattr(ui, "Snapshots", Mock())
        monkeypatch.setattr(ui, "Agent", lambda _: Mock(cfg={}, _openrouter=False, start=lambda: False,
                                                        take_inbox=Mock(return_value=[])))
        app = ui.Interactive(root / "one", root, console=Mock())
        app.renderer = Mock()
        app.prompt = Mock()
        app.prompt.read.side_effect = EOFError
        app.menu_commands = Mock(return_value={})
        app.start_turn = Mock()
        app.handle = app.compose = Mock(side_effect=AssertionError("not terminal input"))
        try:
            yield app
        finally:
            app._close_listeners()


@pytest.fixture
def hub(terminal):
    path = terminal.cwd / "agents/mobile/hub.sock"
    path.parent.mkdir(parents=True)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(path))
        listener.listen(16)
        listener.settimeout(1)
        yield listener


def test_explicit_opt_in_and_only_the_wake_owner(terminal, monkeypatch):
    app = terminal
    path = app.dir / "wake.sock"
    for value in (None, "true", "1 "):
        if value is None:
            monkeypatch.delenv("FREEHAND_PHONE_CHAT", raising=False)
        else:
            monkeypatch.setenv("FREEHAND_PHONE_CHAT", value)
        app._listen_for_wakes()
        assert not rpc(path, PING).get("operator_chat")
        assert not rpc(path, MESSAGE)["ok"]
        app._close_listeners()
    monkeypatch.setenv("FREEHAND_PHONE_CHAT", "1")
    owner = wake.WakeServer(app.dir, lambda _: "queued")
    assert owner.start()
    try:
        app._listen_for_wakes()
        assert not rpc(path, PING).get("operator_chat")
    finally:
        owner.close()
    app._close_listeners()
    monkeypatch.delattr(socket, "SO_PEERCRED")
    app._listen_for_wakes()
    assert not rpc(path, PING).get("operator_chat")


def test_ping_no_probe_and_native_idle_turn_keeps_draft(terminal, hub):
    app = terminal
    app.prefill = "local draft"
    app._listen_for_wakes()
    path = app.dir / "wake.sock"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert rpc(path, PING) == {"ok": True, "alive": True, "session_id": "one", "operator_chat": True,
                              "receipts": 1, "session_api": 2, "capabilities": wake.CAPABILITIES}
    hub.setblocking(False)
    with pytest.raises(BlockingIOError):
        hub.accept()
    hub.settimeout(1)
    assert rpc(path, MESSAGE) == {"ok": True, "session_id": "one", "requestId": MESSAGE["requestId"],
                                  "status": "started"}
    with hub.accept()[0] as probe:
        probe.settimeout(1)
        assert probe.recv(1) == b""
    assert not rpc(path, MESSAGE)["ok"]
    app.prompt.interrupt_for_wake.assert_called_once()
    app.start_turn.assert_not_called()  # only the owning UI loop starts a turn
    app.loop(lambda raw: contextlib.nullcontext())
    app.start_turn.assert_called_once_with(MESSAGE["message"], [])
    app.renderer.user.assert_called_once_with(MESSAGE["message"], [])
    app.prompt.read.assert_called_once_with("local draft")
    assert not app._wake_pending and not (app.dir / ".state").exists()
    app._close_listeners()
    assert not path.exists()


def test_only_same_uid_and_actual_listening_pid(terminal, monkeypatch):
    app = terminal
    monkeypatch.delenv("XDG_STATE_HOME")
    app._listen_for_wakes()
    path = app.dir / "wake.sock"
    assert not rpc(path, MESSAGE)["ok"]  # absent hub
    endpoint = app.cwd / ".local/state/agents/mobile/hub.sock"
    endpoint.parent.mkdir(parents=True)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        real = endpoint.with_name("real.sock")
        listener.bind(str(real))
        listener.listen(8)
        endpoint.symlink_to(real)
        assert not rpc(path, MESSAGE)["ok"]
        endpoint.unlink()
        real.rename(endpoint)
        script = ('import socket, sys; s = socket.socket(socket.AF_UNIX); s.settimeout(2); s.connect(sys.argv[1]); '
                  's.sendall(sys.argv[2].encode() + b"\\n"); print(s.recv(4096).decode())')
        other = subprocess.check_output([sys.executable, "-I", "-c", script, str(path), json.dumps(MESSAGE)])
        assert not json.loads(other)["ok"]
        with monkeypatch.context() as patch:
            uid = os.getuid()
            patch.setattr(os, "getuid", lambda: uid + 1)
            assert not rpc(path, MESSAGE)["ok"]
        with monkeypatch.context() as patch:
            lstat = Path.lstat
            patch.setattr(Path, "lstat", lambda p: Mock(st_uid=uid + 1, st_mode=stat.S_IFSOCK)
                          if p == endpoint else lstat(p))
            assert not rpc(path, MESSAGE)["ok"]
        assert rpc(path, MESSAGE)["ok"]


def test_refuse_non_chat_payloads_and_permissions(terminal, hub):
    app = terminal
    app._listen_for_wakes()
    path = app.dir / "wake.sock"
    for bad in (b'{"op":"wrong","op":"chat"}', b'{"ping":true}{}', b'\xff', [],
                {"message": "wake"}, {"op": "chat"}, {**PING, **MESSAGE}, {**MESSAGE, "session_id": "old"},
                {**MESSAGE, "op": "permission"}, {**MESSAGE, "option_id": "allow"}, {**MESSAGE, "source": "wake"},
                {**MESSAGE, "requestId": "AB" * 16}, {**MESSAGE, "requestId": "0" * 31}):
        assert rpc(path, bad)["ok"] is False
    for text in (True, " ", " /quit", "!!id", "\n!id", "\x00wake", "\x1b[2J", "\ud800", "x" * 20000):
        assert rpc(path, {**MESSAGE, "message": text})["ok"] is False
    app._pending_permission = {"result": None}
    assert not rpc(path, {**MESSAGE, "message": "yes"})["ok"]
    assert app._pending_permission == {"result": None}
    app._pending_permission = None
    app.stopping = True
    assert not rpc(path, MESSAGE)["ok"]
    app.prompt.interrupt_for_wake.assert_not_called()
    app.agent.queue_message.assert_not_called()
    app.start_turn.assert_not_called()


def test_busy_steers_but_never_restores_phone_text_to_input(terminal, hub):
    app = terminal
    app._listen_for_wakes()
    app.busy = True
    assert rpc(app.dir / "wake.sock", MESSAGE)["status"] == "queued"
    app.agent.queue_message.assert_called_once_with(MESSAGE["message"])
    assert app.queued == [MESSAGE["message"]]
    assert app.take_back() is None
    with pytest.raises(OSError):
        app.open(app.cwd / "two")
    app.agent.take_inbox.return_value = [app.agent.queue_message.call_args.args[0]]
    app.return_pending()
    app.prompt.give_back.assert_not_called()
    assert not app.prefill and not app.queued
    assert not app._wake_pending


def test_acp_chat_waits_for_idle_and_wakes_stay_notices(terminal, hub, monkeypatch):
    app = terminal
    monkeypatch.setattr(ui.subscriptions, "route", lambda cfg: "neon")
    app._listen_for_wakes()
    app.busy = True
    assert rpc(app.dir / "wake.sock", MESSAGE)["status"] == "queued"
    assert app._take_acp_wake() is None
    assert wake.send_wake(app.dir, "notice")["status"] == "queued"
    notice, receipt = app._take_acp_wake()
    assert notice == wake.format_wake_message("notice") and receipt.exists()
    app.agent.queue_message.assert_not_called()
    app.prompt.interrupt_for_wake.assert_not_called()
    app.busy = False
    app._check_interrupts()
    app.prompt.interrupt_for_wake.assert_called_once()
    app.loop(lambda raw: contextlib.nullcontext())
    app.start_turn.assert_called_once_with(MESSAGE["message"], [])


def test_switch_invalidates_old_listener_and_session_id(terminal, hub):
    app = terminal
    app._listen_for_wakes()
    old = app.dir / "wake.sock"
    stale = app._wake_server.chat.on_chat
    app.open(app.cwd / "two")
    assert not old.exists()
    with pytest.raises(RuntimeError):
        stale(MESSAGE["message"])
    path = app.dir / "wake.sock"
    assert rpc(path, PING)["session_id"] == "two"
    assert not rpc(path, MESSAGE)["ok"]
    assert rpc(path, {**MESSAGE, "session_id": "two"})["ok"]
    with pytest.raises(OSError):
        app.open(app.cwd / "three")
    assert app.dir.name == "two"


@pytest.mark.parametrize("success", [True, False])
def test_acp_queue_on_turn_completion_or_failure(terminal, hub, monkeypatch, success):
    app = terminal
    monkeypatch.setattr(ui.subscriptions, "route", lambda cfg: "neon")
    app._listen_for_wakes()
    replies = []

    def send(text, images):
        replies.append(rpc(app.dir / "wake.sock", MESSAGE))
        return success

    app.send = send
    ui.Interactive.start_turn(app, "local")
    app.worker.join(3)
    assert not app.busy and replies[0]["status"] == "queued"
    assert app.prompt.interrupt_for_wake.called is success
    app.loop(lambda raw: contextlib.nullcontext())
    if success:
        app.start_turn.assert_called_once_with(MESSAGE["message"], [])
    else:
        app.start_turn.assert_not_called()
    assert not app._chat_pending and not (app.dir / ".state").exists()


def test_private_host_opt_in_and_explicit_opt_out(terminal, hub, monkeypatch):
    app = terminal
    monkeypatch.delenv("FREEHAND_PHONE_CHAT")
    opt = app.cwd / "agents/mobile/allow-chat"
    opt.touch(mode=0o600)
    app._listen_for_wakes()
    path = wake.socket_path(app.dir)
    assert rpc(path, PING)["operator_chat"]
    app._close_listeners()
    for mode, override in ((0o666, None), (0o600, "0")):
        if override:
            monkeypatch.setenv("FREEHAND_PHONE_CHAT", override)
        opt.chmod(mode)
        app._listen_for_wakes()
        assert not rpc(path, PING).get("operator_chat")
        assert not rpc(path, MESSAGE)["ok"]
        app._close_listeners()


def test_source_cannot_claim_authority_and_lost_interrupt_can_recover(terminal, hub):
    app = terminal
    app._listen_for_wakes()
    source = "agents:operator:" + MESSAGE["requestId"]
    assert wake.send_wake(app.dir, "automated notification", source=source)["ok"]
    assert app._wake_pending[0].message == f"[wake · {source}]\nautomated notification"
    assert not app._chat_pending
    app._wake_pending.clear()
    assert rpc(wake.socket_path(app.dir), MESSAGE)["ok"]
    app.prompt.interrupt_for_wake.reset_mock()
    app._recover_wakes()
    app.prompt.interrupt_for_wake.assert_called_once()
    app.loop(lambda raw: contextlib.nullcontext())
    app.start_turn.assert_called_once_with(MESSAGE["message"], [])


def test_terminal_to_authenticated_wake_and_back(tmp_path, monkeypatch):
    from fakes import FakeResponses, say
    from freehand import session
    from repl_driver import Driver, wait_until

    with tempfile.TemporaryDirectory() as home, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as hub:
        monkeypatch.setenv("FREEHAND_HOME", home)
        monkeypatch.setenv("XDG_STATE_HOME", home)
        monkeypatch.setenv("FREEHAND_PHONE_CHAT", "1")
        endpoint = Path(home) / "agents/mobile/hub.sock"
        endpoint.parent.mkdir(parents=True)
        hub.bind(str(endpoint))
        hub.listen(8)
        fake = FakeResponses([[say("Terminal answer")], [say("Phone answer")], [say("Continued")]])
        try:
            session.save_setting("api_base", fake.url)
            directory = session.create(tmp_path, interactive=True)
            driver = Driver(directory, tmp_path)
            try:
                driver.turn("From terminal")
                driver.send("unsent draft")
                wait_until(lambda: driver.app.prompt.buffer.text == "unsent draft")
                request = dict(MESSAGE, session_id=directory.name, message="Continue from phone")
                path = wake.socket_path(directory)
                assert rpc(path, request)["ok"]
                assert not rpc(path, request)["ok"]
                wait_until(lambda: driver.app.turns_started == 2)
                driver.wait_idle()
                assert driver.app.prompt.buffer.text == "unsent draft"
                assert "Phone answer" in driver.out
                driver.send("\x15")
                wait_until(lambda: not driver.app.prompt.buffer.text)
                driver.turn("Back at terminal")
                assert len(fake.requests) == 3
                rows = [json.loads(line) for line in (directory / "log/journal.jsonl").read_text().splitlines()]
                users = [r["text"] for r in rows if r.get("kind") == "user" and not r.get("context_only")]
                assert users[-2:] == ["Continue from phone", "Back at terminal"]
            finally:
                driver.send("\x15")
                wait_until(lambda: not driver.app.prompt.buffer.text)
                driver.quit()
        finally:
            fake.close()


INSPECT = {"op": "session.inspect", "version": 1, "session_id": "one"}
LOOKUP = {**INSPECT, "op": "wake.lookup", "requestId": "cd" * 16}


def test_session_snapshot_is_advisory_redacted_and_never_dispatches(terminal, hub):
    app = terminal
    app.prompt.buffer.text = "private draft"
    app._listen_for_wakes()
    path = app.dir / "wake.sock"
    assert rpc(path, PING)["session_api"] == 2
    assert rpc(path, INSPECT) == {
        "ok": True, "session_id": "one", "version": 1, "op": "session.inspect",
        "capabilities": ["session.inspect", "wake.lookup"],
        "busy": False, "pending": 0, "draft": True, "readiness": "idle",
    }
    app.busy = True
    assert rpc(path, INSPECT)["readiness"] == "busy"
    app.busy = False
    app._pending_permission = {"details": "private tool"}
    assert rpc(path, INSPECT)["readiness"] == "blocked"
    app._pending_permission = None
    app._wake_paused = True
    assert rpc(path, INSPECT)["readiness"] == "paused"
    app._wake_paused = False
    app.queued.append("private input")
    queued = rpc(path, INSPECT)
    assert queued["pending"] == 1 and queued["readiness"] == "queued" and "private" not in str(queued)
    assert app.prompt.buffer.text == "private draft"
    assert not app._wake_server.chat.seen
    app.prompt.interrupt_for_wake.assert_not_called()
    app.start_turn.assert_not_called()
    app.agent.queue_message.assert_not_called()


def test_lookup_survives_reconnect_and_never_recreates_missing_receipts(terminal, hub):
    app = terminal
    key = LOOKUP["requestId"]
    path = app.dir / "wake.sock"
    receipt = app.dir / ".state" / "wake-receipts" / f"{key}.json"
    app._listen_for_wakes()
    assert rpc(path, LOOKUP)["state"] == "unknown"
    assert not receipt.exists()
    app.busy = True
    wake.send_wake(app.dir, "private guidance", wake_id=key)
    result = rpc(path, LOOKUP)
    assert result == {**LOOKUP, "ok": True, "state": "delivered"}
    assert rpc(path, INSPECT)["pending"] == 1
    notice = app._wake_pending.popleft()
    claim = notice.claim()
    assert rpc(path, LOOKUP)["state"] == "claimed"
    wake.TurnReceipts().run(claim, lambda: False)
    app.busy = False
    app._close_listeners()
    app._listen_for_wakes()
    assert rpc(path, LOOKUP)["state"] == "failed"
    assert rpc(path, INSPECT)["readiness"] == "idle"
    contents = json.loads(receipt.read_text())
    for bad in ({**contents, "session_id": "other"}, {**contents, "state": "private text"},
                {**contents, "digest": None}, {}):
        receipt.write_text(json.dumps(bad))
        assert rpc(path, LOOKUP)["state"] == "unknown"
    receipt.unlink()
    assert rpc(path, LOOKUP)["state"] == "unknown"
    assert not receipt.exists() and not app._wake_pending
    app.start_turn.assert_not_called()
    app.prompt.interrupt_for_wake.assert_not_called()


def test_observation_refuses_unknown_peers_versions_and_mixed_inputs(terminal, hub, monkeypatch):
    terminal._listen_for_wakes()
    path = terminal.dir / "wake.sock"
    for invalid in (dict(INSPECT, version=True), dict(INSPECT, version=3), dict(INSPECT, message="no"),
                    dict(LOOKUP, session_id="two"), dict(LOOKUP, requestId="../no"), dict(INSPECT, text="no"),
                    b'{"op":"session.inspect","version":2,"version":1,"session_id":"one"}'):
        assert not rpc(path, invalid)["ok"]
    monkeypatch.setattr(wake.phonechat, "_is_hub", lambda peer: False)
    assert not rpc(path, INSPECT)["ok"] and not rpc(path, LOOKUP)["ok"]
    assert not terminal._wake_pending and not terminal._chat_pending
    terminal.start_turn.assert_not_called()


def test_isolated_managed_turn_preserves_private_history_and_editor(tmp_path, monkeypatch):
    from fakes import FakeResponses, say
    from freehand import session
    from repl_driver import Driver, wait_until

    with tempfile.TemporaryDirectory() as home, socket.socket(socket.AF_UNIX) as hub:
        monkeypatch.setenv("FREEHAND_HOME", home)
        monkeypatch.setenv("XDG_STATE_HOME", home)
        monkeypatch.setenv("FREEHAND_PHONE_CHAT", "1")
        endpoint = Path(home) / "agents/mobile/hub.sock"
        endpoint.parent.mkdir(parents=True)
        hub.bind(str(endpoint))
        hub.listen(16)
        fake = FakeResponses([[say("Private answer")], [say("Shared answer")], [say("Continued")]])
        try:
            session.save_setting("api_base", fake.url)
            directory = session.create(tmp_path, interactive=True)
            driver = Driver(directory, tmp_path)
            try:
                driver.turn("Private question")
                driver.send("private draft")
                wait_until(lambda: driver.app.prompt.buffer.text == "private draft")
                path = wake.socket_path(directory)
                req = dict(session_id=directory.name, version=2, project_id="p", ownership_revision=1)
                enrol = dict(req, op="session.control", action="enrol", brief="public", artefacts=["a"])
                assert rpc(path, enrol)["ok"]
                msg = dict(req, op="session.submit", kind="work_event", text="review", requestId="a" * 32)
                assert rpc(path, msg)["state"] == "delivered"
                wait_until(lambda: driver.app.turns_started == 2, 3)
                driver.wait_idle()
                assert driver.app.prompt.buffer.text == "private draft"
                assert len(fake.requests) == 2 and "private" not in str(fake.requests[1]["input"]).lower()
                sent = fake.requests[1]["input"][0]["content"][0]["text"]
                assert json.loads(sent) == dict(brief="public", artefacts=["a"], kind="work_event", text="review")
                assert rpc(path, dict(req, op="session.control", action="release", settled=True))["ok"]
                driver.send("\x15")
                wait_until(lambda: not driver.app.prompt.buffer.text)
                driver.turn("Continue privately")
                original = str(fake.requests[2]["input"])
                assert "Private answer" in original and "Shared answer" not in original
            finally:
                driver.send("\x15")
                wait_until(lambda: not driver.app.prompt.buffer.text)
                driver.quit()
        finally:
            fake.close()
