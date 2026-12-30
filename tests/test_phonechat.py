"""Offline terminal delivery with a dummy agent and the test process as the local Agents hub."""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from freehand import ui, wake
from freehand.phonechat import Reply
from repl_driver import wait_until

pytestmark = pytest.mark.skipif(sys.platform != "linux" or not hasattr(socket, "SO_PEERCRED"), reason="Linux peers")
MESSAGE = {"op": "chat", "session_id": "one", "requestId": "ab" * 16, "message": "literal @notes [Image #1]\nhi 🦉"}
PING = {"ping": True}
PNG = ('data:image/png;base64,'
       'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a0u0AAAAASUVORK5CYII=')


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
        assert not rpc(path, PING).get("operator_images")
        assert not rpc(path, MESSAGE)["ok"]
        app._close_listeners()
    monkeypatch.setenv("FREEHAND_PHONE_CHAT", "1")
    owner = wake.WakeServer(app.dir, lambda _: "queued")
    assert owner.start()
    try:
        app._listen_for_wakes()
        assert not rpc(path, PING).get("operator_chat")
        assert not rpc(path, PING).get("operator_images")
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
                               "operator_images": True, "receipts": 1, "session_api": 2,
                               "capabilities": wake.CAPABILITIES, "guarded_project_note": "v1"}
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
    if success:
        assert not app._chat_pending and not (app.dir / ".state").exists()
    else:
        assert len(app._chat_pending) == 1 and app._chat_paused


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
        assert not rpc(path, PING).get("operator_images")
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
                phone_row = next(r for r in rows if r.get("kind") == "user" and r.get("requestId") == request["requestId"])
                assert phone_row["text"].endswith("Continue from phone") and phone_row["images"] == 0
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


@pytest.mark.parametrize("images", [False, True])
def test_live_reply_is_for_one_owner_turn_only(terminal, hub, images):
    app = terminal
    app._listen_for_wakes()
    path = app.dir / 'wake.sock'
    request = {k: v for k, v in MESSAGE.items() if k != 'message'} | {'op': 'reply'}
    assert not rpc(path, request)['ok']
    assert rpc(path, MESSAGE)['status'] == 'started'
    assert not rpc(path, dict(request, requestId='aa' * 16))['ok']
    assert not rpc(path, dict(request, session_id='other'))['ok']
    assert not rpc(path, dict(request, text='wrong'))['ok']
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(2)
        conn.connect(str(path))
        conn.sendall(json.dumps(request).encode() + b'\n')
        with conn.makefile('rb') as stream:
            assert json.loads(stream.readline()) == {**request, 'ok': True}
            assert rpc(path, PING)['alive']  # A subscriber never occupies the wake listener.
            app._phone_reply = app._chat_pending[0].reply
            app.observe('stream', {'event': 'response.reasoning_summary_text.delta', 'data': {'delta': 'hidden'}})
            app.observe('stream', {'event': 'response.output_text.delta', 'data': {'delta': 'Hello'}})
            assert json.loads(stream.readline()) == {'delta': 'Hello'}
            app.observe('retry', {})
            assert json.loads(stream.readline()) == {'reset': True}
            app.observe('stream', {'event': 'response.output_text.delta', 'data': {'delta': 'Revised'}})
            assert json.loads(stream.readline()) == {'delta': 'Revised'}
            app.observe('delivered', {'text': 'another user turn'})
            app.observe('stream', {'event': 'response.output_text.delta', 'data': {'delta': 'not yours'}})
            assert not stream.readline()
    assert not rpc(path, request)['ok']
    assert len(app._chat_pending) == 1


def test_reply_subscription_verifies_hub(terminal, hub, monkeypatch):
    app = terminal
    app._listen_for_wakes()
    path = app.dir / 'wake.sock'
    assert rpc(path, MESSAGE)['status'] == 'started'
    monkeypatch.setattr(wake.phonechat, '_is_hub', lambda peer: False)
    request = {'op': 'reply', 'session_id': 'one', 'requestId': MESSAGE['requestId']}
    assert not rpc(path, request)['ok']
    assert len(app._chat_pending) == 1


def jpeg(size):
    return 'data:image/jpeg;base64,' + base64.b64encode(b'\xff\xd8\xff' + bytes(size - 3)).decode()


def test_owner_image_bounds_busy_queue_and_draft(terminal, hub):
    app = terminal
    app.prefill = 'keep the local draft'
    app._listen_for_wakes()
    app.busy = True
    path = app.dir / 'wake.sock'
    for invalid in ([], [PNG] * 5, [False], None, PNG, ['file:///private.png'], ['https://invalid.example/'],
                    [PNG, 'data:image/png;base64,***'], [PNG.replace('png', 'jpeg')], [jpeg(1_200_000), PNG]):
        assert not rpc(path, {**MESSAGE, 'images': invalid})['ok']
    assert not rpc(path, {'text': 'not an image chat', 'images': [PNG]})['ok']
    duplicate = json.dumps({**MESSAGE, 'images': [PNG]})[:-1] + ',"images":[]}'
    assert not rpc(path, duplicate.encode())['ok']
    assert not rpc(path, {**MESSAGE, 'message': '', 'images': [PNG]})['ok']
    assert not app._wake_pending and not app._chat_pending
    images = [jpeg(300_000)] * 4
    assert rpc(path, {**MESSAGE, 'images': images})['status'] == 'queued'
    assert not rpc(path, {**MESSAGE, 'images': [PNG]})['ok']
    assert len(app._chat_pending) == 1
    app.agent.queue_message.assert_not_called()
    app.busy = False
    app.loop(lambda raw: contextlib.nullcontext())
    app.start_turn.assert_called_once()
    message, attachments = app.start_turn.call_args.args
    assert message == MESSAGE['message']
    assert [data for _, data in attachments] == [base64.b64decode(i.split(',')[1]) for i in images]
    app.prompt.read.assert_called_once_with('keep the local draft')


def test_no_unauthorised_image_or_large_wake_fallback(terminal, hub, monkeypatch):
    app = terminal
    app._listen_for_wakes()
    path = app.dir / 'wake.sock'
    with monkeypatch.context() as patch:
        patch.setattr(wake.phonechat, '_is_hub', lambda peer: False)
        assert not rpc(path, {**MESSAGE, 'images': [PNG]})['ok']
        assert not rpc(path, {**MESSAGE, 'images': [jpeg(200_000)]})['ok']
    assert not rpc(path, {'text': 'x' * wake.MAX_PAYLOAD_BYTES})['ok']
    assert not rpc(path, {**MESSAGE, 'message': 'x' * 8193, 'images': [PNG]})['ok']
    assert not app._wake_pending and not app._chat_pending
    assert rpc(path, {**MESSAGE, 'images': [PNG]})['status'] == 'started'
    assert len(app._chat_pending) == 1


def test_busy_image_pty_native_turn_once(tmp_path, monkeypatch):
    from fakes import FakeResponses, say
    from freehand import session
    from pty_driver import Pty, environment

    release = threading.Event()

    def hold(_):
        release.wait(10)
        return [say('First finished')]

    with tempfile.TemporaryDirectory() as tmp, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as hub:
        home = Path(tmp)
        monkeypatch.setenv('FREEHAND_HOME', tmp)
        endpoint = home / 'agents/mobile/hub.sock'
        endpoint.parent.mkdir(parents=True)
        hub.bind(str(endpoint))
        hub.listen(8)
        fake = FakeResponses([hold, [say('Image received')]])
        session.save_setting('api_base', fake.url)
        session.save_setting('auth', 'none')
        session.save_setting('session_titles', 'off')
        session.set_trust(tmp_path, True)
        env = environment(home, home, XDG_STATE_HOME=tmp, FREEHAND_PHONE_CHAT='1', FREEHAND_SESSION_ID='')
        term = Pty([], tmp_path, env)
        try:
            term.wait_for('Ask anything')
            term.send('First\r')
            wait_until(lambda: len(fake.requests) == 1)
            term.send('unsent draft')
            term.wait_for('unsent draft')
            path, = (home / 'sessions').glob('*/wake.sock')
            req = dict(MESSAGE, session_id=path.parent.name, message='Check this', images=[PNG])
            assert rpc(path, req)['status'] == 'queued'
            assert not rpc(path, req)['ok']
            release.set()
            term.wait_for('Image received')
            assert len(fake.requests) == 2
            parts = [p for item in fake.requests[1]['input'] if item.get('role') == 'user' for p in item['content']]
            assert [p['image_url'] for p in parts if p['type'] == 'input_image'] == [PNG]
            assert [p['text'] for p in parts if p['type'] == 'input_text'][-1] == 'Check this'
            log = path.parent / 'log'
            rows = [json.loads(line) for line in (log / 'journal.jsonl').read_text().splitlines()]
            sent = [r for r in rows if r['kind'] == 'user' and r.get('requestId') == req['requestId']]
            assert len(sent) == 1 and sent[0]['text'] == 'Check this' and sent[0]['images'] == 1
            assert PNG.split(',')[1] not in term.text
            assert all(PNG.split(',')[1].encode() not in f.read_bytes() for f in log.rglob('*') if f.is_file())
            # Force a redraw after the image turn: the earlier draft must still be editable.
            before = len(term.raw)
            term.send('\x0c')
            wait_until(lambda: 'unsent draft' in term.raw[before:], timeout=4)
            term.send('\x15\x04')
            assert term.wait_exit() == 0
        finally:
            release.set()
            term.close()
            fake.close()


def _phone_message(text, request_id, images=None):
    message = ui._PhoneText(text)
    message.request_id = request_id
    message.images = images or []
    message.reply = Reply()
    return message


def test_cap_counts_settled_and_acknowledged_chats(terminal):
    app = terminal
    owner = Mock()
    owner.chat = Mock()
    owner.contract = None
    app._wake_server = owner
    chats = [_phone_message(str(n), f"{n:032x}") for n in range(1, 33)]
    app._chat_pending.extend(chats[:30])
    app._chat_acknowledged[chats[30].request_id] = chats[30]
    app._chat_settled[chats[31].request_id] = chats[31]
    overflow = _phone_message("overflow", "f" * 32)
    assert app._on_chat(owner, overflow) == "full"
    assert len(app._chat_pending) == 30
    assert len(app._chat_acknowledged) == 1
    assert len(app._chat_settled) == 1
    assert overflow.request_id not in app._chat_settled


def test_recovery_rejects_non_list_images(terminal):
    app = terminal
    chat = _phone_message("recover", "1" * 32)
    assert app._write_chat_record(chat, "pending")
    path = app._chat_review_path(chat.request_id)
    data = json.loads(path.read_text())
    data["images"] = None
    path.write_text(json.dumps(data))
    other = ui.Interactive(app.dir, app.cwd, console=Mock())
    other.prompt = Mock()
    other.renderer = Mock()
    assert not other._chat_ready()


def test_acp_chat_fifo_gates_and_confirmation_are_exact(terminal):
    app = terminal
    first = _phone_message("first", "1" * 32)
    second = _phone_message("second", "2" * 32, [("image", b"\x89PNG\r\n\x1a\n" + b"x")])
    app._chat_pending.extend([first, second])
    app.busy = True
    assert app._take_acp_chat() == ("first", [], "1" * 32)
    assert app._take_acp_chat() is None
    app.observe("agy_chat_complete", {"request_id": first.request_id})
    assert app._take_acp_chat() == ("second", second.images, second.request_id)
    app.observe("agy_chats_confirmed", {"request_ids": [first.request_id, second.request_id]})
    assert not app._chat_pending and app._chat_inflight is None


def test_acp_chat_rejection_pauses_without_duplicate_or_primary_cancel(terminal):
    app = terminal
    chat = _phone_message("keep me", "3" * 32)
    app._chat_pending.append(chat)
    app.busy = True
    app._take_acp_chat()
    app.observe("agy_chat_rejected", {"request_id": chat.request_id})
    assert list(app._chat_pending) == [chat] and app._chat_paused
    assert app._take_acp_chat() is None
    app.agent.items = []
    app.agent.meta = {}
    app.send = Mock(return_value=True)
    ui.Interactive.start_turn(app, "explicit resume")
    app.worker.join(3)
    assert not app._chat_paused and len(app._chat_pending) == 1


def test_acp_chat_unconfirmed_is_durable_review_only(terminal):
    app = terminal
    chat = _phone_message("uncertain", "4" * 32, [("image", b"\x89PNG\r\n\x1a\n" + b"x")])
    app._chat_pending.append(chat)
    app.busy = True
    app._take_acp_chat()
    app.observe("agy_chat_unconfirmed", {"request_id": chat.request_id})
    receipt = app.dir / ".state/phone-chat" / f"{chat.request_id}.json"
    assert json.loads(receipt.read_text())["state"] == "uncertain"
    assert len(json.loads(receipt.read_text())["images"]) == 1
    assert chat.request_id in app._chat_uncertain and not app._chat_pending
    app._chat_paused = False
    app._chat_pending.append(chat)
    assert app._take_acp_chat() is None and app._chat_ready() is False


def test_acp_chat_steering_gates_and_inbox_drain(terminal, monkeypatch):
    app = terminal
    monkeypatch.setattr(ui.subscriptions, "route", lambda cfg: "neon")
    chat = _phone_message("wait", "5" * 32)
    app._chat_pending.append(chat)
    app.busy = True
    for gate in ("stopping", "_chat_paused", "_wake_paused", "_managed", "wren", "setup_due"):
        setattr(app, gate, True)
        assert app._take_acp_chat() is None
        setattr(app, gate, False if gate not in ("_managed", "wren") else None)
    app.agent.cfg["mid_turn_steering"] = "off"
    assert app._take_acp_chat() is None
    app.agent.cfg["mid_turn_steering"] = True
    assert app._take_acp_chat() is not None
    app._chat_inflight = None
    app.stopping = True
    app._pause_chats("test")
    assert list(app._chat_pending) == [chat] and app._chat_paused


@pytest.mark.parametrize("partial", [False, True], ids=["both-queued", "first-attempted"])
def test_terminal_interrupt_preserves_two_phone_chats(terminal, hub, partial):
    app = terminal
    app._listen_for_wakes()
    path = app.dir / "wake.sock"
    first = {**MESSAGE, "requestId": "11" * 16, "message": "first exact draft 🦉"}
    second = {**MESSAGE, "requestId": "22" * 16, "message": "second exact draft", "images": [PNG]}
    local_entered = threading.Event()
    local_release = threading.Event()
    phone_entered = threading.Event()
    interrupt_release = threading.Event()
    sent = []

    def send(text, images):
        request_id = text.request_id if isinstance(text, ui._PhoneText) else None
        sent.append((request_id, str(text), tuple((label, data) for label, data in images)))
        if str(text) == "local active":
            local_entered.set()
            assert local_release.wait(5)
            if partial:
                return True
            assert interrupt_release.wait(5)
            return False
        if partial and str(text) == first["message"]:
            app._chat_attempted.add(first["requestId"])
            phone_entered.set()
            assert interrupt_release.wait(5)
            return False
        return True

    app.send = send
    app.agent.cancel.side_effect = interrupt_release.set
    ui.Interactive.start_turn(app, "local active")
    assert local_entered.wait(3)
    assert rpc(path, first)["status"] == "queued"
    assert rpc(path, second)["status"] == "queued"
    assert [str(chat) for chat in app._chat_pending] == [first["message"], second["message"]]

    if partial:
        local_release.set()
        assert phone_entered.wait(3)
        assert app._chat_attempted == {first["requestId"]}
        assert [str(chat) for chat in app._chat_pending] == [second["message"]]
        assert sent == [(None, "local active", ()), (first["requestId"], first["message"], ())]
    else:
        assert not app._chat_attempted

    app.interrupt()
    local_release.set()
    app.worker.join(3)
    assert not app.worker.is_alive() and not app.busy and app._chat_paused
    expected_sent = [(None, "local active", ())]
    if partial:
        expected_sent.append((first["requestId"], first["message"], ()))
    assert sent == expected_sent
    assert all(request_id != second["requestId"] for request_id, _, _ in sent)
    records = {
        request_id: json.loads((app.dir / ".state/phone-chat" / f"{request_id}.json").read_text())
        for request_id in (first["requestId"], second["requestId"])
    }
    assert records[first["requestId"]]["message"] == first["message"]
    assert records[second["requestId"]]["message"] == second["message"]
    assert records[first["requestId"]]["state"] == ("uncertain" if partial else "pending")
    assert records[second["requestId"]]["state"] == "pending"
    assert records[first["requestId"]]["image_count"] == 0
    assert records[first["requestId"]]["images"] == []
    assert records[second["requestId"]]["image_count"] == 1
    assert len(records[second["requestId"]]["images"]) == 1
    png = base64.b64decode(PNG.split(",", 1)[1])
    assert records[second["requestId"]]["images"][0]["sha256"] == hashlib.sha256(png).hexdigest()
    assert all(row["state"] not in ("committed", "completed") for row in records.values())
    if partial:
        assert first["requestId"] in app._chat_uncertain
        assert [str(chat) for chat in app._chat_pending] == [second["message"]]
    else:
        assert [str(chat) for chat in app._chat_pending] == [first["message"], second["message"]]
    assert not app._chat_ready()

    app._close_listeners()
    other = ui.Interactive(app.dir, app.cwd, console=Mock())
    other.prompt = Mock()
    other.renderer = Mock()
    assert other._chat_paused and not other._chat_ready()
    if partial:
        assert first["requestId"] in other._chat_uncertain
        assert [str(chat) for chat in other._chat_pending] == [second["message"]]
    else:
        assert [str(chat) for chat in other._chat_pending] == [first["message"], second["message"]]
    assert other._chat_pending[-1].images[0][1] == base64.b64decode(PNG.split(",", 1)[1])
    other._check_interrupts()
    other._recover_wakes()
    other.prompt.interrupt_for_wake.assert_not_called()
    other.start_turn = Mock()
    other.prompt.read.side_effect = EOFError
    other.loop(lambda raw: contextlib.nullcontext())
    other.start_turn.assert_not_called()
    del other.start_turn

    other.send = Mock(return_value=True)
    ui.Interactive.start_turn(other, "ordinary wake turn", turn_origin="wake")
    other.worker.join(3)
    assert other.send.call_count == 1 and other.send.call_args.args[0] == "ordinary wake turn"
    assert other._chat_paused
    assert [str(chat) for chat in other._chat_pending] == (
        [second["message"]] if partial else [first["message"], second["message"]])
    other._close_listeners()


def _real_interactive(tmp_path, monkeypatch, url, directory=None):
    from freehand import session

    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(ui.session, "credentials_problem", lambda cfg: None)
    monkeypatch.setattr(ui.hooks, "attach", Mock())
    monkeypatch.setattr(ui.connections, "model_menu", Mock(return_value={}))
    monkeypatch.setattr(ui, "Snapshots", Mock())
    directory = directory or session.create(tmp_path, interactive=True, project=False)
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text())
    config.update(api_base=url, auth="none", api_key_env=None, model="fake", mid_turn_steering=True,
                  stream_idle_timeout_ms=60000, openrouter_credits=False)
    config_path.write_text(json.dumps(config))
    app = ui.Interactive(directory, tmp_path, console=Mock())
    app.renderer = Mock()
    app.prompt = Mock()
    app.prompt.app.is_running = False
    app.prompt.buffer.text = ""
    app.prompt.read.side_effect = EOFError
    app.menu_commands = Mock(return_value={})
    ready = threading.Event()
    ready.set()
    app.snaps.checkpoint_async.return_value = ready
    app.snaps.disabled = None
    app.snaps.entries.return_value = []
    return app


def _chat_owner(app):
    owner = Mock(chat=Mock(), contract=None)
    app._wake_server = owner
    return owner


def test_websocket_steer_before_continuation_is_review_only_after_interrupt(tmp_path, monkeypatch):
    from fake_ws import FakeResponsesWS
    from fakes import say

    fake = FakeResponsesWS([{"output": [say("primary")], "hold": True, "continue": None}])
    app = other = None
    try:
        app = _real_interactive(tmp_path, monkeypatch, fake.url)
        events = []
        original_observe = app.observe

        def observe(kind, data):
            events.append(kind)
            original_observe(kind, data)

        app.agent.observer = observe
        app.start_turn("start")
        assert fake.holding.wait(3)
        owner = _chat_owner(app)
        first = _phone_message("steered A", "11" * 16)
        second = _phone_message("queued B", "22" * 16,
                                [("phone image", base64.b64decode(PNG.split(",", 1)[1]))])
        assert app._on_chat(owner, first) == "queued"
        assert app._on_chat(owner, second) == "queued"
        wait_until(lambda: "steer_accepted" in events and first.request_id in app._chat_attempted)
        assert len(fake.steers) == 1 and len(fake.creates) == 1

        app.interrupt()
        app.worker.join(5)
        assert not app.worker.is_alive() and app._chat_paused
        record = json.loads(app._chat_review_path(first.request_id).read_text())
        assert record["state"] == "uncertain"
        assert record["reason"] == "websocket_delivery_unconfirmed"
        assert first.request_id in app._chat_uncertain
        assert first.request_id not in app._chat_committed

        other = _real_interactive(tmp_path, monkeypatch, fake.url, app.dir)
        other.renderer = Mock()
        other.prompt = Mock()
        other.prompt.app.is_running = False
        assert first.request_id in other._chat_uncertain
        assert first.request_id not in other._chat_committed
        assert [chat.request_id for chat in other._chat_pending] == [second.request_id]
        assert other._chat_paused and not other._chat_ready()
        owner = _chat_owner(other)
        with pytest.raises(RuntimeError, match="already known"):
            other._on_chat(owner, _phone_message("duplicate A", first.request_id))
        other._check_interrupts()
        other._recover_wakes()
        other.prompt.interrupt_for_wake.assert_not_called()
        other.send = Mock(return_value=True)
        ui.Interactive.start_turn(other, "explicit owner turn")
        other.worker.join(5)
        assert other.send.call_count == 1 and other.send.call_args.args[0] == "explicit owner turn"
        assert len(fake.steers) == 1
        assert first.request_id in other._chat_uncertain
    finally:
        if app is not None and app.worker is not None and app.worker.is_alive():
            app.interrupt()
            app.worker.join(5)
        if app is not None:
            app._close_listeners()
        if other is not None:
            other._close_listeners()
        fake.close()


def test_native_http_interrupt_reloads_uncertain_not_committed(tmp_path, monkeypatch):
    from fakes import FakeResponses, say

    entered = threading.Event()
    release = threading.Event()

    def hold(_body):
        entered.set()
        assert release.wait(10)
        return [say("late")]

    fake = FakeResponses([hold])
    app = other = None
    try:
        app = _real_interactive(tmp_path, monkeypatch, fake.url)
        app.agent.cfg["mid_turn_steering"] = "off"
        first = _phone_message("native HTTP A", "aa" * 16)
        app.start_turn(first, first.images)
        assert entered.wait(3)
        assert any(row.get("requestId") == first.request_id
                   for row in (json.loads(line) for line in (app.dir / "log/journal.jsonl").read_text().splitlines()))
        app.interrupt()
        release.set()
        app.worker.join(5)
        assert not app.worker.is_alive()
        record = json.loads(app._chat_review_path(first.request_id).read_text())
        assert record["state"] == "uncertain"
        assert record["reason"] == "native_delivery_unconfirmed"
        assert first.request_id in app._chat_uncertain
        assert first.request_id not in app._chat_committed

        other = _real_interactive(tmp_path, monkeypatch, fake.url, app.dir)
        other.renderer = Mock()
        other.prompt = Mock()
        other.prompt.app.is_running = False
        assert first.request_id in other._chat_uncertain
        assert first.request_id not in other._chat_committed
        assert other._chat_paused and not other._chat_ready()
        owner = _chat_owner(other)
        with pytest.raises(RuntimeError, match="already known"):
            other._on_chat(owner, _phone_message("duplicate native A", first.request_id))
        other.send = Mock(return_value=True)
        ui.Interactive.start_turn(other, "owner turn without replay")
        other.worker.join(5)
        assert other.send.call_count == 1 and other.send.call_args.args[0] == "owner turn without replay"
        assert first.request_id in other._chat_uncertain
        assert len(fake.requests) == 1
    finally:
        release.set()
        if app is not None and app.worker is not None and app.worker.is_alive():
            app.interrupt()
            app.worker.join(5)
        if app is not None:
            app._close_listeners()
        if other is not None:
            other._close_listeners()
        fake.close()


def test_session_inspect_counts_each_native_phone_id_once(terminal, hub):
    app = terminal
    app._listen_for_wakes()
    app.busy = True
    path = app.dir / "wake.sock"
    first = {**MESSAGE, "requestId": "31" * 16, "message": "inspect A"}
    second = {**MESSAGE, "requestId": "32" * 16, "message": "inspect B", "images": [PNG]}
    assert rpc(path, first)["status"] == "queued"
    assert rpc(path, second)["status"] == "queued"
    for version in (1, 2):
        view = rpc(path, {"op": "session.inspect", "version": version, "session_id": "one"})
        assert view["ok"] and view["pending"] == 2
        if version == 2:
            assert view["pending_count"] == 2

    claimed = app._chat_pending.popleft()
    app.queued = [item for item in app.queued if item is not claimed]
    app._chat_owned[claimed.request_id] = claimed
    app._chat_inflight = claimed
    app._chat_native.add(claimed.request_id)
    for version in (1, 2):
        view = rpc(path, {"op": "session.inspect", "version": version, "session_id": "one"})
        assert view["ok"] and view["pending"] == 1
        if version == 2:
            assert view["pending_count"] == 1


def test_websocket_rejection_restores_pending_without_uncertain(terminal):
    app = terminal
    chat = _phone_message("rejected steer", "44" * 16)
    app._chat_pending.append(chat)
    app.queued.append(chat)
    app.busy = True
    app.observe("steer_sent", {"message": chat})
    assert chat.request_id in app._chat_attempted
    app.observe("steer_rejected", {"message": chat})
    assert chat.request_id not in app._chat_attempted
    assert chat.request_id not in app._chat_uncertain
    assert list(app._chat_pending) == [chat]
    assert app.queued == [chat]
    assert app._chat_paused
    record = json.loads(app._chat_review_path(chat.request_id).read_text())
    assert record["state"] == "pending"
    assert "reason" not in record


def test_native_success_reloads_committed_not_uncertain(tmp_path, monkeypatch):
    from fakes import FakeResponses, say

    fake = FakeResponses([[say("done")]])
    app = other = None
    try:
        app = _real_interactive(tmp_path, monkeypatch, fake.url)
        app.agent.cfg["mid_turn_steering"] = "off"
        chat = _phone_message("native success", "55" * 16)
        app.start_turn(chat, chat.images)
        app.worker.join(5)
        assert not app.worker.is_alive() and chat.request_id in app._chat_committed
        app._record_uncertain_chat(chat)
        assert chat.request_id in app._chat_committed
        assert chat.request_id not in app._chat_uncertain
        assert not app._chat_review_path(chat.request_id).exists()
        other = _real_interactive(tmp_path, monkeypatch, fake.url, app.dir)
        other.renderer = Mock()
        other.prompt = Mock()
        other.prompt.app.is_running = False
        assert chat.request_id in other._chat_committed
        assert chat.request_id not in other._chat_uncertain
        assert not other._chat_paused and not other._chat_pending
        assert not other._chat_ready()
    finally:
        if app is not None and app.worker is not None and app.worker.is_alive():
            app.interrupt()
            app.worker.join(5)
        if app is not None:
            app._close_listeners()
        if other is not None:
            other._close_listeners()
        fake.close()


def test_native_partial_assistant_interrupt_does_not_commit(tmp_path, monkeypatch):
    app = _real_interactive(tmp_path, monkeypatch, "http://unused.invalid")
    other = None
    chat = _phone_message("partial native", "66" * 16)
    assert app._write_chat_record(chat, "claimed")
    rows = [
        {"kind": "user", "text": str(chat), "requestId": chat.request_id, "images": 0},
        {"kind": "assistant", "text": "partial reply"},
        {"kind": "interrupt"},
    ]
    (app.dir / "log/journal.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    try:
        other = _real_interactive(tmp_path, monkeypatch, "http://unused.invalid", app.dir)
        other.renderer = Mock()
        other.prompt = Mock()
        other.prompt.app.is_running = False
        assert chat.request_id in other._chat_uncertain
        assert chat.request_id not in other._chat_committed
        assert other._chat_paused and not other._chat_ready()
    finally:
        app._close_listeners()
        if other is not None:
            other._close_listeners()


def _request_phone_counts(requests):
    counts = []
    for request in requests:
        seen = {"A": 0, "B": 0}
        for item in request["input"]:
            if item.get("role") != "user":
                continue
            for part in item.get("content", []):
                text = part.get("text", "")
                if "context" in text and "environment" in text:
                    text = text.rsplit("</context>", 1)[-1].strip()
                if text in seen:
                    seen[text] += 1
        counts.append((seen["A"], seen["B"]))
    return counts


@pytest.mark.parametrize("interrupt", [True, False], ids=["interrupt", "success"])
def test_native_inbox_drain_transfers_ownership(tmp_path, monkeypatch, interrupt):
    from fakes import FakeResponses, call, say

    first_entered = threading.Event()
    first_release = threading.Event()
    second_entered = threading.Event()
    second_release = threading.Event()

    def first(_body):
        first_entered.set()
        assert first_release.wait(10)
        return [say("progress"), call("bash", 1, command="echo hi")]

    def second(_body):
        second_entered.set()
        assert second_release.wait(10)
        return [say("done")]

    fake = FakeResponses([first, second, [say("B done")]])
    app = None
    with tempfile.TemporaryDirectory() as short:
        try:
            app = _real_interactive(Path(short), monkeypatch, fake.url)
            app.agent.cfg["mid_turn_steering"] = "off"
            monkeypatch.setenv("FREEHAND_PHONE_CHAT", "1")
            hub_path = Path(os.environ["XDG_STATE_HOME"]) / "agents/mobile/hub.sock"
            hub_path.parent.mkdir(parents=True)
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as hub:
                hub.bind(str(hub_path))
                hub.listen(16)
                app._listen_for_wakes()
                app.start_turn("start")
                assert first_entered.wait(3)
                path = app.dir / "wake.sock"
                first_chat = {"op": "chat", "session_id": app.dir.name, "requestId": "aa" * 16, "message": "A"}
                second_chat = {"op": "chat", "session_id": app.dir.name, "requestId": "bb" * 16,
                               "message": "B", "images": [PNG]}
                assert rpc(path, first_chat)["status"] == "queued"
                assert rpc(path, second_chat)["status"] == "queued"
                for version in (1, 2):
                    view = rpc(path, {"op": "session.inspect", "version": version,
                                      "session_id": app.dir.name})
                    assert view["ok"] and view["pending"] == 2
                    if version == 2:
                        assert view["pending_count"] == 2
                first_release.set()
                assert second_entered.wait(3)
                owned_id = "aa" * 16
                pending_id = "bb" * 16
                assert owned_id in app._chat_owned
                assert owned_id not in {chat.request_id for chat in app._chat_pending}
                assert [chat.request_id for chat in app._chat_pending] == [pending_id]
                for version in (1, 2):
                    view = rpc(path, {"op": "session.inspect", "version": version, "session_id": app.dir.name})
                    assert view["ok"] and view["pending"] == 1
                    if version == 2:
                        assert view["pending_count"] == 1
                assert _request_phone_counts(fake.requests) == [(0, 0), (1, 0)]
                if interrupt:
                    app.interrupt()
                second_release.set()
                app.worker.join(5)
                assert not app.worker.is_alive()
                if interrupt:
                    assert owned_id in app._chat_uncertain
                    assert owned_id not in app._chat_committed
                    record = json.loads(app._chat_review_path(owned_id).read_text())
                    assert record["reason"] == "native_delivery_unconfirmed"
                    assert [chat.request_id for chat in app._chat_pending] == [pending_id]
                    assert _request_phone_counts(fake.requests) == [(0, 0), (1, 0)]
                else:
                    assert owned_id in app._chat_committed
                    assert pending_id in app._chat_committed
                    assert not app._chat_pending and not app._chat_owned
                    assert _request_phone_counts(fake.requests) == [(0, 0), (1, 0), (1, 1)]
        finally:
            first_release.set()
            second_release.set()
            if app is not None and app.worker is not None and app.worker.is_alive():
                app.interrupt()
                app.worker.join(5)
            if app is not None:
                app._close_listeners()
            fake.close()


@pytest.mark.parametrize("ending", ["interrupt", "max_turns"])
def test_reload_intermediate_native_rows_stay_uncertain(tmp_path, monkeypatch, ending):
    app = _real_interactive(tmp_path, monkeypatch, "http://unused.invalid")
    other = None
    first = _phone_message("native A", "77" * 16)
    second = _phone_message("queued B", "88" * 16)
    assert app._write_chat_record(first, "claimed" if ending == "interrupt" else "uncertain")
    assert app._write_chat_record(second, "pending")
    rows = [
        {"kind": "user", "text": str(first), "requestId": first.request_id, "images": 0},
        {"kind": "assistant", "text": "partial"},
        {"kind": "tool_call", "tool": "bash", "args": "{}"},
    ]
    if ending == "interrupt":
        rows.extend([
            {"kind": "user", "text": str(second), "requestId": second.request_id, "queued": True, "images": 0},
            {"kind": "interrupt"},
        ])
    # stopped_max_turns returns from submit without a turn_end journal row; the durable uncertain file is the
    # only completion evidence available to recovery, and it must remain uncertain at EOF.
    (app.dir / "log/journal.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    try:
        other = _real_interactive(tmp_path, monkeypatch, "http://unused.invalid", app.dir)
        other.renderer = Mock()
        other.prompt = Mock()
        other.prompt.app.is_running = False
        assert first.request_id in other._chat_uncertain
        assert first.request_id not in other._chat_committed
        assert second.request_id not in other._chat_committed
        assert other._chat_paused and not other._chat_ready()
    finally:
        app._close_listeners()
        if other is not None:
            other._close_listeners()


def test_definitive_steer_rejection_cannot_be_resubmitted_by_tool_call(tmp_path, monkeypatch):
    from fake_ws import FakeResponsesWS
    from fakes import call, say

    fake = FakeResponsesWS([{"output": [call("bash", 1, command="echo hi")], "hold": True, "continue": None},
                            [say("Done")]])
    fake.steer_result = "failed"
    app = None
    try:
        app = _real_interactive(tmp_path, monkeypatch, fake.url)
        app.start_turn("start")
        assert fake.holding.wait(3)
        owner = _chat_owner(app)
        chat = _phone_message("rejected A", "a1" * 16)
        assert app._on_chat(owner, chat) == "queued"
        wait_until(lambda: chat.request_id in app._chat_attempted)
        wait_until(lambda: app._chat_paused and chat.request_id not in app._chat_attempted)
        assert not any(queued is chat for queued, _ in app.agent._inbox)
        app.worker.join(5)
        assert not app.worker.is_alive()
        assert len(fake.creates) == 2
        assert "rejected A" not in json.dumps(fake.creates[1])
        assert chat in app._chat_pending or chat.request_id in app._chat_uncertain
    finally:
        if app is not None and app.worker is not None and app.worker.is_alive():
            app.interrupt()
            app.worker.join(5)
        if app is not None:
            app._close_listeners()
        fake.close()


def test_steer_acceptance_callback_does_not_deadlock_queue_or_interrupt(tmp_path, monkeypatch):
    from fake_ws import FakeResponsesWS
    from fakes import say

    fake = FakeResponsesWS([{"output": [say("primary")], "hold": True, "continue": None}])
    fake.steer_gate = threading.Event()
    app = None
    try:
        app = _real_interactive(tmp_path, monkeypatch, fake.url)
        accepted = threading.Event()
        release = threading.Event()
        original_observe = app.observe

        def observe(kind, data):
            if kind == "steer_accepted":
                accepted.set()
                assert release.wait(5)
            original_observe(kind, data)

        app.agent.observer = observe
        app.start_turn("start")
        assert fake.holding.wait(3)
        owner = _chat_owner(app)
        first = _phone_message("A", "b1" * 16)
        second = _phone_message("B", "b2" * 16)
        assert app._on_chat(owner, first) == "queued"
        assert accepted.wait(3)
        queue_entered = threading.Event()
        original_queue = app.agent.queue_message

        def queue_message(message, images=None):
            queue_entered.set()
            return original_queue(message, images)

        app.agent.queue_message = queue_message
        queued_result = []
        queued = threading.Thread(target=lambda: queued_result.append(app._on_chat(owner, second)), daemon=True)
        queued.start()
        assert queue_entered.wait(2), "B did not enter queue_message"
        queued.join(2)
        assert not queued.is_alive(), "B queue_message deadlocked behind steer callback"
        assert queued_result == ["queued"]
        interrupted = threading.Thread(target=app.interrupt, daemon=True)
        interrupted.start()
        interrupted.join(2)
        assert not interrupted.is_alive(), "interrupt deadlocked behind steer callback"
        release.set()
        fake.steer_gate.set()
        queued.join(2)
        app.worker.join(5)
        assert not app.worker.is_alive()
        assert not interrupted.is_alive()
        assert second in app._chat_pending or second.request_id in app._chat_uncertain
    finally:
        release.set()
        fake.steer_gate.set()
        if app is not None and app.worker is not None and app.worker.is_alive():
            app.interrupt()
            app.worker.join(5)
        if app is not None:
            app._close_listeners()
        fake.close()


def test_owner_chat_closing_rejects_late_registration(terminal, hub, monkeypatch):
    app = terminal
    app._listen_for_wakes()
    server = app._wake_server
    entered = threading.Event()
    release = threading.Event()
    original = server.chat.on_chat
    def blocked(message):
        entered.set()
        assert release.wait(5)
        return original(message)
    monkeypatch.setattr(server.chat, "on_chat", blocked)
    request = dict(MESSAGE, requestId="f" * 32)
    result = []
    thread = threading.Thread(target=lambda: result.append(rpc(app.dir / "wake.sock", request)), daemon=True)
    thread.start()
    assert entered.wait(2)
    closing = threading.Thread(target=server.close, daemon=True)
    closing.start()
    time.sleep(0.2)
    release.set()
    thread.join(5)
    closing.join(5)
    assert not thread.is_alive() and not closing.is_alive()
    assert result and not result[0]["ok"]
    assert not server.chat.replies
