"""Final-closure regression tests for FreeHand (1)-(6)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import time

import pytest

from fakes import FakeResponses, say
from freehand import session, ui, wake
from freehand.runtime.agent import ModelError
from repl_driver import Driver, wait_until

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="coordinator contract requires a writer lock")
BIND = dict(project_id="sample-team", ownership_revision=3)


def _rpc(path: Path, payload: dict) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(2.0)
        sock.connect(str(path))
        sock.sendall(json.dumps(payload).encode("utf-8") + b"\n")
        chunks = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
            if b"\n" in data:
                break
    return json.loads(b"".join(chunks).decode("utf-8"))


def _generation(path: Path) -> str:
    info = path.lstat()
    return f"{os.getpid()}:{info.st_dev}:{info.st_ino}:{info.st_ctime_ns}"


def _receipt(d: Path, key: str) -> dict:
    return json.loads((d / ".state/wake-receipts" / f"{key}.json").read_text())


def _control(app, action, **args):
    res = app._wake_server.contract.receive(
        dict(session_id=app.dir.name, version=2, op="session.control", action=action, **BIND, **args)
    )
    assert res["ok"], str(res)


def _enable(app):
    path = app.dir / ".state/coordinator.json"
    path.write_text(json.dumps(dict(version=1, session_id=app.dir.name, **BIND)))
    path.chmod(0o600)


def _inspect_and_epoch(app):
    path = app.dir / "wake.sock"
    sid = app.dir.name
    view = _rpc(path, {"op": "session.inspect", "version": 2, "session_id": sid})
    ep = _rpc(path, {"op": "session.admission_epoch", "version": 2, "session_id": sid})
    assert view["ok"] and ep["ok"]
    return view, ep["admission_epoch"]


def _frame(app, view, epoch, key="a" * 32):
    return {
        "op": "project.note_if_settled",
        "version": 1,
        "session_id": app.dir.name,
        "source": "athena:project",
        "text": "Review verified return.",
        "wake_id": key,
        "expected": {
            "binding": BIND,
            "generation": _generation(app.dir / "wake.sock"),
            "event_seq": view["event_seq"],
            "admission_epoch": epoch,
            "expires_at": time.time() + 30,
        },
    }


@pytest.fixture
def env(tmp_path, monkeypatch, request):
    home = tempfile.TemporaryDirectory()
    request.addfinalizer(home.cleanup)
    root = Path(home.name)
    monkeypatch.setenv("FREEHAND_HOME", home.name)
    monkeypatch.setenv("XDG_STATE_HOME", home.name)
    monkeypatch.setenv("FREEHAND_PHONE_CHAT", "1")
    monkeypatch.setattr(session, "auto_titles", lambda: False)
    monkeypatch.setattr(ui, "WARM", False)
    monkeypatch.setattr(ui, "_models_seen", {})
    hub = socket.socket(socket.AF_UNIX)
    hub_path = root / "agents/mobile/hub.sock"
    hub_path.parent.mkdir(parents=True)
    hub.bind(str(hub_path))
    hub.listen(32)
    request.addfinalizer(hub.close)
    drivers = []

    def start(answers, resume=None):
        srv = FakeResponses(answers)
        session.save_setting("api_base", srv.url)
        session.save_setting("model", "gpt-6.3-astra")
        d = resume or session.create(tmp_path, interactive=True)
        if resume:
            cfg = json.loads((d / "config.json").read_text())
            (d / "config.json").write_text(json.dumps(dict(cfg, api_base=srv.url)))
        drv = Driver(d, tmp_path)
        drivers.append((drv, srv))
        wait_until(lambda: drv.app._wake_server is not None)
        return drv, srv

    yield start
    for drv, srv in drivers:
        try:
            if not drv.thread.is_alive():
                continue
            drv.wait_idle()
            if drv.app.prompt.buffer.text:
                drv.send("\x15")
                wait_until(lambda: not drv.app.prompt.buffer.text)
            drv.quit()
        finally:
            srv.close()


def test_1_second_editor_save_after_400_rollback_preserves_batch(env, monkeypatch):
    """(1) A second editor save/reload after HTTP-400 rollback must preserve batched wakes."""
    accepted = []
    drv, srv = env([[say("Seed.")], [say("Handled.")]])
    app = drv.app
    _control(app, "enrol", brief="Test mission")
    _enable(app)
    drv.turn("Continue the project")
    tpath = app.dir / "transcript.json"
    pre_burst = json.loads(tpath.read_text())
    edited = json.loads(json.dumps(pre_burst))
    edited["items"].append({"role": "user", "content": [{"type": "input_text", "text": "BAD_EDIT"}]})
    tpath.write_text(json.dumps(edited))

    orig_call = app.agent.call_model
    reverted = {"done": False}

    def flaky():
        if "BAD_EDIT" in json.dumps(app.agent.items):
            raise ModelError(400, '{"error":{"message":"invalid transcript"}}')
        if not reverted["done"]:
            reverted["done"] = True
            # Simulate a second save of the pre-burst buffer right before retry.
            tpath.write_text(json.dumps(pre_burst))
            app.agent.load_transcript_if_edited(when="after rollback")
        accepted.append(json.dumps(app.agent.items))
        return orig_call()

    monkeypatch.setattr(app.agent, "call_model", flaky)
    keys = [f"{i:032x}" for i in range(1, 5)]
    inbox = app.dir / ".state/wakes"
    with app.queue_lock:
        for i, key in enumerate(keys, 1):
            app._wake_pending.append(wake.Notice("worker", f"wake-item-{i}", wake_id=key).save(inbox))
    app._recover_wakes()
    wait_until(lambda: _receipt(app.dir, keys[0])["state"] in ("completed", "failed"), 10)
    drv.wait_idle()
    assert accepted
    for i in range(1, 5):
        assert f"wake-item-{i}" in accepted[-1]
    assert all(_receipt(app.dir, key)["state"] == "completed" for key in keys)


def test_2_explicit_pause_vetoes_guarded_delivery(env):
    """(2) Fresh guarded frame must be refused while an operator pause is active."""
    drv, srv = env([[say("Stopped.")]])
    app = drv.app
    _control(app, "enrol", brief="Test mission")
    _enable(app)
    assert app._wake_server.contract.receive(dict(
        session_id=app.dir.name, version=2, op="session.submit",
        requestId="f" * 32, kind="work_event", text="Seed", **BIND,
    ))["ok"]
    t = app._wake_server.contract.take()
    app._wake_server.contract.finish(t, True)
    drv.turn("Stop. Do not continue.")
    _control(app, "pause")
    view, epoch = _inspect_and_epoch(app)
    res = _rpc(app.dir / "wake.sock", _frame(app, view, epoch, key="b" * 32))
    assert res == {"ok": False, "error": "unsettled"}
    assert not (app.dir / ".state/wake-receipts" / f"{'b' * 32}.json").exists()


def test_3_draft_and_native_turn_advance_admission_epoch(env):
    """(3) Typing+clearing a draft and running a native turn both advance admission_epoch."""
    drv, _ = env([[say("Native done.")]])
    app = drv.app
    _control(app, "enrol", brief="Test mission")
    _enable(app)
    assert app._wake_server.contract.receive(dict(
        session_id=app.dir.name, version=2, op="session.submit",
        requestId="c" * 32, kind="work_event", text="Seed", **BIND,
    ))["ok"]
    t = app._wake_server.contract.take()
    app._wake_server.contract.finish(t, True)

    _, e0 = _inspect_and_epoch(app)
    drv.send("x")
    wait_until(lambda: app.prompt.buffer.text == "x")
    _, e1 = _inspect_and_epoch(app)
    assert e1 > e0
    drv.send("\x15")
    wait_until(lambda: app.prompt.buffer.text == "")
    _, e2 = _inspect_and_epoch(app)
    assert e2 > e1

    drv.turn("Continue the project")
    _, e3 = _inspect_and_epoch(app)
    assert e3 > e2


def test_4_readonly_ledger_refuses_before_enqueue(env):
    """(4) Read-only SQLite ledger returning unavailable must NOT enqueue or dispatch the note."""
    drv, _ = env([[say("Should not run.")]])
    app = drv.app
    _control(app, "enrol", brief="Test mission")
    _enable(app)
    assert app._wake_server.contract.receive(dict(
        session_id=app.dir.name, version=2, op="session.submit",
        requestId="d" * 32, kind="work_event", text="Seed", **BIND,
    ))["ok"]
    t = app._wake_server.contract.take()
    app._wake_server.contract.finish(t, True)
    view, epoch = _inspect_and_epoch(app)
    # Force ledger read-only right before admission.
    app._wake_server.contract.db.execute("PRAGMA query_only=ON")
    try:
        key = "e" * 32
        res = _rpc(app.dir / "wake.sock", _frame(app, view, epoch, key=key))
        assert res == {"ok": False, "error": "unavailable"}
        assert not (app.dir / ".state/wakes" / f"{key}.pending.json").exists()
        assert not (app.dir / ".state/wake-receipts" / f"{key}.json").exists()
        assert not app._wake_pending
    finally:
        app._wake_server.contract.db.execute("PRAGMA query_only=OFF")


def test_5_local_turn_failure_persists_across_restart(env, monkeypatch):
    """(5) Local turn failure after managed success persists across reopen and vetoes admission."""
    drv, _ = env([[say("unused")]])
    app = drv.app
    d = app.dir
    _control(app, "enrol", brief="Test mission")
    _enable(app)
    assert app._wake_server.contract.receive(dict(
        session_id=d.name, version=2, op="session.submit",
        requestId="1" * 32, kind="work_event", text="Managed OK", **BIND,
    ))["ok"]
    t = app._wake_server.contract.take()
    app._wake_server.contract.finish(t, True)

    monkeypatch.setattr(app.agent, "call_model", lambda: (_ for _ in ()).throw(ModelError(400, "bad")))
    drv.turn("Trigger local fail")
    assert app._last_result == "failed"
    drv.quit()

    drv2, _ = env([], resume=d)
    app2 = drv2.app
    _enable(app2)
    assert app2._last_result == "failed"
    view, epoch = _inspect_and_epoch(app2)
    res = _rpc(d / "wake.sock", _frame(app2, view, epoch, key="2" * 32))
    assert res == {"ok": False, "error": "unsettled"}


def test_6_moved_ledger_dir_drops_ping_capability(env):
    """(6) Moving the open ledger directory away must drop guarded_project_note: v1 from ping."""
    drv, _ = env([])
    app = drv.app
    _control(app, "enrol", brief="Test mission")
    _enable(app)
    ping1 = _rpc(app.dir / "wake.sock", {"ping": True})
    assert ping1.get("guarded_project_note") == "v1"
    moved = app.dir / ".state/session-contract-moved"
    shutil.move(str(app.dir / ".state/session-contract"), str(moved))
    try:
        ping2 = _rpc(app.dir / "wake.sock", {"ping": True})
        assert "guarded_project_note" not in ping2
    finally:
        shutil.move(str(moved), str(app.dir / ".state/session-contract"))
