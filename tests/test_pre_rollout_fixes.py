"""Regression tests for pre-rollout fixes (a) rollback, (b) ACP gate, and (c) scope veto."""
from __future__ import annotations

import json
import sys
import tempfile

import pytest

from fakes import FakeResponses, call, say
from freehand import coordinator, session, ui, wake
from freehand.runtime import subscriptions
from repl_driver import Driver, wait_until

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="coordinator contract requires a writer lock")
BIND = dict(project_id="sample-team", ownership_revision=3)
CHECK = "[coordination · pre-yield]"


def _control(app, action, **args):
    writer = app._wake_server.contract
    res = writer.receive(dict(session_id=app.dir.name, version=2, op="session.control", action=action, **BIND, **args))
    assert res["ok"], str(res)


def _enable(app):
    path = app.dir / ".state/coordinator.json"
    path.write_text(json.dumps(dict(version=1, session_id=app.dir.name, **BIND)))
    path.chmod(0o600)
    return path


def _receipt(d, key):
    return json.loads((d / ".state/wake-receipts" / f"{key}.json").read_text())


@pytest.fixture
def terminal(tmp_path, monkeypatch, request):
    home = tempfile.TemporaryDirectory()
    request.addfinalizer(home.cleanup)
    monkeypatch.setenv("FREEHAND_HOME", home.name)
    monkeypatch.setenv("FREEHAND_PHONE_CHAT", "1")
    monkeypatch.setattr(session, "auto_titles", lambda: False)
    monkeypatch.setattr(ui, "WARM", False)
    monkeypatch.setattr(ui, "_models_seen", {})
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


def test_a_transcript_edit_400_rollback_preserves_batched_wakes(terminal, monkeypatch):
    """(a) HTTP 400 rollback after a history edit must NOT drop batched wakes or falsely complete them."""
    from freehand.runtime.agent import ModelError
    accepted_inputs: list[str] = []

    drv, srv = terminal([[say("Seed done.")], [say("Handled batch.")]])
    app = drv.app
    _control(app, "enrol", brief="Test mission")
    _enable(app)
    drv.turn("Continue the project")
    assert len(srv.requests) == 1

    # Edit saved transcript.json to inject a bad item before the wake burst arrives.
    tpath = app.dir / "transcript.json"
    saved = json.loads(tpath.read_text())
    saved["items"].append({"role": "user", "content": [{"type": "input_text", "text": "EDITED_BAD_HISTORY"}]})
    tpath.write_text(json.dumps(saved))

    # Reject the edited transcript with HTTP 400 once, then accept the retry.
    orig_call = app.agent.call_model

    def flaky_call():
        if "EDITED_BAD_HISTORY" in json.dumps(app.agent.items):
            raise ModelError(400, '{"error":{"message":"invalid transcript item"}}')
        accepted_inputs.append(json.dumps(app.agent.items))
        return orig_call()

    monkeypatch.setattr(app.agent, "call_model", flaky_call)

    # Save 4 tracked wakes durably and let one batched turn consume them.
    keys = [f"{i:032x}" for i in range(1, 5)]
    inbox = app.dir / ".state/wakes"
    with app.queue_lock:
        for i, key in enumerate(keys, 1):
            app._wake_pending.append(
                wake.Notice("worker", f"batched-result-{i}", wake_id=key).save(inbox)
            )
    app._recover_wakes()
    wait_until(lambda: _receipt(app.dir, keys[0])["state"] in ("completed", "failed"), 10)
    drv.wait_idle()

    # The accepted retry must carry ALL 4 batched wakes and mark all 4 completed.
    assert accepted_inputs, "completed without any accepted retry request"
    payload = accepted_inputs[-1]
    for i in range(1, 5):
        assert f"batched-result-{i}" in payload, f"batched-result-{i} missing from accepted retry"
    for key in keys:
        assert _receipt(app.dir, key)["state"] == "completed"


@pytest.mark.parametrize("model", ["google/gemini-4-neon", "google/gemini-helium"])
def test_b_acp_route_gates_off_pre_yield_mission_check(terminal, model):
    """(b) Enrolled Neon/Helium ACP routes must NOT arm the pre-yield mission check."""
    drv, _ = terminal([])
    app = drv.app
    _control(app, "enrol", brief="Test mission")
    _enable(app)
    app.agent.cfg.update(
        subscription_route="neon",
        model=model,
        provider="openai-chat",
        auth="api_key",
        api_base=subscriptions.OPENROUTER,
        api_key_env=subscriptions.KEY,
        agy_transport="acp",
    )
    assert subscriptions.route(app.agent.cfg) == "neon"
    assert not app._batch_enabled()
    app._arm_mission_check(app.agent, "Continue the project", None)
    assert app.agent.mission_check is None


@pytest.mark.parametrize("text", [
    "Never continue the project.",
    "Continue for two steps.",
    "Continue for three turns.",
])
def test_c_scope_veto_patterns_suppress_check(text):
    """(c) Scope veto must catch 'never' and word-number step bounds."""
    assert coordinator.limited(text)
    assert not coordinator.continuing(text)


def test_c_scope_veto_persists_across_reopen_and_managed_owner_turn(terminal):
    """(c) 'Stop. Do not continue.' persists across reopen and suppresses managed work_event."""
    drv, srv = terminal([[say("Stopped.")]])
    app = drv.app
    d = app.dir
    _control(app, "enrol", brief="Test mission")
    _enable(app)
    drv.turn("Stop. Do not continue.")
    assert app._mission_hold is True
    drv.quit()

    # Reopen the same session directory and confirm mission_hold persisted.
    drv2, srv2 = terminal([
        [call("bash", 1, command="true", description="Check", timeout_s=2)],
        [say("Done.")],
    ], resume=d)
    app2 = drv2.app
    _enable(app2)
    assert app2._mission_hold is True
    res = wake.send_wake(d, "worker-after-reopen", source="worker", wake_id="1" * 32)
    assert res["ok"]
    wait_until(lambda: _receipt(d, "1" * 32)["state"] == "completed", 6)
    drv2.wait_idle()
    assert CHECK not in str(srv2.requests)

    # Managed owner_turn stop suppresses subsequent managed work_event check.
    writer = app2._wake_server.contract
    assert writer.receive(dict(session_id=d.name, version=2, op="session.submit",
                               requestId="2" * 32, kind="owner_turn",
                               text="Stop. Do not continue.", **BIND))["ok"]
    wait_until(lambda: app2.turns_started >= 2 and not app2.busy, 6)
    assert app2._mission_hold is True
    assert writer.receive(dict(session_id=d.name, version=2, op="session.submit",
                               requestId="3" * 32, kind="work_event",
                               text="Worker returned.", **BIND))["ok"]
    wait_until(lambda: app2.turns_started >= 3 and not app2.busy, 6)
    assert CHECK not in str(srv2.requests)
