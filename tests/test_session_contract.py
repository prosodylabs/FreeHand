"""Local writer state transitions. Socket-level privacy also runs in test_phonechat."""
import json
import sys

import pytest

from freehand.session_contract import SessionContract, CAPABILITIES

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux writer lock")
BIND = dict(project_id="project", ownership_revision=1)
KEY = "a" * 32


def idle():
    return dict(readiness="idle", busy=False, pending=0, draft=True)


def call(writer, op, **args):
    return writer.receive(dict(version=2, session_id=writer.sid, op="session." + op, **args))


@pytest.fixture
def writer(tmp_path):
    w = SessionContract(tmp_path, idle)
    try:
        yield w
    finally:
        w.close()


def test_private_owner_receipt_idempotency_and_interrupt(writer):
    assert all(CAPABILITIES[k] for k in "attach submit lookup observe inspect control recover enrol release".split())
    assert call(writer, "lookup", requestId=KEY)["state"] == "absent"
    req = dict(requestId=KEY, kind="owner_turn", text="private-message-body", metadata={"test": 1})
    receipt = call(writer, "submit", **req)
    assert receipt["state"] == "delivered" and receipt == call(writer, "submit", **req)
    assert call(writer, "submit", **dict(req, text="other"))["error"] == "request_conflict"
    for bad in ("A" * 32, "a" * 31, True):
        assert not call(writer, "submit", **dict(req, requestId=bad))["ok"]
    assert call(writer, "control", action="enrol", brief="a", **BIND)["error"] == "unsettled"
    turn = writer.take()
    assert turn.text == "private-message-body" and writer.take() is None
    assert call(writer, "control", action="interrupt")["interrupt_requested"]
    writer.finish(turn, False)
    state = call(writer, "inspect")
    assert state["last_turn_result"] == "failed" and state["can_start_turn"] and state["has_draft"]
    assert call(writer, "lookup", requestId=KEY)["state"] == "failed"
    assert "private-message-body" not in json.dumps(call(writer, "observe", after_seq=0))


def test_claimed_is_safe_started_requires_reconciliation(writer, tmp_path):
    with pytest.raises(BlockingIOError):
        SessionContract(tmp_path, idle)
    call(writer, "control", action="enrol", brief="shared", **BIND)
    call(writer, "submit", requestId=KEY, kind="work_event", text="review", **BIND)
    assert writer.claim() == KEY
    writer.close()
    w = SessionContract(tmp_path, idle)
    assert w.take() is not None
    w.close()
    w = SessionContract(tmp_path, idle)
    try:
        assert w.take() is None
        assert call(w, "recover")["recovery_required"] == KEY
        assert call(w, "control", action="release", settled=True, **BIND)["error"] == "unsettled"
        assert call(w, "recover", requestId=KEY, outcome="completed", **BIND)["ok"]
        assert call(w, "lookup", requestId=KEY)["state"] == "completed"
        assert call(w, "control", action="release", settled=False, **BIND)["error"] == "unsettled"
        assert call(w, "control", action="release", settled=True, **BIND)["ok"]
    finally:
        w.close()


def test_gap_and_unavailable_history(writer, tmp_path, monkeypatch):
    monkeypatch.setattr("freehand.session_contract.RETAIN", 2)
    call(writer, "control", action="enrol", brief="shared", **BIND)
    for action in ("pause", "resume", "pause"):
        assert call(writer, "control", action=action, **BIND)["ok"]
    gap = call(writer, "observe", after_seq=0)
    assert gap["gap"] and gap["earliest_seq"] == 3 and gap["snapshot"]["event_seq"] == 4
    assert [e["seq"] for e in call(writer, "observe", after_seq=2)["events"]] == [3, 4]
    writer.close()
    (tmp_path / ".state/session-contract/ledger.sqlite3").write_bytes(b"truncated")
    w = SessionContract(tmp_path, idle)
    try:
        assert call(w, "lookup", requestId=KEY)["state"] == "unknown"
        assert not call(w, "submit", requestId=KEY, kind="owner_turn", text="never")["ok"]
    finally:
        w.close()


def test_release_checks_external_holds_and_binding(writer):
    assert call(writer, "control", action="enrol", brief="public", **BIND)["ok"]
    writer.inspect = lambda: dict(idle(), outstanding_tools=1)
    assert call(writer, "control", action="release", settled=True, **BIND)["error"] == "unsettled"
    writer.inspect = lambda: dict(idle(), unresolved_effects=True)
    assert call(writer, "control", action="release", settled=True, **BIND)["error"] == "unsettled"
    assert not call(writer, "inspect")["can_start_turn"]
    assert call(writer, "control", action="detach", **BIND)["ok"]
    assert not call(writer, "control", action="pause", **dict(BIND, project_id="elsewhere"))["ok"]


def test_session_model_and_zero_token_set_model_contract(tmp_path):
    assert CAPABILITIES["model_switch"] is True
    state = {"model": "google/gemini-4-neon", "route": "google", "reasoning_effort": "xhigh", "calls": 0}
    notified = []

    def get_model():
        return dict(state, provider="openai-chat", connection_id="neon", efforts=["low", "medium", "high", "xhigh"],
                    subscription=True, paid_fallback=False, available_models=[])

    def set_model(model, effort, allow_paid, persist_default):
        if model == "google/gemini-4-argon" and not allow_paid:
            raise ValueError("Paid fallback route is disallowed.")
        state["model"] = model
        state["route"] = "local" if model == "qwen4-35b-a3b" else "kaya"
        state["reasoning_effort"] = effort
        state["calls"] += 1
        return get_model()

    w = SessionContract(tmp_path, idle, notify=lambda: notified.append(1),
                        get_model=get_model, set_model=set_model)
    try:
        info = call(w, "model")
        assert info["ok"] and info["model"] == "google/gemini-4-neon" and info["route"] == "google"
        assert call(w, "set_model", model="google/gemini-4-argon")["error"] == "Paid fallback route is disallowed."
        # Busy session refuses switch; quota-waiting session allows switching to full local!
        w.inspect = lambda: dict(idle(), busy=True)
        assert call(w, "set_model", model="qwen4-35b-a3b")["error"] == "unsettled"
        w.inspect = lambda: dict(idle(), waiting_capacity=True)
        switched = call(w, "set_model", model="qwen4-35b-a3b")
        assert switched["ok"] and switched["model"] == "qwen4-35b-a3b" and switched["route"] == "local"
        assert state["calls"] == 1 and len(notified) == 1
        events = call(w, "observe", after_seq=0)["events"]
        assert events[-1]["kind"] == "model_changed" and events[-1]["cause"] == "qwen4-35b-a3b"
        # Existing inspect snapshot remains strictly unchanged (no extra top-level keys).
        w.inspect = idle
        snap = call(w, "inspect")
        assert snap["ok"] and "model" not in snap and snap["can_start_turn"] is True
    finally:
        w.close()


def test_apply_model_switches_gemini_openai_local_kaya_zero_tokens(tmp_path, monkeypatch):
    from freehand import connections, session
    from freehand.runtime.agent import Agent

    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path / "fh"))
    settings = {
        "active_connection": "neon",
        "provider": "openai-chat",
        "api_base": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "auth": "api_key",
        "subscription_route": "neon",
        "model": "google/gemini-4-neon",
        "connections": {
            "neon": {"name": "Neon", "config": {"provider": "openai-chat", "api_base": "https://openrouter.ai/api/v1",
                                                "api_key_env": "OPENROUTER_API_KEY",
                                                "auth": "api_key", "subscription_route": "neon",
                                                "model": "google/gemini-4-neon"}, "models": []},
            "astra": {"name": "Astra", "config": {"provider": "openai-responses", "api_base": "https://api.openai.com/v1",
                                                  "auth": "chatgpt", "subscription_route": "astra",
                                                  "model": "gpt-6.3-astra"}, "models": []},
            "gw": {"name": "Athena & Kaya", "config": {"provider": "openai-chat", "api_base": "http://127.0.0.1:8010/v1",
                                                       "auth": "none", "model": "qwen4-35b-a3b"},
                   "models": ["qwen4-35b-a3b", "deepseek-v4.1-flash"]},
            "or": {"name": "OpenRouter", "config": {"provider": "openai-chat", "api_base": "https://openrouter.ai/api/v1",
                                                    "auth": "api_key", "model": "google/gemini-4-argon"},
                   "models": ["google/gemini-4-argon"]},
        },
        "model_menu": {
            "google/gemini-4-neon": {"connection": "neon", "label": "Neon", "route": "google"},
            "gpt-6.3-astra": {"connection": "astra", "label": "Astra 6.3", "route": "openai"},
            "qwen4-35b-a3b": {"connection": "gw", "label": "Qwen 4", "route": "local"},
            "deepseek-v4.1-flash": {"connection": "gw", "label": "DeepSeek", "route": "kaya"},
            "google/gemini-4-argon": {"connection": "or", "label": "Argon", "route": "openrouter"},
        },
    }
    session.write_settings(settings)
    work = tmp_path / "work"
    work.mkdir()
    sdir = session.create(work, interactive=True, project=False)
    agent = Agent(sdir)
    agent.meta["quota_resume_at"] = 9999999999.0
    before_settings = session.settings_path().read_text(encoding="utf-8")

    # Paid OpenRouter route blocked by default.
    with pytest.raises(Exception, match="Paid fallback"):
        connections.apply_model(agent, "google/gemini-4-argon")

    # Deterministic zero-token switch across all 4 native families: OpenAI -> Local -> Kaya -> Gemini.
    for target, expected_route, expected_provider in [
        ("gpt-6.3-astra", "openai", "openai-responses"),
        ("qwen4-35b-a3b", "local", "openai-chat"),
        ("deepseek-v4.1-flash", "kaya", "openai-chat"),
        ("google/gemini-4-neon", "google", "openai-chat"),
    ]:
        info = connections.apply_model(agent, target, persist_default=False)
        assert info["model"] == target
        assert info["route"] == expected_route
        assert info["provider"] == expected_provider
        assert info["paid_fallback"] is False
        disk = json.loads((sdir / "config.json").read_text(encoding="utf-8"))
        assert disk["model"] == target and disk["openrouter_credits"] is False and disk["max_fallback_usd"] == 0
    assert "quota_resume_at" not in agent.meta
    assert session.settings_path().read_text(encoding="utf-8") == before_settings


def test_new_config_routes_non_openrouter_models_from_model_menu_when_openrouter_active(tmp_path, monkeypatch):
    from freehand import session

    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path / "fh"))
    settings = {
        "active_connection": "or",
        "provider": "openai-chat",
        "api_base": "https://openrouter.ai/api/v1",
        "auth": "api_key",
        "model": "google/gemini-4-argon",
        "connections": {
            "neon": {"name": "Neon", "config": {"provider": "openai-chat", "api_base": "https://openrouter.ai/api/v1",
                                                "api_key_env": "OPENROUTER_API_KEY",
                                                "auth": "api_key", "subscription_route": "neon",
                                                "model": "google/gemini-4-neon"}, "models": []},
            "astra": {"name": "Astra", "config": {"provider": "openai-responses", "api_base": "https://api.openai.com/v1",
                                                  "auth": "chatgpt", "subscription_route": "astra",
                                                  "model": "gpt-6.3-astra"}, "models": []},
            "gw": {"name": "Athena & Kaya", "config": {"provider": "openai-chat", "api_base": "http://127.0.0.1:8010/v1",
                                                       "auth": "none", "model": "qwen4-35b-a3b"},
                   "models": ["qwen4-35b-a3b", "deepseek-v4.1-flash"]},
            "or": {"name": "OpenRouter", "config": {"provider": "openai-chat", "api_base": "https://openrouter.ai/api/v1",
                                                    "auth": "api_key", "model": "google/gemini-4-argon"},
                   "models": ["google/gemini-4-argon"]},
        },
        "model_menu": {
            "google/gemini-4-neon": {"connection": "neon", "label": "Neon", "route": "google"},
            "gpt-6.3-astra": {"connection": "astra", "label": "Astra 6.3", "route": "openai"},
            "qwen4-35b-a3b": {"connection": "gw", "label": "Qwen 4", "route": "local"},
            "deepseek-v4.1-flash": {"connection": "gw", "label": "DeepSeek", "route": "kaya"},
            "google/gemini-4-argon": {"connection": "or", "label": "Argon", "route": "openrouter"},
        },
    }
    session.write_settings(settings)
    for model_id, expected_conn, expected_sub in [
        ("google/gemini-4-neon", "neon", "neon"),
        ("gpt-6.3-astra", "astra", "astra"),
        ("qwen4-35b-a3b", "gw", None),
        ("deepseek-v4.1-flash", "gw", None),
    ]:
        cfg = session.new_config(tmp_path, interactive=False, overrides={"model": model_id, "openrouter_credits": False})
        assert cfg["connection_id"] == expected_conn
        assert cfg.get("subscription_route") == expected_sub


def test_session_inspect_surfaces_quota_pause_fields_only_when_waiting(tmp_path):
    w = SessionContract(tmp_path, idle)
    try:
        # Normal idle snapshot has no extra quota keys.
        base = call(w, "inspect")
        assert base["ok"] and base["waiting_capacity"] is False
        assert not ({"quota_paused", "quota_reset_at", "quota_reason", "quota_plan"} & set(base))

        # When waiting_capacity / quota_paused is active, surface structured quota metadata.
        w.inspect = lambda: dict(
            idle(),
            waiting_capacity=True,
            quota_paused=True,
            quota_reset_at="2026-12-24T10:15:16Z",
            quota_reason="Antigravity Gemini quota exhausted. Paused until 24 Dec 18:15:16 AWST.",
            quota_plan="Antigravity Gemini",
        )
        paused = call(w, "inspect")
        assert paused["ok"] and paused["state"] == "waiting_capacity"
        assert paused["waiting_capacity"] is True
        assert paused["quota_paused"] is True
        assert paused["quota_reset_at"] == "2026-12-24T10:15:16Z"
        assert "Antigravity Gemini quota exhausted" in paused["quota_reason"]
        assert paused["quota_plan"] == "Antigravity Gemini"
    finally:
        w.close()

