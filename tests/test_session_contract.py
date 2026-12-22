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
