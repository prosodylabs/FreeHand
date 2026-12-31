"""Offline regressions for bounded, redaction-safe per-turn activity."""
from __future__ import annotations

import collections
import json
import os
import queue
import stat
import threading
import uuid
from pathlib import Path
from unittest.mock import Mock

import pytest

from freehand.runtime import agent as runtime_agent, live_turn, neon_acp


def _activity(root: Path, **kwargs) -> live_turn.TurnActivity:
    return live_turn.TurnActivity(root, **kwargs)


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _new_id() -> str:
    return uuid.uuid4().hex


def test_activity_allowlist_redacts_raw_provider_material_and_is_private(tmp_path):
    activity = _activity(tmp_path)
    activity.start()
    secret = "sk-abcdefghijklmnopqrstuvwxyz"
    occurrence = _new_id()
    activity.operation(occurrence, "execute", command=(
        f"git status && echo {secret} > /private/file # https://example.invalid/{secret}"
    ))
    activity.operation(_new_id(), "read", command="cat /private/secret")
    activity.update(occurrence, status="failed", result_code=7)
    activity.finish("failed")
    text = activity.path.read_text() + activity.history_path.read_text()
    assert secret not in text and "/private" not in text and "example.invalid" not in text
    assert "rawInput" not in text and "raw output" not in text
    assert stat.S_IMODE(activity.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(activity.history_path.stat().st_mode) == 0o600
    data = _read(activity.path)
    assert data["schema"] == live_turn.ACTIVITY_SCHEMA
    assert data["ops"][0]["call_id"] == occurrence
    assert data["ops"][0]["verb"] == "bash" and data["ops"][0]["subcommand"] is None
    assert data["ops"][0]["purpose"] == "Running command"
    assert data["ops"][0]["result_code"] == 7
    assert data["counts"]["failed"] == 1
    assert len(data["summary"].encode()) <= live_turn.MAX_SUMMARY_BYTES


def test_activity_command_allowlist_and_shell_fail_closed():
    safe = ["git status", "git diff", "pytest", "pytest -q", "python -m unittest", "cargo test"]
    for command in safe:
        verb, subcommand, _ = live_turn.classify_command(command)
        assert verb in {"git", "pytest", "python", "cargo"}
        assert subcommand in {None, "status", "diff", "unittest", "test"}
    unsafe = ["git status && echo secret", "pytest; rm -rf /tmp/x", "echo $(cat /tmp/x)",
              "pytest > /tmp/out", "unknown --secret", "git status /private/path", "echo `id`",
              "echo $HOME", "pytest test_*.py"]
    for command in unsafe:
        assert live_turn.classify_command(command) == ("bash", None, "Running command")


def test_activity_ring_and_byte_caps_preserve_monotonic_counts(tmp_path):
    activity = _activity(tmp_path)
    activity.start()
    for _ in range(100):
        occurrence = _new_id()
        activity.operation(occurrence, "read")
        activity.update(occurrence, status="completed")
    activity.operation(_new_id(), "read")
    activity.finish()
    raw = activity.path.read_bytes()
    data = json.loads(raw)
    assert len(raw) <= live_turn.ACTIVITY_MAX_JSON_BYTES
    assert len(data["ops"]) <= live_turn.ACTIVITY_SHOWN_OPS
    assert data["counts"]["total"] == 101
    assert data["counts"]["shown"] == len(data["ops"])
    assert data["counts"]["truncated"] is True
    assert all(len(op["call_id"]) == 32 for op in data["ops"])
    assert activity.history_path.stat().st_size <= live_turn.ACTIVITY_HISTORY_BYTES


def test_activity_terminal_update_never_resurrects_and_late_dropped_update_is_ignored(tmp_path):
    activity = _activity(tmp_path)
    activity.start()
    first = _new_id()
    activity.operation(first, "read")
    activity.update(first, status="completed")
    activity.update(first, status="running")
    activity.update(first, status="failed")
    for _ in range(100):
        activity.operation(_new_id(), "read")
    activity.update(first, status="running")
    activity.finish()
    data = _read(activity.path)
    assert data["counts"]["failed"] == 0
    assert all(op["status"] != "running" for op in data["ops"])


def test_activity_final_states_do_not_claim_success(tmp_path):
    for state in ("failed", "cancelled", "interrupted"):
        activity = _activity(tmp_path / state)
        activity.start()
        occurrence = _new_id()
        activity.operation(occurrence, "read")
        summary = activity.finish(state)
        data = _read(activity.path)
        assert data["state"] == state
        assert summary["state"] == state
        assert summary["counts"]["failed"] == 0
        assert summary["counts"]["cancelled"] == (1 if state == "cancelled" else 0)
        expected = {"failed": "unknown", "cancelled": "cancelled", "interrupted": "interrupted"}[state]
        assert data["ops"][0]["status"] == expected
        assert "final" not in summary["summary"].lower()
        history = _read(activity.history_path)
        assert history["summaries"][-1]["schema"] == live_turn.ACTIVITY_SUMMARY_SCHEMA


def test_activity_history_is_bounded_and_reloadable(tmp_path):
    for _ in range(80):
        activity = _activity(tmp_path)
        activity.start()
        activity.operation(_new_id(), "read")
        activity.finish()
    history = _read(activity.history_path)
    assert len(history["summaries"]) <= live_turn.ACTIVITY_HISTORY
    assert activity.history_path.stat().st_size <= live_turn.ACTIVITY_HISTORY_BYTES
    reloaded = _activity(tmp_path)
    assert len(reloaded._history) == len(history["summaries"])


def test_activity_does_not_change_live_schema_or_model_context(tmp_path):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    owner.turn_activity.operation(_new_id(), "read")
    live = _read(owner.live_turn.path)
    assert set(live) == {"schema", "session_id", "seq", "active", "started_at", "updated_at", "request_id",
                         "progress", "text", "tool_summary", "active_tool"}
    assert "activity" not in live and "ops" not in live
    assert all("activity" not in json.dumps(item) for item in owner.items)
    assert owner.turn_activity.path.exists()
    owner.finish_live_turn()


def _acp_client(root: Path, messages: list[dict]):
    client = neon_acp.Client.__new__(neon_acp.Client)
    client.identity = neon_acp.WorkerKey(str(root), None, str(root), None, False, True, "")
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


def _acp_update(update_kind: str, **fields) -> dict:
    return {"method": "session/update", "params": {"sessionId": "cid", "update": {
        "sessionUpdate": update_kind, **fields}}}


def _stub_child(monkeypatch):
    monkeypatch.setattr(neon_acp, "_ChildProgress", lambda *args, **kwargs: Mock(
        has_running_child=lambda: False, steps={}, active_wait=lambda *args, **kwargs: (0, None)))


def test_acp_reused_raw_id_across_prompts_creates_two_occurrences(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    client = _acp_client(tmp_path, [
        _acp_update("tool_call", toolCallId="one", kind="read", title="Read private", status="in_progress"),
        _acp_update("tool_call_update", toolCallId="one", status="completed"),
        {"id": 1, "result": {"stopReason": "end_turn"}},
    ])
    _stub_child(monkeypatch)
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    assert owner._acp_prompt_serial == 1
    client.inbox = queue.Queue()
    for message in [
        _acp_update("tool_call", toolCallId="one", kind="read", title="Read private", status="in_progress"),
        _acp_update("tool_call_update", toolCallId="one", status="completed"),
        {"id": 2, "result": {"stopReason": "end_turn"}},
    ]:
        client.inbox.put(message)
    client.inbox.put(None)
    client.prompt(owner, [{"type": "text", "text": "continuation"}])
    assert owner._acp_prompt_serial == 2
    activity = _read(owner.turn_activity.path)
    assert activity["counts"]["total"] == 2
    assert len({op["call_id"] for op in activity["ops"]}) == 2
    assert "one" not in json.dumps(activity)
    owner.finish_live_turn()


def test_acp_steered_continuation_reuses_raw_id_as_two_live_occurrences(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    owner.cfg.update(stream_idle_timeout_ms=1000, acp_active_wait_max_s=0)
    receipt = tmp_path / "wake.receipt"
    sent_wake = [("continuation", receipt)]
    owner.take_acp_wake = lambda: sent_wake.pop(0) if sent_wake else None
    client = _acp_client(tmp_path, [])
    _stub_child(monkeypatch)

    def send(**message):
        if message.get("method") != "session/prompt":
            return
        if message["id"] == 1:
            client.inbox.put(_acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"))
        elif message["id"] == 2:
            client.inbox.put(_acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"))
            client.inbox.put(_acp_update("tool_call_update", toolCallId="one", status="completed"))
            client.inbox.put({"id": 2, "result": {"stopReason": "end_turn"}})
            client.inbox.put({"id": 1, "result": {"stopReason": "end_turn"}})

    client._send = send
    client.inbox = queue.Queue()
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    assert owner._acp_prompt_serial == 2
    live = _read(owner.live_turn.path)
    assert live["tool_summary"] == "Read 2 files"
    activity = _read(owner.turn_activity.path)
    assert activity["counts"]["total"] == 2
    assert len({op["call_id"] for op in activity["ops"]}) == 2
    assert "one" not in json.dumps(activity)
    journal = [json.loads(line) for line in (tmp_path / "log" / "journal.jsonl").read_text().splitlines()]
    tools = [entry for entry in journal if entry["kind"] == "agy_tool"]
    assert len(tools) == 2 and len({entry["id"] for entry in tools}) == 2
    activity_ids = {op["call_id"] for op in activity["ops"]}
    assert activity_ids == {entry["id"] for entry in tools}
    owner.finish_live_turn()


def test_acp_late_terminal_update_does_not_resurrect(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    client = _acp_client(tmp_path, [
        _acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"),
        _acp_update("tool_call_update", toolCallId="one", status="completed"),
        _acp_update("tool_call_update", toolCallId="one", status="in_progress"),
        {"id": 1, "result": {"stopReason": "end_turn"}},
    ])
    _stub_child(monkeypatch)
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    activity = _read(owner.turn_activity.path)
    assert activity["counts"]["total"] == 1
    assert activity["ops"][0]["status"] == "completed"
    owner.finish_live_turn()


def test_native_bash_activity_uses_real_exit_code_and_redacts_command(tmp_path):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    secret = "sk-abcdefghijklmnopqrstuvwxyz"
    occurrence = _new_id()
    command = f"echo {secret} > /private/out && false"
    owner._activity_operation(occurrence, "execute", command)
    owner._activity_update(occurrence, "failed", 2)
    owner.finish_live_turn()
    text = owner.turn_activity.path.read_text() + owner.turn_activity.history_path.read_text()
    assert secret not in text and "/private" not in text and "echo" not in text
    data = _read(owner.turn_activity.path)
    assert data["ops"][0]["result_code"] == 2
    assert data["ops"][0]["status"] == "failed"
    assert data["counts"]["failed"] == 1


def test_native_live_and_activity_share_occurrence_ids(tmp_path):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    first = uuid.uuid4().hex
    second = uuid.uuid4().hex
    owner._live_native_calls["bash"] = [first, second]
    owner._activity_operation(first, "execute", "git status")
    owner._activity_operation(second, "execute", "pytest -q")
    owner._activity_update(first, "completed", 0)
    owner._activity_update(second, "failed", 1)
    data = _read(owner.turn_activity.path)
    assert [op["call_id"] for op in data["ops"]] == [first, second]
    assert data["ops"][0]["result_code"] == 0
    assert data["ops"][1]["result_code"] == 1
    owner.finish_live_turn()


def test_live_preview_refuses_late_terminal_update(tmp_path):
    publisher = live_turn.LiveTurn(tmp_path)
    publisher.start("request")
    occurrence = _new_id()
    publisher.tool(occurrence, {"tool_kind": "read", "status": "completed"})
    publisher.tool(occurrence, {"tool_kind": "read", "status": "in_progress"})
    data = _read(publisher.path)
    assert data["tool_summary"] == "Read 1 file"
    assert data["active_tool"] is None
    publisher.finish()


def test_activity_unknown_bash_result_does_not_claim_success(tmp_path):
    activity = _activity(tmp_path)
    activity.start()
    occurrence = _new_id()
    activity.operation(occurrence, "execute", command="pytest")
    activity.update(occurrence, status="unknown")
    activity.finish("failed")
    data = _read(activity.path)
    assert data["ops"][0]["status"] == "unknown"
    assert data["ops"][0]["result_code"] is None
    assert data["counts"]["failed"] == 0


def test_acp_terminal_update_uses_opaque_activity_occurrence(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    client = _acp_client(tmp_path, [
        _acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"),
        _acp_update("tool_call_update", toolCallId="one", status="completed"),
        {"id": 1, "result": {"stopReason": "end_turn"}},
    ])
    _stub_child(monkeypatch)
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    data = _read(owner.turn_activity.path)
    assert data["counts"]["total"] == 1
    assert data["ops"][0]["status"] == "completed"
    assert data["ops"][0]["call_id"] == owner._acp_prompt_evidence["tools"][0]["_acp_id"]
    owner.finish_live_turn()


def test_activity_parallel_operations_have_independent_monotonic_durations(tmp_path):
    now = [100.0]
    activity = _activity(tmp_path, mono_clock=lambda: now[0])
    activity.start()
    first = _new_id()
    second = _new_id()
    activity.operation(first, "read")
    activity.operation(second, "read")
    now[0] = 100.5
    activity.update(first, status="completed")
    now[0] = 102.0
    activity.update(second, status="failed")
    data = _read(activity.path)
    by_id = {op["call_id"]: op for op in data["ops"]}
    assert by_id[first]["duration_ms"] == 500
    assert by_id[second]["duration_ms"] == 2000
    assert data["counts"]["failed"] == 1
    activity.finish()


def test_activity_summary_and_counts_match_persisted_schema(tmp_path):
    activity = _activity(tmp_path)
    activity.start()
    activity.operation(_new_id(), "read")
    summary = activity.finish()
    assert set(summary["counts"]) == {"total", "shown", "failed", "cancelled", "truncated"}
    assert summary["summary"] == "1 operation · 0s"
    history = _read(activity.history_path)
    assert live_turn.TurnActivity._valid_summary(history["summaries"][-1])


def test_acp_update_only_in_new_dispatch_cannot_resurrect_terminal_occurrence(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    client = _acp_client(tmp_path, [
        _acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"),
        _acp_update("tool_call_update", toolCallId="one", status="completed"),
        {"id": 1, "result": {"stopReason": "end_turn"}},
    ])
    _stub_child(monkeypatch)
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    first_count = _read(owner.turn_activity.path)["counts"]["total"]
    client.inbox = queue.Queue()
    for message in [
        _acp_update("tool_call_update", toolCallId="one", status="in_progress"),
        {"id": 2, "result": {"stopReason": "end_turn"}},
    ]:
        client.inbox.put(message)
    client.inbox.put(None)
    client.prompt(owner, [{"type": "text", "text": "continuation"}])
    assert _read(owner.turn_activity.path)["counts"]["total"] == first_count
    assert _read(owner.turn_activity.path)["ops"][0]["status"] == "completed"
    owner.finish_live_turn()


def test_acp_new_tool_call_in_continuation_creates_distinct_occurrence(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    client = _acp_client(tmp_path, [
        _acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"),
        _acp_update("tool_call_update", toolCallId="one", status="completed"),
        {"id": 1, "result": {"stopReason": "end_turn"}},
    ])
    _stub_child(monkeypatch)
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    first_id = _read(owner.turn_activity.path)["ops"][0]["call_id"]
    client.inbox = queue.Queue()
    for message in [
        _acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"),
        _acp_update("tool_call_update", toolCallId="one", status="completed"),
        {"id": 2, "result": {"stopReason": "end_turn"}},
    ]:
        client.inbox.put(message)
    client.inbox.put(None)
    client.prompt(owner, [{"type": "text", "text": "continuation"}])
    data = _read(owner.turn_activity.path)
    assert data["counts"]["total"] == 2
    assert len({op["call_id"] for op in data["ops"]}) == 2
    assert first_id in {op["call_id"] for op in data["ops"]}
    owner.finish_live_turn()


def test_activity_final_summary_uses_turn_state_not_snapshot_timestamp(tmp_path):
    activity = _activity(tmp_path)
    activity.start()
    activity.operation(_new_id(), "read")
    summary = activity.finish("interrupted")
    assert summary["summary"] == "Interrupted"
    assert _read(activity.path)["summary"] == "Interrupted"


def test_activity_uses_external_session_directory_identity(tmp_path):
    owner = runtime_agent.Agent(tmp_path / "external-session")
    assert owner.turn_activity.session_id == "external-session"
    assert owner.turn_activity.session_id != owner.meta["session_id"]
    owner.observe("model_call", turn=1)
    assert _read(owner.turn_activity.path)["session_id"] == "external-session"
    owner.finish_live_turn()


def test_native_loop_records_real_bash_failure_and_external_identity(tmp_path):
    from fakes import FakeResponses, call, load_runtime, make_session, say

    server = FakeResponses([[call("bash", 1, command="exit 7")], [say("done")]])
    try:
        session = make_session(tmp_path, server.url)
        agent = load_runtime(session).Agent(session)
        assert agent.run() == 0
    finally:
        server.close()
    data = _read(session / ".state/activity.json")
    assert data["session_id"] == session.name
    assert data["ops"][0]["verb"] == "bash"
    assert data["ops"][0]["result_code"] == 7
    assert data["ops"][0]["status"] == "failed"
    assert data["counts"]["failed"] == 1
    history = _read(session / ".state/activity-history.json")
    assert history["summaries"][-1]["turn_id"] == data["turn_id"]


def test_activity_summary_matches_final_snapshot(tmp_path):
    activity = _activity(tmp_path)
    activity.start()
    occurrence = _new_id()
    activity.operation(occurrence, "read")
    activity.update(occurrence, status="failed")
    summary = activity.finish()
    snapshot = _read(activity.path)
    assert summary["summary"] == snapshot["summary"]
    assert summary["counts"] == snapshot["counts"]
    assert summary["turn_id"] == snapshot["turn_id"]


def test_non_execute_kind_does_not_parse_command_as_shell(tmp_path):
    activity = _activity(tmp_path)
    activity.start()
    occurrence = _new_id()
    activity.operation(occurrence, "read", command="pytest && echo secret")
    data = _read(activity.path)
    assert data["ops"][0]["verb"] == "read"
    assert data["ops"][0]["purpose"] == "Reading files"
    activity.finish()


def test_republished_occurrence_updates_once_without_new_total(tmp_path):
    activity = _activity(tmp_path)
    activity.start()
    occurrence = _new_id()
    activity.operation(occurrence, "read", status="in_progress")
    revision = _read(activity.path)["revision"]
    activity.operation(occurrence, "read", status="in_progress")
    data = _read(activity.path)
    assert data["counts"]["total"] == 1
    assert data["revision"] == revision + 1
    activity.operation(occurrence, "read", status="completed")
    activity.operation(occurrence, "read", status="in_progress")
    assert _read(activity.path)["ops"][0]["status"] == "completed"
    activity.finish()


def test_acp_publish_uses_same_opaque_identity_everywhere(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    client = _acp_client(tmp_path, [
        _acp_update("tool_call", toolCallId="raw-provider-id", kind="read", status="in_progress",
                    title="untrusted provider title"),
        _acp_update("tool_call_update", toolCallId="raw-provider-id", status="completed",
                    output="raw output", paths=["/private"]),
        {"id": 1, "result": {"stopReason": "end_turn"}},
    ])
    _stub_child(monkeypatch)
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    activity = _read(owner.turn_activity.path)
    live = _read(owner.live_turn.path)
    rows = [json.loads(line) for line in (tmp_path / "log/journal.jsonl").read_text().splitlines()]
    journal = [row for row in rows if row["kind"] == "agy_tool"]
    assert len(activity["ops"]) == len(journal) == 1
    identity = activity["ops"][0]["call_id"]
    assert identity != "raw-provider-id"
    assert journal[0]["id"] == identity
    assert live["tool_summary"] == "Read 1 file"
    assert "untrusted provider title" not in json.dumps(activity)
    assert "raw output" not in json.dumps(activity)
    owner.finish_live_turn()


def test_result_code_is_only_retained_for_known_bash_results(tmp_path):
    activity = _activity(tmp_path)
    activity.start()
    read = _new_id()
    activity.operation(read, "read", status="completed", result_code=7)
    unknown = _new_id()
    activity.operation(unknown, "execute", status="unknown", result_code=7)
    data = _read(activity.path)
    by_id = {op["call_id"]: op for op in data["ops"]}
    assert by_id[read]["result_code"] is None
    assert by_id[unknown]["result_code"] is None
    activity.finish()


def test_native_preview_uses_actual_tool_end_status(tmp_path):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    owner.observe("tool_start", name="bash", args={"command": "false"})
    owner.observe("tool_end", name="bash", args={"command": "false"}, result="[exit 1]", status="failed")
    data = _read(owner.live_turn.path)
    assert data["active_tool"] is None
    assert data["tool_summary"] == "Ran 1 command"
    owner.finish_live_turn()


def test_acp_ambiguous_update_only_frame_fails_closed(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    client = _acp_client(tmp_path, [
        _acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"),
        _acp_update("tool_call_update", toolCallId="one", status="completed"),
        {"id": 1, "result": {"stopReason": "end_turn"}},
    ])
    _stub_child(monkeypatch)
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    client.inbox = queue.Queue()
    for message in [
        _acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"),
        {"id": 2, "result": {"stopReason": "end_turn"}},
    ]:
        client.inbox.put(message)
    client.inbox.put(None)
    client.prompt(owner, [{"type": "text", "text": "continuation"}])
    # The second dispatch has a live occurrence. An update-only frame is ambiguous because it
    # could belong to either dispatch; do not apply it to the newer occurrence.
    client.inbox = queue.Queue()
    for message in [
        _acp_update("tool_call_update", toolCallId="one", status="completed"),
        {"id": 3, "result": {"stopReason": "end_turn"}},
    ]:
        client.inbox.put(message)
    client.inbox.put(None)
    client.prompt(owner, [{"type": "text", "text": "third"}])
    data = _read(owner.turn_activity.path)
    assert data["counts"]["total"] == 2
    assert data["ops"][-1]["status"] == "running"
    owner.finish_live_turn()


def test_activity_turn_starts_even_without_a_model_call(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    owner.finish_live_turn()
    first = _read(owner.turn_activity.history_path)["summaries"][-1]
    monkeypatch.setattr(owner, "_run_turn", lambda interactive: ("error", "failed"))
    owner._turn_outcome = "failed"
    owner.run_turn(interactive=False)
    owner.finish_live_turn()
    summaries = _read(owner.turn_activity.history_path)["summaries"]
    assert len(summaries) == 2
    assert summaries[-1]["turn_id"] != first["turn_id"]
    assert summaries[-1]["state"] == "failed"


def test_activity_atomic_write_uses_private_temp_fsync_and_replace(tmp_path, monkeypatch):
    activity = _activity(tmp_path)
    activity.start()
    replaced = []
    fsyncs = []
    real_replace = os.replace
    real_fsync = os.fsync
    def record_replace(source, destination):
        replaced.append((source, destination))
        return real_replace(source, destination)
    def record_fsync(fd):
        fsyncs.append(fd)
        return real_fsync(fd)
    monkeypatch.setattr(os, "replace", record_replace)
    monkeypatch.setattr(os, "fsync", record_fsync)
    activity.operation(_new_id(), "read")
    assert replaced and replaced[-1][1] == activity.path
    assert fsyncs
    assert stat.S_IMODE(activity.path.stat().st_mode) == 0o600
    assert not list(activity.path.parent.glob(".activity.*.tmp"))
    activity.finish()


def test_activity_byte_budget_trims_oldest_operations(monkeypatch, tmp_path):
    monkeypatch.setattr(live_turn, "ACTIVITY_MAX_JSON_BYTES", 2048)
    activity = _activity(tmp_path)
    activity.start()
    for _ in range(100):
        occurrence = _new_id()
        activity.operation(occurrence, "read")
        activity.update(occurrence, status="completed")
    activity.finish()
    raw = activity.path.read_bytes()
    data = json.loads(raw)
    assert len(raw) <= 2048
    assert data["counts"]["total"] == 100
    assert data["counts"]["shown"] == len(data["ops"])
    assert data["counts"]["truncated"] is True
    assert len(data["ops"]) <= live_turn.ACTIVITY_SHOWN_OPS


def test_native_tool_start_stays_active_and_fifo_ends_complete_once(tmp_path):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    owner.observe("tool_start", name="bash", args={"command": "one"})
    assert _read(owner.live_turn.path)["active_tool"] is not None
    owner.observe("tool_start", name="bash", args={"command": "two"})
    owner.observe("tool_end", name="bash", status="completed", result_code=0)
    owner.observe("tool_end", name="bash", status="failed", result_code=7)
    activity = _read(owner.turn_activity.path)
    assert [op["status"] for op in activity["ops"]] == ["completed", "failed"]
    assert [op["result_code"] for op in activity["ops"]] == [0, 7]
    assert _read(owner.live_turn.path)["active_tool"] is None
    owner.finish_live_turn()


def test_activity_operation_start_time_and_frozen_final_snapshot(tmp_path):
    clock = [100.0, 110.0, 110.25, 45.0]
    activity = _activity(tmp_path, mono_clock=lambda: clock[0])
    activity.start()
    occurrence = _new_id()
    clock[0] = 110.0
    activity.operation(occurrence, "read")
    clock[0] = 110.25
    activity.update(occurrence, status="completed")
    first = activity.finish()
    assert activity.snapshot()["ops"][0]["duration_ms"] == 250
    assert first["summary"] == "1 operation · 10s"
    assert activity.finish() == first
    assert activity.snapshot()["summary"] == first["summary"]
    assert _read(activity.path)["summary"] == first["summary"]
    assert _read(activity.history_path)["summaries"][-1]["summary"] == first["summary"]


def test_activity_failed_and_cancelled_counts_are_combined(tmp_path):
    activity = _activity(tmp_path)
    activity.start()
    failed = _new_id()
    activity.operation(failed, "read", status="failed")
    cancelled = _new_id()
    activity.operation(cancelled, "read")
    activity.update(cancelled, status="cancelled")
    summary = activity.finish()
    assert summary["counts"]["failed"] == 1
    assert summary["counts"]["cancelled"] == 1
    assert "1 failed" in summary["summary"] and "1 cancelled" in summary["summary"]


def test_activity_evicted_open_operations_are_not_cancelled(tmp_path):
    activity = _activity(tmp_path)
    activity.start()
    first = _new_id()
    activity.operation(first, "read", status="failed")
    for index in range(65):
        activity.operation(_new_id(), "read")
    summary = activity.finish("cancelled")
    assert summary["counts"]["failed"] == 1
    assert summary["counts"]["cancelled"] == live_turn.ACTIVITY_MAX_OPS
    assert len(activity._seen) <= live_turn.ACTIVITY_MAX_OPS


def test_activity_reverse_finish_keeps_newer_owner_detail(tmp_path):
    first = _activity(tmp_path)
    second = _activity(tmp_path)
    first.start()
    second.start()
    second_summary = second.finish()
    first_summary = first.finish()
    persisted = _read(first.path)
    history = _read(first.history_path)["summaries"]
    assert persisted["turn_id"] == second_summary["turn_id"]
    assert persisted["detail"]["available"] is True
    assert first_summary["detail"]["available"] is False
    assert [(item["turn_id"], item["detail"]["available"]) for item in history] == [
        (second_summary["turn_id"], True), (first_summary["turn_id"], False)]


def test_activity_history_reloads_under_lock_for_sequential_writers(tmp_path):
    first = _activity(tmp_path)
    second = _activity(tmp_path)
    first.start()
    second.start()
    first_summary = first.finish()
    second_summary = second.finish()
    history = _read(first.history_path)["summaries"]
    assert {first_summary["turn_id"], second_summary["turn_id"]} <= {item["turn_id"] for item in history}


def test_activity_rejects_symlinked_history_parent_and_exact_detail_types(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    actual_state = tmp_path / "actual-state"
    actual_state.mkdir()
    (root / ".state").symlink_to(actual_state, target_is_directory=True)
    history = actual_state / "activity-history.json"
    owner = _activity(root)
    owner.start()
    summary = owner.finish()
    history.write_text(json.dumps({"schema": live_turn.ACTIVITY_HISTORY_SCHEMA, "summaries": [
        dict(summary, detail={"available": 1, "revision": summary["revision"]})]}))
    assert _activity(root)._history == []
    summary["detail"]["revision"] = float(summary["revision"])
    history.write_text(json.dumps({"schema": live_turn.ACTIVITY_HISTORY_SCHEMA, "summaries": [summary]}))
    assert _activity(root)._history == []


def test_activity_final_row_binding_uses_exact_journal_offset_and_revision(tmp_path):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    owner.journal("assistant", text="intermediate")
    owner.journal("assistant", text="final")
    owner._turn_outcome = "final"
    owner._mark_activity_final_reply()
    owner.finish_live_turn()
    bindings = _read(owner.turn_activity.binding_path)["bindings"]
    assert len(bindings) == 1
    binding = bindings[0]
    raw = (tmp_path / "log" / "journal.jsonl").read_bytes()[binding["journal"]["offset"]:].splitlines(keepends=True)[0]
    assert binding["journal"]["turn"] == 0
    assert binding["journal"]["sha256"] == __import__("hashlib").sha256(raw).hexdigest()
    assert binding["revision"] == owner.turn_activity._final_summary["revision"]


def test_acp_unmatched_terminal_update_retains_no_replay_evidence(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    client = _acp_client(tmp_path, [
        _acp_update("tool_call_update", toolCallId="one", kind="edit", status="completed"),
        {"id": 1, "error": {"code": 429, "message": "quota exhausted"}},
    ])
    _stub_child(monkeypatch)
    with __import__("pytest").raises(neon_acp.ProtocolError) as caught:
        client.prompt(owner, [{"type": "text", "text": "original"}])
    assert caught.value.mutated is True
    assert caught.value.has_terminal_tool is True
    assert caught.value.tools == []
    assert _read(owner.turn_activity.path)["counts"]["total"] == 0
    owner.finish_live_turn()


def test_acp_ambiguous_reused_id_does_not_flip_latest_dispatch(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    client = _acp_client(tmp_path, [
        _acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"),
        _acp_update("agent_message_chunk", content={"type": "text", "text": "p1"}),
        {"id": 1, "result": {"stopReason": "end_turn"}},
    ])
    _stub_child(monkeypatch)
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    first = _read(owner.turn_activity.path)["ops"][0]["call_id"]
    owner.cfg.update(stream_idle_timeout_ms=1000, acp_active_wait_max_s=0)
    receipt = tmp_path / "wake.receipt"
    sent = [("wake", receipt)]
    owner.take_acp_wake = lambda: sent.pop(0) if sent else None
    client.inbox = queue.Queue()

    def send(**message):
        if message.get("method") != "session/prompt":
            return
        if message["id"] == 2:
            client.inbox.put(_acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"))
            client.inbox.put(_acp_update("tool_call_update", toolCallId="one", status="completed"))
            client.inbox.put({"id": 2, "result": {"stopReason": "end_turn"}})
            client.inbox.put(_acp_update("tool_call_update", toolCallId="one", status="failed"))
            client.inbox.put({"id": 1, "result": {"stopReason": "end_turn"}})

    client._send = send
    client.inbox = queue.Queue()
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    data = _read(owner.turn_activity.path)
    assert data["ops"][0]["call_id"] == first
    assert data["ops"][0]["status"] == "running"
    assert data["ops"][1]["status"] == "completed"
    owner.finish_live_turn()


def test_acp_warm_turn_update_cannot_revive_previous_raw_id(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    client = _acp_client(tmp_path, [
        _acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"),
        _acp_update("agent_message_chunk", content={"type": "text", "text": "answer"}),
        {"id": 1, "result": {"stopReason": "end_turn"}},
    ])
    _stub_child(monkeypatch)
    client.prompt(owner, [{"type": "text", "text": "turn-a"}])
    owner.finish_live_turn()
    owner.observe("model_call", turn=2)
    client.inbox = queue.Queue()
    for message in [
        _acp_update("tool_call_update", toolCallId="one", status="completed"),
        _acp_update("agent_message_chunk", content={"type": "text", "text": "answer-b"}),
        {"id": 2, "result": {"stopReason": "end_turn"}},
    ]:
        client.inbox.put(message)
    client.inbox.put(None)
    client.prompt(owner, [{"type": "text", "text": "turn-b"}])
    data = _read(owner.turn_activity.path)
    assert data["counts"]["total"] == 0
    assert owner.meta["tool_calls"] == 1
    owner.finish_live_turn()


def test_acp_truncated_command_classifies_generic_bash(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    command = "git status" + " " * 1990 + "&& pwd"
    client = _acp_client(tmp_path, [
        _acp_update("tool_call", toolCallId="raw-X", kind="execute", status="in_progress",
                    rawInput={"CommandLine": command}),
        {"id": 1, "result": {"stopReason": "end_turn"}},
    ])
    _stub_child(monkeypatch)
    events = []
    owner.observer = lambda kind, data: events.append((kind, data))
    client.prompt(owner, [{"type": "text", "text": "run"}])
    activity = _read(owner.turn_activity.path)
    assert activity["ops"][0]["verb"] == "bash"
    assert activity["ops"][0]["subcommand"] is None
    assert events[-1][1]["id"] != "raw-X"
    owner.finish_live_turn()


def test_activity_evicted_open_update_does_not_invent_cancellation(tmp_path):
    activity = _activity(tmp_path)
    activity.start()
    first = _new_id()
    activity.operation(first, "read", status="failed")
    evicted = []
    for index in range(65):
        occurrence = _new_id()
        evicted.append(occurrence)
        activity.operation(occurrence, "read")
    evicted_open = evicted[0]
    assert evicted_open in activity._evicted_open
    activity.update(evicted_open, status="completed")
    assert evicted_open not in activity._evicted_open
    summary = activity.finish("cancelled")
    assert summary["counts"]["failed"] == 1
    assert summary["counts"]["cancelled"] == live_turn.ACTIVITY_MAX_OPS
    assert len(activity._evicted_open) == 0


def test_activity_history_refusal_closes_generation_and_prevents_binding(tmp_path, monkeypatch):
    activity = _activity(tmp_path)
    activity.start()
    real_write = live_turn._atomic_activity_write
    def refuse_history(path, payload, **kwargs):
        if path == activity.history_path:
            raise OSError("refused")
        return real_write(path, payload, **kwargs)
    monkeypatch.setattr(live_turn, "_atomic_activity_write", refuse_history)
    first = activity.finish()
    assert activity._finished is True
    assert activity._history_published is False
    activity.bind_assistant_row({"turn": 1, "ts": 1.0}, 0, b"{}\n")
    assert not activity.binding_path.exists()
    activity.start()
    assert activity._turn_id != first["turn_id"]
    assert activity._finished is False


def test_activity_start_retires_previous_detail(tmp_path):
    activity = _activity(tmp_path)
    activity.start()
    activity.finish()
    activity.start()
    history = _read(activity.history_path)["summaries"]
    assert history[-1]["detail"]["available"] is False


def test_cancelled_bash_does_not_inherit_previous_exit_code(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    owner._last_bash_rc = 7
    occurrence = _new_id()
    owner._activity_operation(occurrence, "bash", "sleep 10")
    gate = __import__("threading").Event()
    owner.tools_gate = gate
    monkeypatch.setattr(owner, "_check_cancel", lambda: (_ for _ in ()).throw(runtime_agent.Cancelled()))
    with __import__("pytest").raises(runtime_agent.Cancelled):
        owner.tool_bash({"command": "sleep 10"}, 1)
    owner._activity_update(occurrence, "cancelled", getattr(owner, "_last_bash_rc", None))
    activity = _read(owner.turn_activity.path)
    assert activity["ops"][0]["status"] == "cancelled"
    assert activity["ops"][0]["result_code"] is None


def test_activity_binding_matches_final_not_intermediate_assistant_row(tmp_path):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    owner.journal("assistant", text="intermediate")
    owner.journal("assistant", text="final")
    owner._turn_outcome = "final"
    owner._mark_activity_final_reply()
    owner.finish_live_turn()
    bindings = _read(owner.turn_activity.binding_path)["bindings"]
    assert len(bindings) == 1
    binding = bindings[0]
    lines = (tmp_path / "log" / "journal.jsonl").read_bytes().splitlines(keepends=True)
    assert binding["journal"]["offset"] == len(lines[0])
    assert binding["journal"]["sha256"] == __import__("hashlib").sha256(lines[1]).hexdigest()


def test_acp_unique_tool_after_predecessor_end_turn_keeps_terminal_update(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    owner.cfg.update(stream_idle_timeout_ms=1000, acp_active_wait_max_s=0)
    receipt = tmp_path / "wake.receipt"
    sent = [("continuation", receipt)]
    owner.take_acp_wake = lambda: sent.pop(0) if sent else None
    client = _acp_client(tmp_path, [])
    _stub_child(monkeypatch)

    def send(**message):
        if message.get("method") != "session/prompt":
            return
        if message["id"] == 1:
            client.inbox.put(_acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"))
        elif message["id"] == 2:
            client.inbox.put({"id": 1, "result": {"stopReason": "end_turn"}})
            client.inbox.put(_acp_update("tool_call", toolCallId="two", kind="read", status="in_progress"))
            client.inbox.put(_acp_update("tool_call_update", toolCallId="two", status="failed"))
            client.inbox.put({"id": 2, "result": {"stopReason": "end_turn"}})

    client._send = send
    client.inbox = queue.Queue()
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    data = _read(owner.turn_activity.path)
    assert data["counts"]["total"] == 2
    assert [op["status"] for op in data["ops"]] == ["running", "failed"]
    assert data["counts"]["failed"] == 1
    owner.finish_live_turn()


def test_activity_late_failure_after_eviction_is_counted(tmp_path):
    activity = _activity(tmp_path)
    activity.start()
    ids = [_new_id() for _ in range(65)]
    for occurrence in ids:
        activity.operation(occurrence, "read")
    assert ids[0] in activity._evicted_open
    activity.update(ids[0], status="failed")
    summary = activity.finish("cancelled")
    assert summary["counts"]["total"] == 65
    assert summary["counts"]["failed"] == 1
    assert summary["counts"]["cancelled"] == 64


def test_activity_preconstructed_agents_leave_only_latest_detail_available(tmp_path):
    first = runtime_agent.Agent(tmp_path)
    second = runtime_agent.Agent(tmp_path)
    first.observe("model_call", turn=1)
    second.observe("model_call", turn=2)
    first_summary = first.turn_activity.finish()
    second_summary = second.turn_activity.finish()
    history = _read(first.turn_activity.history_path)["summaries"]
    by_turn = {item["turn_id"]: item for item in history}
    assert by_turn[first_summary["turn_id"]]["detail"]["available"] is False
    assert by_turn[second_summary["turn_id"]]["detail"]["available"] is True
    assert [item["detail"]["available"] for item in history] == [False, True]


def test_activity_invalid_session_id_disables_without_raising(tmp_path):
    root = tmp_path / ("x" * 129)
    owner = runtime_agent.Agent(root)
    owner.observe("model_call", turn=1)
    assert owner.turn_activity._available is False
    owner.turn_activity.operation(_new_id(), "read")
    assert owner.turn_activity.snapshot()["counts"]["total"] == 0
    owner.finish_live_turn()


def test_activity_binding_skips_truncated_journal_row(tmp_path):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    owner.journal("assistant", text="final")
    owner._turn_outcome = "final"
    owner._mark_activity_final_reply()
    (tmp_path / "log" / "journal.jsonl").write_bytes(b"")
    owner.finish_live_turn()
    assert not owner.turn_activity.binding_path.exists()


def test_acp_completed_reads_are_not_recounted_during_flush(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    messages = []
    for index in range(400):
        raw = f"read-{index}"
        messages.extend([
            _acp_update("tool_call", toolCallId=raw, kind="read", status="completed"),
            _acp_update("tool_call_update", toolCallId=raw, status="completed"),
        ])
    messages.append({"id": 1, "result": {"stopReason": "end_turn"}})
    client = _acp_client(tmp_path, messages)
    _stub_child(monkeypatch)
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    data = _read(owner.turn_activity.path)
    assert owner.meta["tool_calls"] == 400
    assert data["counts"]["total"] == 400
    assert len(client._terminal_occurrences) <= 256
    owner.finish_live_turn()


def test_activity_binding_refuses_symlink_and_drops_invalid_existing_schema(tmp_path):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    owner.journal("assistant", text="final")
    owner._turn_outcome = "final"
    owner._mark_activity_final_reply()
    target = tmp_path / "target.json"
    target.write_text("keep")
    owner.turn_activity.binding_path.symlink_to(target)
    owner.finish_live_turn()
    assert target.read_text() == "keep"
    assert owner.turn_activity.binding_path.is_symlink()

    other = runtime_agent.Agent(tmp_path / "other")
    other.observe("model_call", turn=1)
    other.journal("assistant", text="final")
    other._turn_outcome = "final"
    other._mark_activity_final_reply()
    binding = other.turn_activity.binding_path
    binding.parent.mkdir(parents=True, exist_ok=True)
    binding.write_text(json.dumps({"schema": "unrelated", "bindings": [
        {"turn_id": "not-an-id", "extra": "fixture"}]}))
    other.finish_live_turn()
    data = _read(binding)
    assert data["schema"] == live_turn.ACTIVITY_BINDING_SCHEMA
    assert len(data["bindings"]) == 1
    assert data["bindings"][0]["turn_id"] == other.turn_activity._turn_id


def test_activity_retirement_refusal_is_reconciled_by_next_writer(tmp_path, monkeypatch):
    activities = [_activity(tmp_path) for _ in range(3)]
    activities[0].start()
    first = activities[0].finish()
    real_write = live_turn._atomic_activity_write
    refused = [False]

    def refuse_second(path, payload, **kwargs):
        if path == activities[1].history_path and not refused[0]:
            refused[0] = True
            raise OSError("refused")
        return real_write(path, payload, **kwargs)

    monkeypatch.setattr(live_turn, "_atomic_activity_write", refuse_second)
    second = activities[1]
    second.start()
    second_summary = second.finish()
    third = activities[2]
    third.start()
    third.finish()
    history = _read(third.history_path)["summaries"]
    assert [item["detail"]["available"] for item in history] == [False, False, True]
    assert first["turn_id"] in {item["turn_id"] for item in history}
    assert second_summary["turn_id"] in {item["turn_id"] for item in history}


def test_acp_65th_distinct_completed_read_keeps_own_outcome(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    messages = []
    for index in range(65):
        raw = f"read-{index}"
        messages.append(_acp_update("tool_call", toolCallId=raw, kind="read", status="in_progress"))
    messages.append(_acp_update("tool_call_update", toolCallId="read-0", status="failed"))
    messages.append(_acp_update("tool_call_update", toolCallId="read-64", status="completed"))
    messages.append({"id": 1, "result": {"stopReason": "end_turn"}})
    client = _acp_client(tmp_path, messages)
    _stub_child(monkeypatch)
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    summary = owner.turn_activity.finish("cancelled")
    assert summary["counts"]["total"] == 65
    assert summary["counts"]["failed"] == 1
    assert summary["counts"]["cancelled"] == 63
    assert len(client._terminal_occurrences) <= 256
    assert not client._active_dispatches
    owner.finish_live_turn()


def test_acp_sequential_dispatches_retire_active_state(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    client = _acp_client(tmp_path, [])
    _stub_child(monkeypatch)
    for request_id in range(1, 151):
        client.inbox = queue.Queue()
        client.inbox.put({"id": request_id, "result": {"stopReason": "end_turn"}})
        client.inbox.put(None)
        client.prompt(owner, [{"type": "text", "text": f"prompt-{request_id}"}])
        assert not client._active_dispatches
    assert len(client._dispatch_tools) <= 256
    owner.finish_live_turn()


def test_acp_pre_wake_read_completes_after_handoff(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    owner.cfg.update(stream_idle_timeout_ms=1000, acp_active_wait_max_s=0)
    receipt = tmp_path / "wake.receipt"
    sent = [("continuation", receipt)]
    owner.take_acp_wake = lambda: sent.pop(0) if sent else None
    client = _acp_client(tmp_path, [])
    _stub_child(monkeypatch)

    def send(**message):
        if message.get("method") != "session/prompt":
            return
        if message["id"] == 1:
            client.inbox.put(_acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"))
        elif message["id"] == 2:
            client.inbox.put({"id": 1, "result": {"stopReason": "end_turn"}})
            client.inbox.put(_acp_update("tool_call_update", toolCallId="one", status="completed"))
            client.inbox.put({"id": 2, "result": {"stopReason": "end_turn"}})

    client._send = send
    client.inbox = queue.Queue()
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    data = _read(owner.turn_activity.path)
    assert data["counts"]["total"] == 1
    assert data["ops"][0]["status"] == "completed"
    owner.finish_live_turn()


def test_acp_concurrent_reused_id_never_applies_untagged_failure(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    owner.cfg.update(stream_idle_timeout_ms=1000, acp_active_wait_max_s=0)
    receipt = tmp_path / "wake.receipt"
    sent = [("continuation", receipt)]
    owner.take_acp_wake = lambda: sent.pop(0) if sent else None
    client = _acp_client(tmp_path, [])
    _stub_child(monkeypatch)

    def send(**message):
        if message.get("method") != "session/prompt":
            return
        if message["id"] == 1:
            client.inbox.put(_acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"))
        elif message["id"] == 2:
            client.inbox.put(_acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"))
            client.inbox.put({"id": 2, "result": {"stopReason": "end_turn"}})
            client.inbox.put(_acp_update("tool_call_update", toolCallId="one", status="failed"))
            client.inbox.put({"id": 1, "result": {"stopReason": "end_turn"}})

    client._send = send
    client.inbox = queue.Queue()
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    summary = owner.turn_activity.finish()
    data = _read(owner.turn_activity.path)
    assert summary["counts"]["total"] == 2
    assert summary["counts"]["failed"] == 0
    assert [op["status"] for op in data["ops"]] == ["unknown", "unknown"]
    owner.finish_live_turn()


def test_acp_new_prompt_does_not_complete_previous_generation_tool(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    client = _acp_client(tmp_path, [
        _acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"),
        {"id": 1, "result": {"stopReason": "end_turn"}},
    ])
    _stub_child(monkeypatch)
    client.prompt(owner, [{"type": "text", "text": "first"}])
    first_turn = owner.turn_activity._turn_id
    client.inbox = queue.Queue()
    client.inbox.put(_acp_update("tool_call_update", toolCallId="one", status="completed"))
    client.inbox.put({"id": 2, "result": {"stopReason": "end_turn"}})
    client.inbox.put(None)
    client.prompt(owner, [{"type": "text", "text": "second"}])
    assert owner.turn_activity._turn_id == first_turn
    data = _read(owner.turn_activity.path)
    assert data["counts"]["total"] == 1
    assert data["ops"][0]["status"] == "running"
    owner.finish_live_turn()


def _finished_owner(root: Path) -> runtime_agent.Agent:
    owner = runtime_agent.Agent(root)
    owner.observe("model_call", turn=1)
    owner.journal("assistant", text="final")
    owner._turn_outcome = "final"
    owner._mark_activity_final_reply()
    return owner


def test_activity_binding_refuses_symlinked_journal_and_log_parent(tmp_path):
    for linked_parent in (False, True):
        root = tmp_path / ("parent" if linked_parent else "leaf")
        owner = _finished_owner(root)
        journal = root / "log" / "journal.jsonl"
        saved = journal.read_bytes()
        if linked_parent:
            target = tmp_path / "parent-target"
            target.mkdir()
            journal.unlink()
            (root / "log").rename(tmp_path / "log-old")
            (root / "log").symlink_to(target, target_is_directory=True)
            (target / "journal.jsonl").write_bytes(saved)
        else:
            target = tmp_path / "journal-target"
            target.write_bytes(saved)
            journal.unlink()
            journal.symlink_to(target)
        owner.finish_live_turn()
        assert not owner.turn_activity.binding_path.exists()
        actual = target / "journal.jsonl" if linked_parent else target
        assert actual.read_bytes() == saved


def test_activity_binding_refuses_symlinked_state_before_creating_lock(tmp_path):
    owner = runtime_agent.Agent(tmp_path / "root")
    owner.observe("model_call", turn=1)
    owner.turn_activity.start()
    owner.turn_activity.finish()
    target = tmp_path / "actual-state"
    target.mkdir()
    (tmp_path / "root" / ".state").rename(tmp_path / "old-state")
    (tmp_path / "root" / ".state").symlink_to(target, target_is_directory=True)
    owner.turn_activity._final_summary = owner.turn_activity.summary()
    owner.turn_activity._history_published = True
    owner.turn_activity.bind_assistant_row({"turn": 0, "ts": 1.0}, 0, b"{}\n")
    assert not (target / "activity.lock").exists()
    assert not owner.turn_activity.binding_path.exists()


def test_activity_binding_drops_huge_timestamp_and_publishes_valid_reply(tmp_path):
    owner = _finished_owner(tmp_path)
    binding = owner.turn_activity.binding_path
    binding.parent.mkdir(parents=True, exist_ok=True)
    valid = {"turn_id": _new_id(), "revision": 1,
             "journal": {"kind": "assistant", "turn": 0, "ts": 1.0, "offset": 0, "sha256": "0" * 64}}
    invalid = dict(valid, turn_id=_new_id(), journal=dict(valid["journal"], ts=10**400))
    binding.write_text(json.dumps({"schema": live_turn.ACTIVITY_BINDING_SCHEMA,
                                   "bindings": [invalid, valid]}))
    assert len(owner.turn_activity._read_bindings()) == 0
    owner.finish_live_turn()
    data = _read(binding)
    assert len(data["bindings"]) == 1
    assert data["bindings"][0]["turn_id"] == owner.turn_activity._turn_id


def test_acp_new_prompt_ignores_prior_ambiguity_for_fresh_failure(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    owner.cfg.update(stream_idle_timeout_ms=1000, acp_active_wait_max_s=0)
    receipt = tmp_path / "wake.receipt"
    sent = [("wake", receipt)]
    owner.take_acp_wake = lambda: sent.pop(0) if sent else None
    client = _acp_client(tmp_path, [])
    _stub_child(monkeypatch)

    def send(**message):
        if message.get("method") != "session/prompt":
            return
        if message["id"] == 1:
            client.inbox.put(_acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"))
        elif message["id"] == 2:
            client.inbox.put(_acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"))
            client.inbox.put({"id": 2, "result": {"stopReason": "end_turn"}})
            client.inbox.put(_acp_update("tool_call_update", toolCallId="one", status="failed"))
            client.inbox.put({"id": 1, "result": {"stopReason": "end_turn"}})

    client._send = send
    client.inbox = queue.Queue()
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    assert owner.turn_activity.snapshot()["counts"]["failed"] == 0

    client.inbox = queue.Queue()
    for message in [
        _acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"),
        _acp_update("tool_call_update", toolCallId="one", status="failed"),
        {"id": 3, "result": {"stopReason": "end_turn"}},
        None,
    ]:
        client.inbox.put(message)
    client.prompt(owner, [{"type": "text", "text": "fresh"}])
    data = _read(owner.turn_activity.path)
    assert data["counts"]["total"] == 3
    assert data["counts"]["failed"] == 1
    assert data["ops"][-1]["status"] == "failed"
    assert len({op["call_id"] for op in data["ops"]}) == 3
    owner.finish_live_turn()


def test_acp_evicted_open_failure_is_not_a_new_start(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    messages = [_acp_update("tool_call", toolCallId="read-0", kind="read", status="in_progress")]
    for index in range(1, 321):
        raw = f"read-{index}"
        messages.extend([
            _acp_update("tool_call", toolCallId=raw, kind="read", status="completed"),
            _acp_update("tool_call_update", toolCallId=raw, status="completed"),
        ])
    messages.extend([
        _acp_update("tool_call_update", toolCallId="read-0", status="failed"),
        {"id": 1, "result": {"stopReason": "end_turn"}},
    ])
    client = _acp_client(tmp_path, messages)
    _stub_child(monkeypatch)
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    activity = owner.turn_activity
    assert activity.snapshot()["counts"]["total"] == 321
    assert activity.snapshot()["counts"]["failed"] == 1
    first_id = owner._acp_prompt_evidence["tools"][0]["_acp_id"]
    activity.operation(first_id, "read", status="failed")
    activity.operation(first_id, "read", status="failed")
    assert activity.snapshot()["counts"]["total"] == 321
    assert activity.snapshot()["counts"]["failed"] == 1
    owner.finish_live_turn()


def test_acp_matching_tables_are_bounded_for_running_and_concurrent_starts(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    messages = [
        _acp_update("tool_call", toolCallId=f"read-{index}", kind="read", status="in_progress")
        for index in range(400)
    ]
    messages.append({"id": 1, "result": {"stopReason": "end_turn"}})
    client = _acp_client(tmp_path, messages)
    _stub_child(monkeypatch)
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    assert len(client._occurrences) <= 256
    assert len(client._dispatch_tools) <= 256
    assert len(client._ambiguous_raw) <= 256
    assert len(client._dispatch_prompts) <= 256
    assert not client._active_dispatches
    owner.finish_live_turn()

    other = runtime_agent.Agent(tmp_path / "concurrent")
    other.observe("model_call", turn=1)
    other.cfg.update(stream_idle_timeout_ms=1000, acp_active_wait_max_s=0)
    receipt = tmp_path / "concurrent.receipt"
    sent = [("wake", receipt)]
    other.take_acp_wake = lambda: sent.pop(0) if sent else None
    client = _acp_client(tmp_path / "concurrent", [])
    _stub_child(monkeypatch)

    def send(**message):
        if message.get("method") != "session/prompt":
            return
        if message["id"] == 2:
            for index in range(400):
                client.inbox.put(_acp_update(
                    "tool_call", toolCallId=f"shared-{index}", kind="read", status="in_progress"))
            client.inbox.put({"id": 2, "result": {"stopReason": "end_turn"}})
            client.inbox.put({"id": 1, "result": {"stopReason": "end_turn"}})

    client._send = send
    client.inbox = queue.Queue()
    client.prompt(other, [{"type": "text", "text": "primary"}])
    assert len(client._ambiguous_raw) <= 256
    assert len(client._occurrences) <= 256
    assert len(client._dispatch_tools) <= 256
    assert not client._dispatch_prompts
    other.finish_live_turn()


def test_acp_sequential_dispatches_leave_no_dispatch_prompt_metadata(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    client = _acp_client(tmp_path, [])
    _stub_child(monkeypatch)
    for request_id in range(1, 151):
        client.inbox = queue.Queue()
        client.inbox.put({"id": request_id, "result": {"stopReason": "end_turn"}})
        client.inbox.put(None)
        client.prompt(owner, [{"type": "text", "text": f"prompt-{request_id}"}])
        assert not client._active_dispatches
    assert len(client._dispatch_prompts) <= 256
    assert not client._dispatch_prompts
    owner.finish_live_turn()


def test_acp_forgotten_terminal_start_is_not_a_new_occurrence(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    messages = [
        _acp_update("tool_call", toolCallId=f"read-{index}", kind="read", status="completed")
        for index in range(257)
    ]
    messages.extend([
        _acp_update("tool_call", toolCallId="read-0", kind="read", status="completed"),
        {"id": 1, "result": {"stopReason": "end_turn"}},
    ])
    client = _acp_client(tmp_path, messages)
    _stub_child(monkeypatch)
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    data = _read(owner.turn_activity.path)
    assert data["counts"]["total"] == 257
    assert owner.meta["tool_calls"] == 257
    assert len(data["ops"]) <= live_turn.ACTIVITY_SHOWN_OPS
    assert len(client._occurrences) <= 256
    assert len(client._dispatch_tools) <= 256
    assert len(client._terminal_occurrences) <= 256
    owner.finish_live_turn()


def test_activity_lock_leaf_symlink_is_refused_without_touching_target(tmp_path):
    owner = _finished_owner(tmp_path)
    activity = owner.turn_activity
    activity.start()
    activity.finish()
    target = tmp_path / "lock-target"
    target.write_text("keep")
    activity.lock_path.unlink()
    activity.lock_path.symlink_to(target)
    activity._final_summary = activity.summary()
    activity._history_published = True
    activity.bind_assistant_row({"turn": 0, "ts": 1.0}, 0, b"{}\n")
    assert target.read_text() == "keep"
    assert activity.lock_path.is_symlink()
    assert not activity.binding_path.exists()


def test_agent_journal_refuses_symlinked_log_parent_and_leaf(tmp_path):
    for linked_parent in (False, True):
        root = tmp_path / ("parent-write" if linked_parent else "leaf-write")
        owner = runtime_agent.Agent(root)
        journal = root / "log" / "journal.jsonl"
        target = tmp_path / ("parent-write-target" if linked_parent else "leaf-write-target")
        if linked_parent:
            target.mkdir()
            (root / "log").rename(root / "log-old")
            (root / "log").symlink_to(target, target_is_directory=True)
            (target / "journal.jsonl").write_text("keep")
        else:
            target.write_text("keep")
            journal.unlink(missing_ok=True)
            journal.symlink_to(target)
        with __import__("pytest").raises(OSError):
            owner.journal("assistant", text="must not be written")
        actual = target / "journal.jsonl" if linked_parent else target
        assert actual.read_text() == "keep"


def _open_fds() -> set[int]:
    for directory in ("/proc/self/fd", "/dev/fd"):
        try:
            return {int(item) for item in os.listdir(directory) if item.isdigit()}
        except OSError:
            continue
    __import__("pytest").skip("no portable descriptor directory available")


def test_journal_kernel_append_and_post_write_offset_under_overlap(tmp_path, monkeypatch):
    import fcntl
    import threading

    original_fdopen = live_turn.os.fdopen
    monkeypatch.setattr(runtime_agent, "now", lambda: 1000.0)
    for other_length in (4000, 16, 64):
        root = tmp_path / str(other_length)
        owner = runtime_agent.Agent(root)
        journal = root / "log" / "journal.jsonl"
        opened = threading.Event()
        release = threading.Event()
        errors = []

        def capture(fd, mode, *args, **kwargs):
            stream = original_fdopen(fd, mode, *args, **kwargs)
            if threading.current_thread().name == "writer-a":
                import fcntl
                assert fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_APPEND
                opened.set()
                if not release.wait(5):
                    raise TimeoutError("journal writer was not released")
            return stream

        monkeypatch.setattr(live_turn.os, "fdopen", capture)

        def write_a():
            try:
                owner.journal("assistant", text="a" * 64)
            except BaseException as exc:
                errors.append(exc)

        first = threading.Thread(target=write_a, name="writer-a")
        first.start()
        assert opened.wait(5)
        # A is paused after fdopen and before write; B appends a different-length row first.
        other = runtime_agent.Agent(root / "other")
        other.h = root
        other.journal("assistant", text="b" * other_length)
        release.set()
        first.join(5)
        assert not first.is_alive() and not errors
        lines = journal.read_bytes().splitlines(keepends=True)
        assert len(lines) == 2
        assert [json.loads(line)["text"] for line in lines] == ["b" * other_length, "a" * 64]
        if other_length == 64:
            assert len(lines[0]) == len(lines[1])
        assert owner._activity_candidate_offset == len(lines[0])
        assert journal.read_bytes()[owner._activity_candidate_offset:] == owner._activity_candidate_raw
        fd = live_turn._open_session_regular(root, ("log", "journal.jsonl"), os.O_RDWR | os.O_APPEND)
        try:
            assert fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_APPEND
        finally:
            os.close(fd)
        monkeypatch.setattr(live_turn.os, "fdopen", original_fdopen)


def test_fifo_leaf_paths_fail_without_blocking(tmp_path):
    import signal

    def alarm(_signum, _frame):
        raise RuntimeError("blocking open")
    old = signal.signal(signal.SIGALRM, alarm)
    try:
        for index, relative in enumerate((
                ".state/activity-history.json", ".state/activity-binding.json", "log/journal.jsonl")):
            root = tmp_path / str(index)
            signal.alarm(1)
            try:
                if relative.endswith("journal.jsonl"):
                    owner = runtime_agent.Agent(root)
                    path = owner.h / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    os.mkfifo(path)
                    with __import__("pytest").raises(OSError):
                        owner.journal("assistant", text="no")
                else:
                    activity = _activity(root)
                    path = activity.session_dir / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    os.mkfifo(path)
                    with __import__("pytest").raises((OSError, ValueError)):
                        activity._read_private_json(path, 100)
            finally:
                signal.alarm(0)
    finally:
        signal.signal(signal.SIGALRM, old)


def test_leaf_fstat_errors_close_descriptors(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    activity = owner.turn_activity
    activity.start()
    activity.binding_path.write_text("{}")
    owner.journal("assistant", text="final")
    real_fstat = os.fstat
    failures = [True]

    def fail_once(fd):
        if failures[0]:
            failures[0] = False
            raise OSError(5, "injected")
        return real_fstat(fd)

    monkeypatch.setattr(live_turn.os, "fstat", fail_once)
    for operation, error in (
        (lambda: activity._read_private_json(activity.binding_path, 100), ValueError),
        (lambda: owner.journal("assistant", text="next"), OSError),
        (lambda: activity._with_file_lock(lambda: True), OSError),
    ):
        before = _open_fds()
        with __import__("pytest").raises(error):
            operation()
        assert _open_fds() == before
        failures[0] = True


def test_history_write_failure_does_not_publish_orphan_binding(tmp_path, monkeypatch):
    owner = _finished_owner(tmp_path)
    activity = owner.turn_activity
    real_write = live_turn._atomic_activity_write

    def refuse_history(path, payload, **kwargs):
        if path == activity.history_path:
            raise FileNotFoundError(path)
        return real_write(path, payload, **kwargs)

    monkeypatch.setattr(live_turn, "_atomic_activity_write", refuse_history)
    owner.finish_live_turn()
    assert activity._history_published is False
    assert _read(activity.path)["detail"]["available"] is False
    assert not activity.binding_path.exists()


def test_activity_history_failure_preserves_newer_on_disk_turn(tmp_path, monkeypatch):
    owner = _finished_owner(tmp_path)
    activity = owner.turn_activity
    newer = dict(_read(activity.path), turn_id=_new_id(), revision=activity._revision + 1)
    activity.path.write_text(json.dumps(newer))
    real_write = live_turn._atomic_activity_write

    def refuse_history(path, payload, **kwargs):
        if path == activity.history_path:
            raise FileNotFoundError(path)
        return real_write(path, payload, **kwargs)

    monkeypatch.setattr(live_turn, "_atomic_activity_write", refuse_history)
    owner.finish_live_turn()
    assert _read(activity.path) == newer


def _pause_activity_replace(monkeypatch, activity, *, pause_detail=True, history_error=None):
    import errno

    paused = threading.Event()
    release = threading.Event()
    errors = []
    real_replace = os.replace

    def replace(source, destination):
        if threading.current_thread().name == "activity-a" and Path(destination) == activity.path:
            detail = json.loads(Path(source).read_text(encoding="utf-8"))["detail"]
            if detail["available"] is pause_detail:
                paused.set()
                if not release.wait(5):
                    raise TimeoutError("activity replacement was not released")
        return real_replace(source, destination)

    monkeypatch.setattr(live_turn.os, "replace", replace)
    if history_error is not None:
        real_write = live_turn._atomic_activity_write
        failed = [False]

        def write(path, payload, **kwargs):
            if (threading.current_thread().name == "activity-a" and path == activity.history_path
                    and not failed[0]):
                failed[0] = True
                if history_error == "eio":
                    raise OSError(errno.EIO, "injected")
                raise FileNotFoundError(path)
            return real_write(path, payload, **kwargs)

        monkeypatch.setattr(live_turn, "_atomic_activity_write", write)
    return paused, release, errors


def _run_activity_publisher(activity, name, errors, *, finish=True):
    def publish():
        try:
            if finish:
                activity.finish()
            else:
                activity.start()
        except BaseException as exc:  # pragma: no cover - asserted by the test
            errors.append(exc)

    thread = threading.Thread(target=publish, name=name)
    thread.start()
    return thread


def test_activity_start_replacement_is_serialized(tmp_path, monkeypatch):
    first = _activity(tmp_path)
    first.start()
    first.finish()
    second = _activity(tmp_path)
    paused, release, errors = _pause_activity_replace(monkeypatch, first)
    first_thread = _run_activity_publisher(first, "activity-a", errors, finish=False)
    assert paused.wait(5)
    second_thread = _run_activity_publisher(second, "activity-b", errors, finish=False)
    second_thread.join(0.1)
    assert second_thread.is_alive()
    release.set()
    first_thread.join(5)
    second_thread.join(5)
    assert not first_thread.is_alive() and not second_thread.is_alive() and not errors
    persisted = _read(first.path)
    assert persisted["turn_id"] == second._turn_id
    assert persisted["state"] == "running"
    assert persisted["detail"]["available"] is True


def test_activity_final_replace_waits_for_new_turn(tmp_path, monkeypatch):
    first = _activity(tmp_path)
    first.start()
    first_turn = first._turn_id
    second = _activity(tmp_path)
    paused, release, errors = _pause_activity_replace(monkeypatch, first)
    first_thread = _run_activity_publisher(first, "activity-a", errors)
    assert paused.wait(5)
    second_thread = _run_activity_publisher(second, "activity-b", errors)
    second_thread.join(0.1)
    assert second_thread.is_alive()
    release.set()
    first_thread.join(5)
    second_thread.join(5)
    assert not first_thread.is_alive() and not second_thread.is_alive() and not errors
    persisted = _read(first.path)
    assert persisted["turn_id"] == second._turn_id
    assert persisted["detail"]["available"] is True
    history = _read(first.history_path)["summaries"]
    by_turn = {item["turn_id"]: item for item in history}
    assert by_turn[first_turn]["detail"]["available"] is False
    assert by_turn[second._turn_id]["detail"]["available"] is True


@pytest.mark.parametrize("history_error", ["eio", "missing"])
def test_activity_correction_replace_waits_for_finished_turn(tmp_path, monkeypatch, history_error):
    first = _activity(tmp_path)
    first.start()
    second = _activity(tmp_path)
    paused, release, errors = _pause_activity_replace(
        monkeypatch, first, pause_detail=False, history_error=history_error)
    first_thread = _run_activity_publisher(first, "activity-a", errors)
    assert paused.wait(5)
    second_thread = _run_activity_publisher(second, "activity-b", errors)
    second_thread.join(0.1)
    assert second_thread.is_alive()
    release.set()
    first_thread.join(5)
    second_thread.join(5)
    assert not first_thread.is_alive() and not second_thread.is_alive() and not errors
    persisted = _read(first.path)
    assert persisted["turn_id"] == second._turn_id
    assert persisted["detail"]["available"] is True
    history = _read(first.history_path)["summaries"]
    by_turn = {item["turn_id"]: item for item in history}
    assert by_turn[second._turn_id]["detail"]["available"] is True
    assert first._turn_id not in by_turn or by_turn[first._turn_id]["detail"]["available"] is False


def test_activity_higher_same_turn_revision_survives_older_final(tmp_path, monkeypatch):
    activity = _activity(tmp_path)
    activity.start()
    activity._revision = 2
    activity._write_locked(force=True)
    newer = _activity(tmp_path)
    newer._turn_id = activity._turn_id
    newer._revision = 6
    newer._started = True
    newer._available = True
    newer._started_wall = activity._started_wall
    newer._started_mono = activity._started_mono
    paused, release, errors = _pause_activity_replace(monkeypatch, activity)
    first_thread = _run_activity_publisher(activity, "activity-a", errors)
    assert paused.wait(5)
    second_thread = _run_activity_publisher(newer, "activity-b", errors)
    second_thread.join(0.1)
    assert second_thread.is_alive()
    release.set()
    first_thread.join(5)
    second_thread.join(5)
    assert not first_thread.is_alive() and not second_thread.is_alive() and not errors
    persisted = _read(activity.path)
    assert persisted["turn_id"] == activity._turn_id
    assert persisted["revision"] == 7
    assert persisted["detail"] == {"available": True, "revision": 7}
    history = _read(activity.history_path)["summaries"]
    assert [(item["revision"], item["detail"]["available"]) for item in history] == [(7, True)]


def test_symlinked_lock_prevents_orphan_binding(tmp_path):
    owner = _finished_owner(tmp_path)
    activity = owner.turn_activity
    target = tmp_path / "lock-target"
    target.write_text("keep")
    activity.lock_path.unlink(missing_ok=True)
    activity.lock_path.symlink_to(target)
    owner.finish_live_turn()
    assert activity._history_published is False
    assert activity._final_summary["detail"]["available"] is False
    assert _read(activity.path)["detail"]["available"] is False
    assert target.read_text() == "keep"
    assert activity.lock_path.is_symlink()
    assert not activity.binding_path.exists()


def test_acp_reused_open_id_after_fillers_fails_closed_after_handoff(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    owner.cfg.update(stream_idle_timeout_ms=1000, acp_active_wait_max_s=0)
    receipt = tmp_path / "open-reuse.receipt"
    sent = [("continuation", receipt)]
    owner.take_acp_wake = lambda: sent.pop(0) if sent else None
    client = _acp_client(tmp_path, [])
    _stub_child(monkeypatch)

    def send(**message):
        if message.get("method") != "session/prompt":
            return
        if message["id"] == 1:
            client.inbox.put(_acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"))
            for index in range(256):
                client.inbox.put(_acp_update(
                    "tool_call", toolCallId=f"filler-{index}", kind="read", status="completed"))
        elif message["id"] == 2:
            client.inbox.put({"id": 1, "result": {"stopReason": "end_turn"}})
            client.inbox.put(_acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"))
            client.inbox.put(_acp_update("tool_call_update", toolCallId="one", status="failed"))
            client.inbox.put({"id": 2, "result": {"stopReason": "end_turn"}})

    client._send = send
    client.inbox = queue.Queue()
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    activity = owner.turn_activity.snapshot()
    assert activity["counts"]["total"] == 258
    assert activity["counts"]["failed"] == 0
    assert "one" in client._ambiguous_raw or "one" in client._ambiguous_overflow
    owner.finish_live_turn()


def test_acp_reused_id_with_prior_terminal_provenance_fails_closed(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    owner.cfg.update(stream_idle_timeout_ms=1000, acp_active_wait_max_s=0)
    receipt = tmp_path / "terminal-reuse.receipt"
    sent = [("continuation", receipt)]
    owner.take_acp_wake = lambda: sent.pop(0) if sent else None
    client = _acp_client(tmp_path, [])
    _stub_child(monkeypatch)

    def send(**message):
        if message.get("method") != "session/prompt":
            return
        if message["id"] == 1:
            client.inbox.put(_acp_update("tool_call", toolCallId="one", kind="read", status="completed"))
            for index in range(255):
                client.inbox.put(_acp_update(
                    "tool_call", toolCallId=f"filler-{index}", kind="read", status="completed"))
            client.inbox.put(_acp_update("tool_call", toolCallId="other", kind="read", status="in_progress"))
        elif message["id"] == 2:
            client.inbox.put({"id": 1, "result": {"stopReason": "end_turn"}})
            client.inbox.put(_acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"))
            client.inbox.put(_acp_update("tool_call_update", toolCallId="one", status="failed"))
            client.inbox.put({"id": 2, "result": {"stopReason": "end_turn"}})

    client._send = send
    client.inbox = queue.Queue()
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    activity = owner.turn_activity.snapshot()
    assert activity["counts"]["total"] == 258
    assert activity["counts"]["failed"] == 0
    assert "one" in client._ambiguous_raw or "one" in client._ambiguous_overflow
    owner.finish_live_turn()


def test_acp_evicted_terminal_update_changes_no_output(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    events = []
    owner.observer = lambda kind, data: events.append((kind, data))
    messages = [
        _acp_update("tool_call", toolCallId=f"read-{index}", kind="read", status="completed")
        for index in range(257)
    ]
    messages.extend([
        _acp_update("tool_call_update", toolCallId="read-0", status="failed"),
        {"id": 1, "result": {"stopReason": "end_turn"}},
    ])
    client = _acp_client(tmp_path, messages)
    _stub_child(monkeypatch)
    result = client.prompt(owner, [{"type": "text", "text": "primary"}])
    activity = _read(owner.turn_activity.path)
    assert activity["counts"]["failed"] == 0
    assert all(tool["status"] == "completed" for tool in result["tools"])
    assert not any(kind == "agy_tool" and data.get("status") == "failed" for kind, data in events)
    journal = [json.loads(line) for line in (tmp_path / "log/journal.jsonl").read_text().splitlines()]
    assert not any(row["kind"] == "agy_tool" and row["status"] == "failed" for row in journal)
    owner.finish_live_turn()


def test_acp_unique_open_tool_survives_completed_cache_eviction_across_handoff(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    owner.cfg.update(stream_idle_timeout_ms=1000, acp_active_wait_max_s=0)
    receipt = tmp_path / "wake.receipt"
    sent = [("continuation", receipt)]
    owner.take_acp_wake = lambda: sent.pop(0) if sent else None
    client = _acp_client(tmp_path, [])
    _stub_child(monkeypatch)

    def send(**message):
        if message.get("method") != "session/prompt":
            return
        if message["id"] == 1:
            client.inbox.put(_acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"))
            for index in range(256):
                client.inbox.put(_acp_update(
                    "tool_call", toolCallId=f"read-{index}", kind="read", status="completed"))
        elif message["id"] == 2:
            client.inbox.put({"id": 1, "result": {"stopReason": "end_turn"}})
            client.inbox.put(_acp_update("tool_call_update", toolCallId="one", status="failed"))
            client.inbox.put({"id": 2, "result": {"stopReason": "end_turn"}})

    client._send = send
    client.inbox = queue.Queue()
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    activity = owner.turn_activity.snapshot()
    assert activity["counts"]["failed"] == 1
    journal = [json.loads(line) for line in (tmp_path / "log/journal.jsonl").read_text().splitlines()]
    assert any(row["kind"] == "agy_tool" and row["status"] == "failed" for row in journal)
    owner.finish_live_turn()


def test_acp_ambiguous_raw_id_stays_unresolved_after_ambiguity_eviction(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    owner.cfg.update(stream_idle_timeout_ms=1000, acp_active_wait_max_s=0)
    receipt = tmp_path / "wake.receipt"
    sent = [("steer", receipt)]
    owner.take_acp_wake = lambda: sent.pop(0) if sent else None
    client = _acp_client(tmp_path, [])
    _stub_child(monkeypatch)

    def send(**message):
        if message.get("method") != "session/prompt":
            return
        if message["id"] == 1:
            client.inbox.put(_acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"))
        elif message["id"] == 2:
            client.inbox.put(_acp_update("tool_call", toolCallId="one", kind="read", status="in_progress"))
            for index in range(256):
                client.inbox.put(_acp_update(
                    "tool_call", toolCallId=f"filler-{index}", kind="read", status="completed"))
            client.inbox.put({"id": 2, "result": {"stopReason": "end_turn"}})
            client.inbox.put(_acp_update("tool_call_update", toolCallId="one", status="failed"))
            client.inbox.put({"id": 1, "result": {"stopReason": "end_turn"}})

    client._send = send
    client.inbox = queue.Queue()
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    activity = owner.turn_activity.snapshot()
    assert activity["counts"]["total"] == 258
    assert activity["counts"]["failed"] == 0
    assert "one" in client._ambiguous_overflow
    assert "one" not in client._ambiguous_raw
    assert "one" not in owner.turn_activity.snapshot()["summary"]
    journal = [json.loads(line) for line in (tmp_path / "log/journal.jsonl").read_text().splitlines()]
    assert not any(row["kind"] == "agy_tool" and row["status"] == "failed" for row in journal)
    owner.finish_live_turn()


def test_acp_evicted_terminal_raw_id_cannot_fail_reused_open_tool(tmp_path, monkeypatch):
    owner = runtime_agent.Agent(tmp_path)
    owner.observe("model_call", turn=1)
    owner.cfg.update(stream_idle_timeout_ms=1000, acp_active_wait_max_s=0)
    receipt = tmp_path / "wake.receipt"
    sent = [("continuation", receipt)]
    owner.take_acp_wake = lambda: sent.pop(0) if sent else None
    client = _acp_client(tmp_path, [])
    _stub_child(monkeypatch)

    def send(**message):
        if message.get("method") != "session/prompt":
            return
        if message["id"] == 1:
            for index in range(257):
                client.inbox.put(_acp_update(
                    "tool_call", toolCallId=f"read-{index}", kind="read", status="completed"))
        elif message["id"] == 2:
            client.inbox.put({"id": 1, "result": {"stopReason": "end_turn"}})
            client.inbox.put(_acp_update("tool_call", toolCallId="read-0", kind="read", status="in_progress"))
            client.inbox.put(_acp_update("tool_call_update", toolCallId="read-0", status="failed"))
            client.inbox.put({"id": 2, "result": {"stopReason": "end_turn"}})

    client._send = send
    client.inbox = queue.Queue()
    client.prompt(owner, [{"type": "text", "text": "primary"}])
    activity = owner.turn_activity.snapshot()
    assert activity["counts"]["failed"] == 0
    assert activity["counts"]["total"] == 258
    assert "read-0" in client._ambiguous_overflow
    owner.finish_live_turn()


def _activity_journal_row(root: Path, text: str):
    row = {"kind": "assistant", "turn": 0, "ts": 1.0, "text": text}
    raw = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    path = root / "log" / "journal.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as stream:
        offset = stream.tell()
        stream.write(raw)
    return row, offset, raw


def _finished_activity(root: Path, *, revision: int = 2):
    activity = _activity(root)
    activity.start()
    activity._revision = revision - 1
    summary = activity.finish()
    assert summary["revision"] == revision
    assert summary["detail"]["available"] is True
    return activity, summary


def _publish_newer_same_turn(activity, summary, row, offset, raw):
    newer = _activity(activity.session_dir)
    newer._turn_id = activity._turn_id
    newer._revision = summary["revision"] + 4
    newer._started = True
    newer._available = True
    newer._started_wall = activity._started_wall
    newer._started_mono = activity._started_mono
    newer._state = "final"
    newer._updated_wall = activity._updated_wall
    newer_summary = newer.finish()
    assert newer_summary["revision"] == 7
    assert newer_summary["detail"]["available"] is True
    assert newer.bind_assistant_row(row, offset, raw)


def _pause_before_directory_flock(monkeypatch, thread_name):
    import fcntl

    paused = threading.Event()
    release = threading.Event()
    real_flock = fcntl.flock

    def flock(fd, operation):
        if (threading.current_thread().name == thread_name and operation == fcntl.LOCK_EX
                and stat.S_ISDIR(os.fstat(fd).st_mode)):
            paused.set()
            if not release.wait(5):
                raise TimeoutError("activity bind was not released")
        return real_flock(fd, operation)

    monkeypatch.setattr(live_turn.fcntl, "flock", flock)
    return paused, release


def test_activity_late_same_turn_bind_cannot_replace_newer_revision(tmp_path, monkeypatch):
    row, offset, raw = _activity_journal_row(tmp_path, "reply")
    activity, old_summary = _finished_activity(tmp_path, revision=2)
    paused, release = _pause_before_directory_flock(monkeypatch, "activity-old-bind")
    errors = []
    results = []

    def bind_old():
        try:
            results.append(activity.bind_assistant_row(row, offset, raw))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=bind_old, name="activity-old-bind")
    thread.start()
    assert paused.wait(5)
    _publish_newer_same_turn(activity, old_summary, row, offset, raw)
    before = _read(activity.binding_path)
    assert before["bindings"][-1]["revision"] == 7
    release.set()
    thread.join(5)
    assert not thread.is_alive() and not errors
    assert results == [False]
    assert _read(activity.binding_path) == before


def test_activity_late_same_turn_bind_without_overlap_is_stale(tmp_path):
    row, offset, raw = _activity_journal_row(tmp_path, "reply")
    activity, old_summary = _finished_activity(tmp_path, revision=2)
    _publish_newer_same_turn(activity, old_summary, row, offset, raw)
    before = _read(activity.binding_path)
    assert before["bindings"][-1]["revision"] == 7
    assert not activity.bind_assistant_row(row, offset, raw)
    assert _read(activity.binding_path) == before


def test_activity_reused_object_late_bind_preserves_distinct_turn(tmp_path, monkeypatch):
    old_row, old_offset, old_raw = _activity_journal_row(tmp_path, "old")
    new_row, new_offset, new_raw = _activity_journal_row(tmp_path, "new")
    activity, old_summary = _finished_activity(tmp_path, revision=2)
    paused, release = _pause_before_directory_flock(monkeypatch, "activity-old-turn")
    errors = []
    results = []

    def bind_old_turn():
        try:
            results.append(activity.bind_assistant_row(old_row, old_offset, old_raw))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=bind_old_turn, name="activity-old-turn")
    thread.start()
    assert paused.wait(5)
    activity.start()
    new_summary = activity.finish()
    assert new_summary["turn_id"] != old_summary["turn_id"]
    assert activity.bind_assistant_row(new_row, new_offset, new_raw)
    before = (_read(activity.path), _read(activity.history_path), _read(activity.binding_path))
    assert [item["detail"]["available"] for item in before[1]["summaries"]] == [False, True]
    assert [item["turn_id"] for item in before[2]["bindings"]] == [new_summary["turn_id"]]
    release.set()
    thread.join(5)
    assert not thread.is_alive() and not errors
    assert results == [False]
    assert (_read(activity.path), _read(activity.history_path), _read(activity.binding_path)) == before


def test_activity_lock_swap_after_final_rename_fails_closed(tmp_path, monkeypatch):
    row, offset, raw = _activity_journal_row(tmp_path, "final")
    activity = _activity(tmp_path)
    activity.start()
    target = tmp_path / "lock-target"
    target.write_text("keep")
    real_replace = os.replace
    replaced = [False]

    def replace(source, destination):
        if Path(destination) == activity.path and not replaced[0]:
            replaced[0] = True
            activity.lock_path.unlink()
            activity.lock_path.symlink_to(target)
        return real_replace(source, destination)

    monkeypatch.setattr(live_turn.os, "replace", replace)
    summary = activity.finish()
    assert replaced[0]
    assert summary["detail"]["available"] is False
    assert activity._final_summary["detail"]["available"] is False
    assert activity._history_published is False
    assert _read(activity.path)["detail"]["available"] is False
    assert not activity.history_path.exists()
    assert not activity.binding_path.exists()
    assert target.read_text() == "keep"
    assert activity.lock_path.is_symlink()
    assert not activity.bind_assistant_row(row, offset, raw)
    assert target.read_text() == "keep"


def test_activity_cross_instance_same_thread_reentry_returns(tmp_path):
    import signal

    row, offset, raw = _activity_journal_row(tmp_path, "other")
    other, _ = _finished_activity(tmp_path)
    reads = [0]
    results = []

    def clock():
        reads[0] += 1
        if reads[0] == 2:
            results.append(other.bind_assistant_row(row, offset, raw))
        return float(reads[0])

    def alarm(_signum, _frame):
        raise TimeoutError("cross-instance re-entry deadlocked")

    activity = _activity(tmp_path, mono_clock=clock)
    old = signal.signal(signal.SIGALRM, alarm)
    signal.alarm(2)
    try:
        activity.start()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    assert results == [False]
    assert not activity._file_lock_state.depth
    assert not live_turn._ACTIVITY_LOCK_OWNERS


def test_activity_bind_fails_closed_for_malformed_persisted_detail(tmp_path):
    row, offset, raw = _activity_journal_row(tmp_path, "reply")
    activity, _ = _finished_activity(tmp_path)
    persisted = _read(activity.path)
    persisted["detail"] = "invalid"
    activity.path.write_text(json.dumps(persisted), encoding="utf-8")
    assert activity.bind_assistant_row(row, offset, raw) is False
    assert not activity.binding_path.exists()


def test_activity_delayed_explicit_bind_cannot_replace_new_turn(tmp_path, monkeypatch):
    old_row, old_offset, old_raw = _activity_journal_row(tmp_path, "old")
    new_row, new_offset, new_raw = _activity_journal_row(tmp_path, "new")
    activity, old_summary = _finished_activity(tmp_path, revision=2)
    entered = threading.Event()
    release = threading.Event()
    original = activity.bind_assistant_row

    def delayed_bind(*args, **kwargs):
        entered.set()
        if not release.wait(5):
            raise TimeoutError("delayed bind was not released")
        return original(*args, **kwargs)

    monkeypatch.setattr(activity, "bind_assistant_row", delayed_bind)
    results = []
    errors = []

    def bind_old():
        try:
            results.append(activity.bind_assistant_row(
                old_row, old_offset, old_raw, turn_id=old_summary["turn_id"], revision=old_summary["revision"]))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=bind_old, name="activity-delayed-bind")
    thread.start()
    assert entered.wait(5)
    activity.start()
    new_summary = activity.finish()
    assert original(new_row, new_offset, new_raw)
    before = (_read(activity.path), _read(activity.history_path), _read(activity.binding_path))
    release.set()
    thread.join(5)
    assert not thread.is_alive() and not errors
    assert results == [False]
    assert new_summary["turn_id"] != old_summary["turn_id"]
    assert (_read(activity.path), _read(activity.history_path), _read(activity.binding_path)) == before


def test_activity_conflicting_rebind_same_identity_is_refused(tmp_path):
    row, offset, raw = _activity_journal_row(tmp_path, "reply")
    other_row, other_offset, other_raw = _activity_journal_row(tmp_path, "other")
    activity, summary = _finished_activity(tmp_path)
    assert activity.bind_assistant_row(row, offset, raw, turn_id=summary["turn_id"], revision=summary["revision"])
    before = _read(activity.binding_path)
    assert not activity.bind_assistant_row(
        other_row, other_offset, other_raw, turn_id=summary["turn_id"], revision=summary["revision"])
    assert _read(activity.binding_path) == before


@pytest.mark.parametrize("failure_stage", ["open", "read"])
def test_activity_unreadable_binding_preserves_existing_owner(tmp_path, monkeypatch, failure_stage):
    import errno

    row, offset, raw = _activity_journal_row(tmp_path, "reply")
    other_row, other_offset, other_raw = _activity_journal_row(tmp_path, "other")
    activity, summary = _finished_activity(tmp_path)
    assert activity.bind_assistant_row(
        row, offset, raw, turn_id=summary["turn_id"], revision=summary["revision"])
    assert stat.S_IMODE(activity.binding_path.stat().st_mode) == 0o600
    before = (_read(activity.path), _read(activity.history_path), _read(activity.binding_path))
    original = live_turn._open_session_regular
    binding_fds = set()

    def fail_binding_open(session_dir, parts, flags, mode=0o600):
        if parts == (".state", "activity-binding.json"):
            if failure_stage == "open":
                raise OSError(errno.EIO, "injected")
            fd = original(session_dir, parts, flags, mode)
            binding_fds.add(fd)
            return fd
        return original(session_dir, parts, flags, mode)

    monkeypatch.setattr(live_turn, "_open_session_regular", fail_binding_open)
    if failure_stage == "read":
        real_fdopen = live_turn.os.fdopen

        def fail_binding_read(fd, mode, *args, **kwargs):
            stream = real_fdopen(fd, mode, *args, **kwargs)
            if fd in binding_fds:
                binding_fds.remove(fd)

                def read(*args, **kwargs):
                    raise OSError(errno.EIO, "injected")

                stream.read = read
            return stream

        monkeypatch.setattr(live_turn.os, "fdopen", fail_binding_read)
    assert activity.bind_assistant_row(
        other_row, other_offset, other_raw, turn_id=summary["turn_id"], revision=summary["revision"]) is False
    assert (_read(activity.path), _read(activity.history_path), _read(activity.binding_path)) == before


def test_activity_permission_denied_binding_preserves_existing_owner(tmp_path):
    if os.name != "posix" or os.geteuid() == 0:
        pytest.skip("permission bits do not restrict this user")
    row, offset, raw = _activity_journal_row(tmp_path, "reply")
    activity, summary = _finished_activity(tmp_path)
    assert activity.bind_assistant_row(
        row, offset, raw, turn_id=summary["turn_id"], revision=summary["revision"])
    before = activity.binding_path.read_bytes()
    original_mode = stat.S_IMODE(activity.binding_path.stat().st_mode)
    try:
        activity.binding_path.chmod(0)
        result = activity.bind_assistant_row(
            row, offset, raw, turn_id=summary["turn_id"], revision=summary["revision"])
    finally:
        activity.binding_path.chmod(original_mode)
    assert result is False
    assert activity.binding_path.read_bytes() == before


@pytest.mark.parametrize("state", ["failed", "cancelled", "interrupted"])
@pytest.mark.parametrize("explicit_identity", [False, True])
def test_activity_non_final_turn_cannot_be_bound(tmp_path, state, explicit_identity):
    row, offset, raw = _activity_journal_row(tmp_path, "reply")
    activity = _activity(tmp_path)
    activity.start()
    summary = activity.finish(state)
    assert not activity.bind_assistant_row(row, offset, raw)
    if explicit_identity:
        assert not activity.bind_assistant_row(
            row, offset, raw, turn_id=summary["turn_id"], revision=summary["revision"])
    assert not activity.binding_path.exists()


@pytest.mark.parametrize("mutation", ["top-float", "detail-float", "detail-extra", "top-bool"])
def test_activity_bind_refuses_malformed_revision_and_detail_shape(tmp_path, mutation):
    row, offset, raw = _activity_journal_row(tmp_path, "reply")
    activity, _ = _finished_activity(tmp_path)
    persisted = _read(activity.path)
    if mutation == "top-float":
        persisted["revision"] = float(persisted["revision"])
    elif mutation == "top-bool":
        persisted["revision"] = True
    elif mutation == "detail-float":
        persisted["detail"]["revision"] = float(persisted["detail"]["revision"])
    else:
        persisted["detail"]["extra"] = True
    activity.path.write_text(json.dumps(persisted), encoding="utf-8")
    assert activity.bind_assistant_row(row, offset, raw) is False
    assert not activity.binding_path.exists()


def _rotate_lock_at_fsync(monkeypatch, activity, schema, kind):
    target = activity.session_dir / "lock-target"
    target.write_text("keep")
    real_mkstemp = live_turn.tempfile.mkstemp
    real_fsync = live_turn.os.fsync
    temporaries = {}
    rotated = [False]

    def mkstemp(*args, **kwargs):
        fd, temporary = real_mkstemp(*args, **kwargs)
        temporaries[fd] = Path(temporary)
        return fd, temporary

    def fsync(fd):
        real_fsync(fd)
        temporary = temporaries.get(fd)
        if temporary is None or rotated[0]:
            return
        payload = json.loads(temporary.read_text(encoding="utf-8"))
        if payload.get("schema") != schema:
            return
        rotated[0] = True
        activity.lock_path.unlink()
        if kind == "symlink":
            activity.lock_path.symlink_to(target)
        else:
            replacement = os.open(activity.lock_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.close(replacement)

    monkeypatch.setattr(live_turn.tempfile, "mkstemp", mkstemp)
    monkeypatch.setattr(live_turn.os, "fsync", fsync)
    return target, rotated


@pytest.mark.parametrize("kind", ["symlink", "regular"])
def test_activity_history_lock_rotation_after_fsync_prevents_publication(tmp_path, monkeypatch, kind):
    activity = _activity(tmp_path)
    activity.start()
    target, rotated = _rotate_lock_at_fsync(
        monkeypatch, activity, live_turn.ACTIVITY_HISTORY_SCHEMA, kind)
    summary = activity.finish()
    assert rotated[0]
    assert summary["detail"]["available"] is False
    assert activity._history_published is False
    assert _read(activity.path)["detail"]["available"] is False
    assert not activity.history_path.exists()
    assert not activity.binding_path.exists()
    assert not list(activity.path.parent.glob(".activity.*.tmp"))
    if kind == "symlink":
        assert activity.lock_path.is_symlink()
        assert target.read_text() == "keep"
    else:
        assert activity.lock_path.is_file() and not activity.lock_path.is_symlink()


@pytest.mark.parametrize("kind", ["symlink", "regular"])
@pytest.mark.parametrize("explicit_identity", [False, True])
def test_activity_darwin_eloop_lock_rotation_returns_false(
        tmp_path, monkeypatch, kind, explicit_identity):
    import errno

    row, offset, raw = _activity_journal_row(tmp_path, "reply")
    activity, summary = _finished_activity(tmp_path)
    target, rotated = _rotate_lock_at_fsync(
        monkeypatch, activity, live_turn.ACTIVITY_BINDING_SCHEMA, kind)
    monkeypatch.setattr(errno, "ELOOP", 62)
    identity = {"turn_id": summary["turn_id"], "revision": summary["revision"]} if explicit_identity else {}
    assert activity.bind_assistant_row(row, offset, raw, **identity) is False
    assert rotated[0]
    assert not activity.binding_path.exists()
    assert not list(activity.path.parent.glob(".activity.*.tmp"))
    if kind == "symlink":
        assert activity.lock_path.is_symlink()
        assert target.read_text() == "keep"
    else:
        assert activity.lock_path.is_file() and not activity.lock_path.is_symlink()


@pytest.mark.parametrize("kind", ["symlink", "regular"])
def test_activity_binding_lock_rotation_after_fsync_preserves_previous_files(tmp_path, monkeypatch, kind):
    row, offset, raw = _activity_journal_row(tmp_path, "reply")
    activity, _ = _finished_activity(tmp_path)
    before = (_read(activity.path), _read(activity.history_path))
    target, rotated = _rotate_lock_at_fsync(
        monkeypatch, activity, live_turn.ACTIVITY_BINDING_SCHEMA, kind)
    assert activity.bind_assistant_row(row, offset, raw) is False
    assert rotated[0]
    assert (_read(activity.path), _read(activity.history_path)) == before
    assert not activity.binding_path.exists()
    assert not list(activity.path.parent.glob(".activity.*.tmp"))
    if kind == "symlink":
        assert activity.lock_path.is_symlink()
        assert target.read_text() == "keep"
    else:
        assert activity.lock_path.is_file() and not activity.lock_path.is_symlink()


def test_activity_contended_callback_checks_ownership_before_instance_lock(tmp_path, monkeypatch):
    import fcntl
    import signal

    row, offset, raw = _activity_journal_row(tmp_path, "reply")
    other, _ = _finished_activity(tmp_path)
    owner = _activity(tmp_path)
    directory_locked = threading.Event()
    other_waiting = threading.Event()
    results = []
    errors = []
    real_flock = live_turn.fcntl.flock
    original_name = threading.current_thread().name
    other_thread = None

    def start_other():
        nonlocal other_thread
        other_thread = threading.Thread(target=other.start, name="activity-other")
        other_thread.start()

    def flock(fd, operation):
        if operation == fcntl.LOCK_EX and stat.S_ISDIR(os.fstat(fd).st_mode):
            if threading.current_thread().name == original_name:
                result = real_flock(fd, operation)
                directory_locked.set()
                start_other()
                return result
            if threading.current_thread().name == "activity-other":
                other_waiting.set()
        return real_flock(fd, operation)

    reads = [0]

    def clock():
        reads[0] += 1
        if reads[0] == 2:
            assert other_waiting.wait(2)
            results.append(other.bind_assistant_row(row, offset, raw))
        return float(reads[0])

    def alarm(_signum, _frame):
        raise TimeoutError("contended callback deadlocked")

    monkeypatch.setattr(live_turn.fcntl, "flock", flock)
    owner.mono_clock = clock
    old = signal.signal(signal.SIGALRM, alarm)
    signal.alarm(3)
    try:
        owner.start()
    except BaseException as exc:
        errors.append(exc)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    if other_thread is not None:
        other_thread.join(5)
    assert not errors
    assert directory_locked.is_set() and other_waiting.is_set()
    assert other_thread is not None and not other_thread.is_alive()
    assert results == [False]
    assert not live_turn._ACTIVITY_LOCK_OWNERS
