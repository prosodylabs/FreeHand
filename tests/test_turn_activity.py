"""Offline regressions for bounded, redaction-safe per-turn activity."""
from __future__ import annotations

import collections
import json
import os
import queue
import stat
import uuid
from pathlib import Path
from unittest.mock import Mock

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
