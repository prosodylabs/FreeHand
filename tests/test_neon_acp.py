"""Local ACP peer tests for Antigravity Neon: no credentials, CLI installation, or network needed."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest
from rich.console import Console

from freehand import control, export, limits, session, ui, wake
from freehand.runtime import agent, neon_acp, subscriptions as subs
from repl_driver import Driver, wait_until
from test_subscriptions import quota, routed

pytestmark = pytest.mark.skipif(os.name != "posix", reason="executable fixture uses a shebang")

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
_ORIG_CALL_MODEL = agent.Agent.call_model

PEER = '''
import json, os, sys
from pathlib import Path

argv = sys.argv[1:]
assert argv[0] == "acp"
assert "AGY_ADC_AUTH" not in os.environ
assert "FREEHAND_SESSION" in os.environ
gemini_dir = None
if "--gemini-dir" in argv:
    idx = argv.index("--gemini-dir")
    gemini_dir = Path(argv[idx + 1])
    home = gemini_dir.parent
else:
    home = Path.home()
log = home / "events"
meta_log = home / "meta.jsonl"

def send(**msg):
    print(json.dumps(dict(jsonrpc="2.0", **msg)), flush=True)

def update(_kind, **data):
    send(method="session/update", params=dict(sessionId=sid, update=dict(sessionUpdate=_kind, **data)))

def text(value):
    return dict(type="text", text=value)

sid = ""
held = []
for line in sys.stdin:
    req = json.loads(line)
    method, params = req["method"], req.get("params") or {}
    with log.open("a") as f:
        print(method, file=f)
    with meta_log.open("a") as f:
        f.write(json.dumps(dict(method=method, params=params, home=os.environ.get("HOME"), argv=argv)) + "\\n")
    result = {}
    if method == "initialize":
        if (home / "quota_stderr").exists():
            diagnostic = (home / "quota_stderr").read_text().strip() or "quota check OK"
            print(diagnostic, file=sys.stderr, flush=True)
        result = dict(
            protocolVersion=1,
            agentCapabilities=dict(
                sessionCapabilities=dict(resume={}, fork={}, close={}),
                mcpCapabilities=dict(http=True),
                _meta=dict(antigravity=dict(systemPrompt=dict(append=True), turnUsage=True)),
            ),
        )
    elif method == "session/new":
        assert params["cwd"] == os.getcwd()
        sid = "conversation-" + home.name
        result = dict(sessionId=sid)
    elif method == "session/resume":
        sid = params["sessionId"]
        if sid == "stale-session" or (home / "reject_resume").exists():
            send(id=req["id"], error=dict(code=-32002, message="Session not found"))
            continue
        if home.name == "second" and (home / "reject_cross_resume").exists():
            send(id=req["id"], error=dict(code=-32000, message="Incompatible trajectory signature"))
            continue
        synced_db = home / ".gemini" / "antigravity-cli" / "conversations" / f"{sid}.db"
        assert sid == "conversation-" + home.name or synced_db.is_file()
        result = dict(sessionId=sid)
        update("agent_message_chunk", content=text("old message"))
    elif method == "session/fork":
        assert params["sessionId"] == "conversation-" + home.name
        sid = "forked-" + home.name
        result = dict(sessionId=sid)
    elif method == "session/close":
        result = {}
    elif method == "session/set_model":
        assert params["sessionId"] == sid
        assert params["modelId"].startswith(("gemini-4-neon-", "gemini-4-carbon-"))
    elif method == "session/set_mode":
        assert params["sessionId"] == sid
    elif method == "session/cancel":
        break
    elif method == "session/prompt":
        assert params["sessionId"] == sid
        blocks = params["prompt"]
        prompt = blocks[0]["text"]
        if prompt.strip().endswith("flush_after_receipt"):
            (home / "flush_prompt_received").touch()
            continue
        if home.name == "second" and prompt.strip().endswith("switch"):
            assert "hello" in prompt and "answer" in prompt and prompt.endswith("switch")
        elif prompt == "hello":
            assert "Previous conversation" not in prompt
        # Unrelated session update and null-content edge case must never leak or crash.
        send(method="session/update", params=dict(sessionId="other", update=dict(
             sessionUpdate="agent_message_chunk", content=text("unrelated"))))
        update("agent_message_chunk", content=None)
        update("agent_thought_chunk", content=text("**Inspecting files** Checking layout"))
        update("plan", entries=[
            dict(content="Read code", status="completed"),
            dict(content="Edit module", status="in_progress"),
        ])
        update("tool_call", toolCallId="one", kind="read", title="Read a file", status="in_progress",
               rawInput={"hidden": "secret_internal", "Path": "notes.txt"})
        if prompt.strip().endswith("trajectory_after_read"):
            update("tool_call_update", toolCallId="one", status="completed")
            send(id=req["id"], error=dict(code=-32000, message="Incompatible trajectory signature"))
            continue
        if prompt.strip().endswith("hold-for-wake"):
            held = [req["id"]]
            (home / "waiting").touch()
            continue
        if held:
            assert len(blocks) == 1 and prompt.startswith("[wake · ")
            assert req["id"] not in held and prompt.splitlines()[0].endswith("]")
            held.append(req["id"])
            if prompt.endswith("reverse-first"):
                continue
            if prompt.endswith("reverse-last"):
                update("agent_message_chunk", content=text("both wakes"))
                send(id=held[-1], result=dict(stopReason="end_turn", usage=dict(inputTokens=321)))
                send(id=held[-1], result=dict(stopReason="cancelled"))  # duplicate
                send(id=held[0], result=dict(stopReason="end_turn"))
                send(id=held[1], result=dict(stopReason="end_turn"))
                held = []
                continue
            if prompt.endswith("steer-rejected"):
                send(id=req["id"], error=dict(code=-32602, message="not accepted"))
                update("agent_message_chunk", content=text("original response"))
                send(id=held[0], result=dict(stopReason="end_turn"))
                held = []
                continue
            # agy 1.5.30 hands the stream to the new request by *ending* its predecessor.
            send(id=held[-2], result=dict(stopReason="end_turn"))
            (home / "handoff").touch()
            if prompt.endswith("keep-waiting"):
                continue
            if prompt.endswith("steer-disconnect"):
                break
            if prompt.endswith("steer-quota"):
                send(id=req["id"], error=dict(code=429, message="quota exhausted"))
                continue
            if prompt.endswith("steer-banner"):
                update("agent_message_chunk", content=text("⚠ Individual quota reached. Please upgrade your "
                                                          "subscription to increase your limits. Resets in 2h3m13s."))
                send(id=req["id"], result=dict(stopReason="end_turn"))
                continue
            if prompt.endswith("steer-banner-db"):
                import sqlite3
                update("agent_message_chunk", content=text("Handled steered wake on first."))
                update("tool_call", toolCallId="mut-steer-banner", kind="edit", title="Edit after steered wake",
                       status="completed", content=[dict(type="diff", path="work.py", oldText="a\\n", newText="w\\n")])
                conv_dir = home / ".gemini" / "antigravity-cli" / "conversations"
                conv_dir.mkdir(parents=True, exist_ok=True)
                with sqlite3.connect(str(conv_dir / f"{sid}.db")) as con:
                    con.execute("CREATE TABLE IF NOT EXISTS steps (idx INTEGER PRIMARY KEY, label TEXT)")
                    con.execute("INSERT INTO steps (label) VALUES (?)", ("steered-wake-step",))
                update("agent_message_chunk", content=text("⚠ Individual quota reached. Please upgrade your "
                                                          "subscription to increase your limits. Resets in 2h3m13s."))
                send(id=req["id"], result=dict(stopReason="end_turn"))
                held = []
                continue
            if prompt.endswith("steer-quota-db"):
                import sqlite3
                update("agent_message_chunk", content=text("Handled steered wake before 429."))
                update("tool_call", toolCallId="mut-steer-429", kind="edit", title="Edit before steered 429",
                       status="completed", content=[dict(type="diff", path="work.py", oldText="a\\n", newText="q\\n")])
                conv_dir = home / ".gemini" / "antigravity-cli" / "conversations"
                conv_dir.mkdir(parents=True, exist_ok=True)
                with sqlite3.connect(str(conv_dir / f"{sid}.db")) as con:
                    con.execute("CREATE TABLE IF NOT EXISTS steps (idx INTEGER PRIMARY KEY, label TEXT)")
                    con.execute("INSERT INTO steps (label) VALUES (?)", ("steered-429-step",))
                send(id=req["id"], error=dict(code=429, message="RESOURCE_EXHAUSTED: quota exceeded"))
                held = []
                continue
            if prompt.endswith("steer-review"):
                prompt = "review"
            held = []
        if prompt.strip().endswith("stall-acp"):
            (home / "stalled").touch()
            continue
        if prompt.strip().endswith("quota-discussion"):
            update("agent_message_chunk", content=text("Individual quota reached. This is a log example."))
            send(id=req["id"], result=dict(stopReason="end_turn"))
            continue
        if prompt.strip().endswith("banner-after-tool"):
            update("agent_message_chunk", content=text("Inspecting the files."))
            update("tool_call", toolCallId="mut", kind="execute", title="Run checks", status="completed")
            update("agent_message_chunk", content=text("⚠ Individual quota reached. Please upgrade your "))
            update("agent_message_chunk", content=text("subscription to increase your limits. Resets in 2h3m13s."))
            send(id=req["id"], result=dict(stopReason="end_turn"))
            continue
        if prompt in ("native-wait", "native-quota"):
            import time
            (home / "waiting").touch()
            while not (home / "release").exists():
                time.sleep(0.02)
            if prompt == "native-quota":
                send(id=req["id"], error=dict(code=429, message="RESOURCE_EXHAUSTED: quota exceeded"))
                continue
        if prompt.strip().endswith("native-child-then-banner-db") and home.name == "first":
            import sqlite3, time
            (home / "waiting").touch()
            while not (home / "release").exists():
                time.sleep(0.02)
            update("agent_message_chunk", content=text("Subagent done on first."))
            update("tool_call", toolCallId="mut-subagent", kind="edit", title="Edit after subagent",
                   status="completed", content=[dict(type="diff", path="work.py", oldText="a\\n", newText="s\\n")])
            conv_dir = home / ".gemini" / "antigravity-cli" / "conversations"
            conv_dir.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(str(conv_dir / f"{sid}.db")) as con:
                con.execute("CREATE TABLE IF NOT EXISTS steps (idx INTEGER PRIMARY KEY, label TEXT)")
                con.execute("INSERT INTO steps (label) VALUES (?)", ("post-subagent-step",))
            update("agent_message_chunk", content=text("⚠ Individual quota reached. Please upgrade your "
                                                      "subscription to increase your limits. Resets in 2h3m13s."))
            send(id=req["id"], result=dict(stopReason="end_turn"))
            continue
        if prompt == "spawn-command":
            import subprocess, time
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(15)"])
            try:
                (home / "waiting").touch()
                while not (home / "release").exists():
                    time.sleep(0.02)
            finally:
                child.terminate()
                try:
                    child.wait(timeout=3)
                except Exception:
                    child.kill()
        if prompt == "write_db_and_reply":
            import sqlite3
            conv_dir = home / ".gemini" / "antigravity-cli" / "conversations"
            conv_dir.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(str(conv_dir / f"{sid}.db")) as con:
                con.execute("CREATE TABLE IF NOT EXISTS steps (idx INTEGER PRIMARY KEY, label TEXT)")
                con.execute("INSERT INTO steps (label) VALUES (?)", ("turn1",))
        if prompt == "silent_disconnect_no_db_write":
            break
        if prompt.strip().endswith("timeout_after_db") or (
                (home / "timeout_on_continue").exists() and "Continue from where" in prompt):
            import sqlite3
            update("agent_message_chunk", content=text("Partial before timeout."))
            update("tool_call", toolCallId="mut-timeout", kind="edit", title="Edit before timeout",
                   status="completed", content=[dict(type="diff", path="work.py", oldText="a\\n", newText="b\\n")])
            conv_dir = home / ".gemini" / "antigravity-cli" / "conversations"
            conv_dir.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(str(conv_dir / f"{sid}.db")) as con:
                con.execute("CREATE TABLE IF NOT EXISTS steps (idx INTEGER PRIMARY KEY, label TEXT)")
                con.execute("INSERT INTO steps (label) VALUES (?)", ("timeout-step",))
            (home / "stalled").touch()
            continue
        if prompt.strip().endswith("disconnect_after_db") or (
                (home / "disconnect_on_continue").exists() and "Continue from where" in prompt):
            import sqlite3
            update("agent_message_chunk", content=text("Partial before drop."))
            update("tool_call", toolCallId="mut-drop", kind="edit", title="Edit before drop",
                   status="completed", content=[dict(type="diff", path="work.py", oldText="a\\n", newText="c\\n")])
            conv_dir = home / ".gemini" / "antigravity-cli" / "conversations"
            conv_dir.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(str(conv_dir / f"{sid}.db")) as con:
                con.execute("CREATE TABLE IF NOT EXISTS steps (idx INTEGER PRIMARY KEY, label TEXT)")
                con.execute("INSERT INTO steps (label) VALUES (?)", ("drop-step",))
            break
        if prompt.strip().endswith("quota_drop_after_db"):
            import sqlite3
            update("tool_call", toolCallId="mut-qdrop", kind="edit", title="Edit before quota drop",
                   status="completed", content=[dict(type="diff", path="work.py", oldText="a\\n", newText="q\\n")])
            conv_dir = home / ".gemini" / "antigravity-cli" / "conversations"
            conv_dir.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(str(conv_dir / f"{sid}.db")) as con:
                con.execute("CREATE TABLE IF NOT EXISTS steps (idx INTEGER PRIMARY KEY, label TEXT)")
                con.execute("INSERT INTO steps (label) VALUES (?)", ("quota-drop-step",))
            print("RESOURCE_EXHAUSTED: quota exceeded", file=sys.stderr, flush=True)
            break
        if prompt == "hang":
            continue
        if prompt == "disconnect":
            break
        if prompt == "rpc_error":
            send(id=req["id"], error=dict(code=-32000, message="Backend internal failure"))
            continue
        if prompt.strip().endswith("quota_before_edit") and home.name == "first":
            send(id=req["id"], error=dict(code=429, message="RESOURCE_EXHAUSTED: quota exceeded"))
            continue
        if prompt.strip().endswith("quota_after_edit") and home.name == "first":
            update("tool_call", toolCallId="mut", kind="edit", title="Edit file", status="completed",
                   content=[dict(type="diff", path="test.py", oldText="a\\n", newText="b\\n")])
            send(id=req["id"], error=dict(code=429, message="RESOURCE_EXHAUSTED: quota exceeded"))
            continue
        if prompt.strip().endswith("banner_before_edit") and home.name == "first":
            update("agent_message_chunk", content=text("⚠ Individual quota reached. Please upgrade your "
                                                      "subscription to increase your limits. Resets in 2h3m13s."))
            send(id=req["id"], result=dict(stopReason="end_turn"))
            continue
        if prompt.strip().endswith("banner_after_read") and home.name == "first":
            update("tool_call_update", toolCallId="one", status="completed")
            update("agent_message_chunk", content=text("⚠ Individual quota reached. Please upgrade your "
                                                      "subscription to increase your limits. Resets in 2h3m13s."))
            send(id=req["id"], result=dict(stopReason="end_turn"))
            continue
        if prompt.strip().endswith("banner_before_edit_all"):
            update("agent_message_chunk", content=text("⚠ Individual quota reached. Please upgrade your "
                                                      "subscription to increase your limits. Resets in 2h3m13s."))
            send(id=req["id"], result=dict(stopReason="end_turn"))
            continue
        if (prompt.strip().endswith("banner_after_edit_db") and home.name == "first") or (
                home.name == "second" and (home / "banner_on_continue").exists()
                and "Continue from where" in prompt):
            import sqlite3
            update("agent_message_chunk", content=text(f"Progress on {home.name}."))
            update("tool_call", toolCallId=f"mut-{home.name}", kind="edit",
                   title=f"Edit on {home.name}", status="completed",
                   content=[dict(type="diff", path="work.py", oldText="a\\n", newText=f"{home.name}\\n")])
            conv_dir = home / ".gemini" / "antigravity-cli" / "conversations"
            conv_dir.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(str(conv_dir / f"{sid}.db")) as con:
                con.execute("CREATE TABLE IF NOT EXISTS steps (idx INTEGER PRIMARY KEY, label TEXT)")
                con.execute("INSERT INTO steps (label) VALUES (?)", (f"step-{home.name}",))
            brain = home / ".gemini" / "antigravity-cli" / "brain" / sid
            brain.mkdir(parents=True, exist_ok=True)
            (brain / "plan.md").write_text(f"# {home.name}\\n", encoding="utf-8")
            update("agent_message_chunk", content=text("⚠ Individual quota reached. Please upgrade your "
                                                      "subscription to increase your limits. Resets in 98h50m47s."))
            send(id=req["id"], result=dict(stopReason="end_turn"))
            continue
        if (prompt.strip().endswith("rpc_after_read_stale-null")
                or prompt.strip().endswith("rpc_after_read_stale-active")) and home.name == "first":
            update("tool_call_update", toolCallId="one", status="completed")
            stale_status = "in_progress" if prompt.strip().endswith("stale-active") else None
            update("tool_call_update", toolCallId="one", status=stale_status,
                   content=[dict(type="content", content=text("result"))])
            send(id=req["id"], error=dict(code=429, message="RESOURCE_EXHAUSTED: quota exceeded"))
            continue
        if prompt.strip().endswith("rpc_after_edit_db") and home.name == "first":
            import sqlite3
            update("tool_call", toolCallId="mut-rpc", kind="edit", title="Edit before 429", status="completed",
                   content=[dict(type="diff", path="work.py", oldText="a\\n", newText="b\\n")])
            conv_dir = home / ".gemini" / "antigravity-cli" / "conversations"
            conv_dir.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(str(conv_dir / f"{sid}.db")) as con:
                con.execute("CREATE TABLE IF NOT EXISTS steps (idx INTEGER PRIMARY KEY, label TEXT)")
                con.execute("INSERT INTO steps (label) VALUES (?)", ("rpc-step-first",))
            send(id=req["id"], error=dict(code=429, message="RESOURCE_EXHAUSTED: quota exceeded"))
            continue
        if prompt.strip().endswith("review"):
            send(id=999, method="session/request_permission", params=dict(
                sessionId=sid,
                toolCall=dict(toolCallId="perm1", kind="execute", title="Run git push",
                              rawInput=dict(CommandLine="git push origin main")),
                options=[
                    dict(optionId="allow_once", name="Allow once", kind="allow_once"),
                    dict(optionId="reject_once", name="Reject", kind="reject_once"),
                ],
            ))
            answer = json.loads(sys.stdin.readline())
            assert answer["id"] == 999
            outcome = answer["result"]["outcome"]
            with log.open("a") as f:
                if outcome.get("outcome") == "selected":
                    print("approved:" + outcome["optionId"], file=f)
                else:
                    print("denied", file=f)
        update("tool_call", toolCallId="two", kind="edit", title="Edit file", status="completed",
               content=[dict(type="diff", path="test.py", oldText="old = 1\\n", newText="new = 2\\n")])
        update("tool_call", toolCallId="three", kind="execute", title="Run checks", status="completed",
               rawInput=dict(CommandLine="pytest -q"))
        update("tool_call_update", toolCallId="one", status="completed",
               content=[dict(type="content", content=text("file output"))])
        update("usage_update", used=42000, size=1048576)
        reply_text = "saw-image" if any(b.get("type") == "image" for b in blocks) else "answer"
        update("agent_message_chunk", content=text(reply_text[:3]))
        update("agent_message_chunk", content=text(reply_text[3:]))
        result = dict(stopReason="end_turn", _meta=dict(antigravity=dict(turnUsage=dict(
                      inputTokens=320, outputTokens=16, cachedReadTokens=80, thoughtTokens=6))))
    else:
        raise AssertionError(method)
    send(id=req["id"], result=result)
'''


@pytest.fixture
def neon(tmp_path, monkeypatch):
    exe = tmp_path / "agy"
    exe.write_text(f"#!{sys.executable}\n" + PEER)
    exe.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("AGY_ADC_AUTH", "1")
    subs._credits_cache.clear()
    homes = [tmp_path / n for n in ("first", "second")]
    for home in homes:
        home.mkdir()
    a = routed(tmp_path, monkeypatch, "neon", agy_homes=list(map(str, homes)), agy_transport="acp",
               reasoning_effort="xhigh", openrouter_credits=True, progress_updates=True)
    remaining = dict.fromkeys(homes, 25)

    def run(owner, args, *, home):
        if args == ["usage", "--json"]:
            return quota(remaining[Path(home)])
        assert args == ["--output-format", "json", "-p", "/config"]
        return {"command": {"data": {"config": {"useG1Credits": False}}}}

    monkeypatch.setattr(subs, "_run", run)
    monkeypatch.setattr(agent.Agent, "call_model", lambda self: pytest.fail("unexpected fallback"))
    try:
        yield a, homes, remaining
    finally:
        a.close_neon()
        subs._credits_cache.clear()


def test_acp_selects_carbon_on_the_live_antigravity_session(neon):
    a, homes, _ = neon
    assert a.submit("hello") == ("replied", "answer")
    child = a._neon_client.proc
    a.cfg.update(model=subs.CARBON, reasoning_effort="high")
    assert a.submit("follow") == ("replied", "answer") and a._neon_client.proc is child
    records = [json.loads(ln) for ln in (homes[0] / "meta.jsonl").read_text().splitlines()]
    assert [r["params"]["modelId"] for r in records if r["method"] == "session/set_model"] == [
        "gemini-4-neon-xhigh", "gemini-4-carbon-high"]
    a.cfg["reasoning_effort"] = "xhigh"
    status, advice = a.submit("invalid effort")
    assert status == "error" and "low, medium or high" in advice


def test_acp_streams_preserves_home_reuses_worker_across_effort_and_hands_off(neon):
    a, homes, remaining = neon
    real_home = os.environ.get("HOME")
    events = []
    a.observer = lambda kind, data: events.append((kind, data))
    assert a.submit("hello") == ("replied", "answer")
    assert [d["data"]["delta"] for k, d in events if k == "stream" and d["event"] == "response.output_text.delta"] == [
        "ans", "wer"]
    assert any(k == "stream" and d["event"] == "response.reasoning_summary_text.delta" for k, d in events)
    assert any(k == "agy_plan" and len(d["entries"]) == 2 for k, d in events)
    tools = [d for k, d in events if k == "agy_tool"]
    assert len(tools) == 4 and len({d["id"] for d in tools}) == 3
    assert [d["title"] for d in tools] == ["Read a file", "Edit file", "Run checks", "Read a file"]
    assert all(len(d["id"]) == 32 and d["id"] not in {"one", "two", "three"} for d in tools)
    assert tools[0]["id"] == tools[3]["id"]
    assert tools[1]["paths"] == ["test.py"] and tools[1]["tool_kind"] == "edit" and "+new = 2" in tools[1]["diff"]
    assert tools[2]["tool_kind"] == "execute" and tools[2]["command"] == "pytest -q"
    assert tools[3]["output"] == "file output" and tools[3]["title"] == "Read a file"
    assert a.meta["tool_calls"] == 3 and a.meta["bash_calls"] == 1
    # Total input = uncached (320) + cached (80) = 400 so cached% never exceeds 100%; context uses usage_update.used.
    assert a.meta["input_tokens"] == 400 and a.meta["cached_tokens"] == 80 and a.meta["reasoning_tokens"] == 6
    assert a.meta["last_context_tokens"] == 42000
    # Arbitrary rawInput["hidden"] and unrelated sessions never leak; raw tool output stays out of journal & transcript.
    assert not any(word in json.dumps(events) for word in ("secret_internal", "unrelated"))
    journal_text = (a.h / "log/journal.jsonl").read_text()
    assert "file output" not in journal_text and "Inspecting files" not in journal_text
    assert "Edit file" in journal_text  # lightweight tool metadata IS persisted for reloads/exports
    assert "file output" not in json.dumps(a.items) and "Inspecting files" not in json.dumps(a.items)

    # Real HOME was preserved (profile isolation used --gemini-dir), yolo mode is default (no --sandbox,
    # no session/set_mode downgrade, no bundled default customizations), and progress.PROMPT was appended via _meta.
    records = [json.loads(ln) for ln in (homes[0] / "meta.jsonl").read_text().splitlines()]
    new_req = next(r for r in records if r["method"] == "session/new")
    assert new_req["home"] == real_home and "--gemini-dir" in new_req["argv"]
    assert "--dangerously-skip-permissions" in new_req["argv"] and "--sandbox" not in new_req["argv"]
    assert "--include-default-customizations=false" in new_req["argv"]
    assert not any(r["method"] == "session/set_mode" for r in records)
    assert "Progress updates" in new_req["params"]["_meta"]["antigravity"]["systemPrompt"]["append"]

    # Effort change reuses the live ACP worker via session/set_model without restarting.
    child = a._neon_client.proc
    a.cfg["reasoning_effort"] = "medium"
    assert a.submit("follow") == ("replied", "answer") and a._neon_client.proc is child
    # Trailing !command / [harness] notes preserve the live ACP session too.
    a.add_user_context("I ran this command myself:\n$ echo hi\nhi\n[exit 0]")
    assert a.submit("after shell") == ("replied", "answer") and a._neon_client.proc is child

    a.close_neon()
    assert child.poll() is not None
    assert "session/close" in (homes[0] / "events").read_text()

    # Restart resumes cleanly and hands off when profile 1 runs out of quota.
    b = agent.Agent(a.h)
    b.start()
    try:
        assert b.submit("again") == ("replied", "answer")
        log = (homes[0] / "events").read_text()
        assert log.count("initialize") == 2 and log.count("session/new") == log.count("session/resume") == 1
        remaining[homes[0]] = 0
        child = b._neon_client.proc
        assert b.submit("switch") == ("replied", "answer") and child.poll() is not None
        assert b.meta["antigravity"]["home"] == str(homes[1])
        assert "session/resume" not in (homes[1] / "events").read_text()
        assert "exhausted" in ui.profile_rows(b)[0]
        assert "25%" in ui.profile_rows(b)[1]
        assert b.meta["cost_usd"] == 0
    finally:
        b.close_neon()


def test_acp_interactive_permission_approve_and_non_interactive_deny(neon):
    a, homes, _ = neon
    seen = []

    def handler(req):
        seen.append(req)
        return {"option_id": "allow_once"}

    a.permission_handler = handler
    assert a.submit("review") == ("replied", "answer")
    assert len(seen) == 1 and seen[0]["title"] == "Run git push" and seen[0]["command"] == "git push origin main"
    assert "approved:allow_once" in (homes[0] / "events").read_text()

    # Without an interactive handler, FreeHand never grants permissions and names the tool in the error.
    a.permission_handler = None
    status, err = a.submit("review")
    assert status == "error" and "Run git push" in err and "approval" in err and "No task was replayed" in err
    assert not err.startswith("Antigravity Antigravity")
    assert "denied" in (homes[0] / "events").read_text()


def test_acp_supports_images_fork_and_stale_resume_fallback(neon, tmp_path):
    a, homes, _ = neon
    img = agent.image_part(PNG)
    assert a.submit("inspect this", [img]) == ("replied", "saw-image")
    # Subsequent turn on a session with an image in history still works over ACP.
    assert a.submit("follow up") == ("replied", "answer")

    # Forking a Neon session uses native session/fork when branching at the tip.
    fork_dir = session.fork(a.h)
    forked = agent.Agent(fork_dir)
    forked.start()
    try:
        assert forked.submit("on branch") == ("replied", "answer")
        assert forked.meta["antigravity"]["id"] == "forked-first"
        assert "session/fork" in (homes[0] / "events").read_text()
    finally:
        forked.close_neon()

    # A stale/purged external conversation ID falls back cleanly to session/new with visible history.
    a.close_neon()
    a.meta["antigravity"]["id"] = "stale-session"
    a.save_meta()
    assert a.submit("recover") == ("replied", "answer")
    assert a.meta["antigravity"]["id"] == "conversation-first"


def test_acp_fast_settings_check_no_project_workspace_and_rpc_error_detail(neon, tmp_path):
    a, homes, _ = neon
    # When settings.json explicitly has useG1Credits: false, no extra `agy -p /config` process is needed.
    cfg_dir = homes[0] / ".gemini/antigravity-cli"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "settings.json").write_text(json.dumps({"useG1Credits": False}))
    config_calls = []
    orig_run = subs._run

    def spy_run(owner, args, *, home):
        if "-p" in args:
            config_calls.append(args)
        return orig_run(owner, args, home=home)

    subs._run = spy_run
    try:
        assert a.submit("hello") == ("replied", "answer")
        assert config_calls == []
    finally:
        subs._run = orig_run

    # JSON-RPC errors surface sanitized details without double "Antigravity Antigravity" prefix.
    status, err = a.submit("rpc_error")
    assert status == "error" and "Backend internal failure" in err
    assert not err.startswith("Antigravity Antigravity")

    # A "No project" isolated workspace (project: None in session.json) is allowed even with project_instructions=False.
    (a.h / "session.json").write_text(json.dumps({"id": a.h.name, "cwd": str(tmp_path), "project": None}))
    a.cfg["project_instructions"] = False
    assert a.submit("hello") == ("replied", "answer")


@pytest.mark.parametrize("prompt", ["review", "disconnect"])
def test_acp_never_replays_or_grants_permissions(neon, prompt):
    a, homes, _ = neon
    status, err = a.submit(prompt)
    assert status == "error" and "No task was replayed" in err
    log = (homes[0] / "events").read_text()
    assert log.count("session/prompt") == 1 and a._neon_client is None and "antigravity" not in a.meta
    assert not (homes[1] / "events").exists()
    if prompt == "review":
        assert "denied" in log and "approval" in err


def test_acp_cancel_stops_the_remote_turn(neon):
    a, homes, _ = neon
    started = threading.Event()
    a.observer = lambda kind, data: started.set() if kind == "agy_tool" else None
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(a.submit, "hang")
        try:
            assert started.wait(5)
            child = a._neon_client.proc
        finally:
            a.cancel()
        with pytest.raises(agent.Cancelled):
            pending.result(timeout=5)
    assert "session/cancel" in (homes[0] / "events").read_text()
    assert a._neon_client is None and child.poll() is not None


def test_acp_blocks_google_credits_before_launch(neon, monkeypatch):
    a, homes, _ = neon
    monkeypatch.setattr(subs, "_run", lambda *args, **kwargs: quota(10) if args[1][0] == "usage" else
                        {"command": {"data": {"config": {"useG1Credits": True}}}})
    status, err = a.submit("hello")
    assert status == "error" and "Google AI credits off" in err
    assert not (homes[0] / "events").exists()


def test_tui_folds_agy_tools_and_expands_with_ctrl_o(tmp_path):
    buf = io.StringIO()
    r = ui.Renderer(Console(file=buf, force_terminal=False, width=80), live=True)
    r("agy_tool", {"id": "1", "first": True, "tool_kind": "read", "title": "Read file", "status": "completed",
                   "paths": ["a.py"], "command": "", "diff": "", "output": "line1\nline2"})
    r("agy_tool", {"id": "2", "first": True, "tool_kind": "edit", "title": "Edit file", "status": "completed",
                   "paths": ["b.py"], "command": "", "diff": "+x = 1", "output": ""})
    r("agy_tool", {"id": "3", "first": True, "tool_kind": "execute", "title": "Run tests", "status": "completed",
                   "paths": [], "command": "pytest", "diff": "", "output": "ok"})
    assert r.agy_group is not None
    folded = r.agy_group_text(r.agy_group).plain
    assert "Read 1 file, edited 1 file, ran 1 command" in folded
    assert "line1" not in folded and "pytest" not in folded
    r.expanded = True
    detailed = r.agy_group_text(r.agy_group).plain
    assert "$ pytest" in detailed and "+x = 1" in detailed and "line1" in detailed
    assert r.last_output is not None


def test_controller_web_permission_roundtrip_and_history_replay(neon, tmp_path):
    a, homes, _ = neon
    ctl = control.Controller(a.h, tmp_path)
    ctl.agent.cfg.update(a.cfg)
    events = []
    perm_seen = threading.Event()

    def on_event(ev):
        events.append(ev)
        if ev.get("type") == "agy_permission_request":
            perm_seen.set()

    ctl.listeners.append(on_event)
    try:
        assert ctl.send("review") == "started"
        assert perm_seen.wait(5)
        st = ctl.state()
        assert st["pending_permission"] and st["pending_permission"]["title"] == "Run git push"
        ctl.answer_permission(st["pending_permission"]["id"], option_id="allow_once")
        ctl.worker.join(timeout=10)
        assert not ctl.busy
        assert "approved:allow_once" in (homes[0] / "events").read_text()
        hist = control.history(a.h)
        agy_tools = [e for e in hist if e["type"] == "tool" and e["name"] == "agy"]
        assert len(agy_tools) == 3
        assert any(t["args"].get("diff") for t in agy_tools)
        assert any(t["args"].get("command") == "pytest -q" for t in agy_tools)
        html = export.export_html(a.h)
        assert "pytest -q" in html and "Edit file" in html
    finally:
        ctl.closed = True
        ctl.agent.close_neon()
        ctl._wake_server.close()


def test_antigravity_limits_reader_and_local_title_connection(tmp_path, monkeypatch):
    from fakes import FakeResponses, say
    fake = tmp_path / "agy"
    payload = {
        "status": "SUCCESS",
        "command": {"data": {"groups": [{"name": "Gemini Models", "buckets": [
            {"window": "5h", "remaining_fraction": 0.75, "reset_time": "2099-01-01T00:00:00Z"},
            {"window": "weekly", "remaining_fraction": 0.90, "reset_time": "2099-01-02T00:00:00Z"},
        ]}]}},
    }
    fake.write_text(f"#!{sys.executable}\nimport json; print(json.dumps({payload!r}))\n")
    fake.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    slot = tmp_path / "slot1"
    slot.mkdir()
    neon_cfg = {"provider": "openai-chat", "model": subs.NEON, "auth": "api_key",
                "api_base": subs.OPENROUTER, "api_key_env": subs.KEY, "subscription_route": "neon",
                "agy_homes": [str(slot)]}
    srv = FakeResponses([[say("Short Local Title")]])
    try:
        local_cfg = {"provider": "openai-responses", "model": "local-small", "auth": "none", "api_base": srv.url}
        session.write_settings({**neon_cfg, "active_connection": "neon",
                                "agy_profile_names": {str(slot): "Research"},
                                "title_connection": "local",
                                "connections": {"neon": {"name": "Neon", "config": neon_cfg},
                                                "local": {"name": "Local", "config": local_cfg}}})
        limits._cache.clear()
        got = limits.read("antigravity", fresh=True)
        assert got["state"] == "ok" and got["service"] == "Antigravity" and got["plan"] == "Research"
        assert [(w["id"], w["used_percent"]) for w in got["windows"]] == [("5h", 25.0), ("weekly", 10.0)]

        d = session.create(tmp_path, interactive=True)
        a = agent.Agent(d)
        a.start()
        a.journal("user", text="Please fix the login redirect")
        a.journal("assistant", text="Fixed the login redirect.")
        assert session.auto_title(d) == "Short Local Title"
    finally:
        srv.close()
        limits._cache.clear()


def test_acp_keeps_mcp_bash_first_by_default_and_forwards_when_opted_in(neon, monkeypatch):
    a, homes, _ = neon
    orig = session.load_settings
    monkeypatch.setattr(session, "load_settings", lambda: {
        **orig(),
        "mcp_servers": {
            "local_stdio": {"command": "echo", "args": ["hello"], "env": {"FOO": "bar"}},
            "local_http": {"url": "http://127.0.0.1:9999/mcp", "headers": {"X-Test": "1"}},
        },
    })
    # Default: FreeHand keeps MCP behind `freehand mcp` in bash rather than injecting tools into agy.
    assert a.submit("hello") == ("replied", "answer")
    records = [json.loads(ln) for ln in (homes[0] / "meta.jsonl").read_text().splitlines()]
    new_req = next(r for r in records if r["method"] == "session/new")
    assert new_req["params"]["mcpServers"] == []
    # Compact Turn-1 context retains the lightweight `freehand mcp` bash note.
    assert "freehand mcp" in session.context_block(homes[0], project=True, compact=True)

    # Opt-in: agy_forward_mcp=True restarts the worker and forwards global MCP servers on session/resume.
    a.cfg["agy_forward_mcp"] = True
    assert a.submit("follow") == ("replied", "answer")
    records = [json.loads(ln) for ln in (homes[0] / "meta.jsonl").read_text().splitlines()]
    res_reqs = [r for r in records if r["method"] == "session/resume"]
    assert res_reqs and {s["name"] for s in res_reqs[-1]["params"]["mcpServers"]} == {"local_stdio", "local_http"}


def test_tui_permission_modal_roundtrip(neon, tmp_path, monkeypatch):
    from prompt_toolkit.output import DummyOutput
    a, homes, _ = neon
    app = ui.Interactive(a.h, tmp_path, pt_output=DummyOutput())
    app.agent.cfg.update(a.cfg)
    selected_titles = []

    class FakePrompt:
        def interrupt_for_permission(self):
            # Simulate main TUI loop waking immediately and invoking _resolve_permission.
            threading.Thread(target=app._resolve_permission, daemon=True).start()
            return True

    def fake_select(title, rows, **kwargs):
        selected_titles.append((title, rows))
        return 0  # Allow once

    app.prompt = FakePrompt()
    monkeypatch.setattr(app, "select", fake_select)
    try:
        assert app.agent.submit("review") == ("replied", "answer")
        assert selected_titles and "Run git push" in selected_titles[0][0]
        assert "approved:allow_once" in (homes[0] / "events").read_text()
    finally:
        app.agent.close_neon()


def test_openrouter_fallback_injects_compact_context_resets_compaction_and_consumes_once(neon, tmp_path, monkeypatch):
    from freehand.runtime import compaction, providers
    a, homes, remaining = neon
    monkeypatch.setattr(agent.Agent, "call_model", _ORIG_CALL_MODEL)
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path / ".fh"))
    (tmp_path / ".fh").mkdir(exist_ok=True)
    (tmp_path / ".fh" / "AGENTS.md").write_text("USER_AGENT_RULE_XYZ\n", encoding="utf-8")

    # Turn 1 on agy with compact Turn-1 context (no user_instructions in transcript.json).
    compact_msg = session.context_block(tmp_path, project=True, compact=True) + "hello"
    assert "<user_instructions" not in compact_msg
    assert a.submit(compact_msg) == ("replied", "answer")
    # Simulate large agy internal context that exceeds OpenRouter's compaction threshold.
    a.cfg["context_window"] = 100_000
    a.cfg["compaction"] = {"enabled": True, "threshold_tokens": 50_000, "reserve_tokens": 16_384, "keep_recent_tokens": 20_000}
    a.meta["last_context_tokens"] = 95_000
    a.save_meta()

    # Exhaust both profiles and enable one-turn paid fallback (/credits once).
    for h in homes:
        remaining[h] = 0
    session.set_credits(a, "once")
    monkeypatch.setattr(providers, "api_key", lambda env: "fake-key")
    monkeypatch.setattr(compaction, "prepare", lambda *args, **kw: pytest.fail("agy context size must not trigger compaction"))
    sent_bodies = []

    def fake_post(owner, url, headers, body, read):
        sent_bodies.append(body)
        return {"choices": [{"finish_reason": "stop", "message": {"content": "paid answer"}}],
                "usage": {"prompt_tokens": 800, "completion_tokens": 20, "cost": 0.03}}

    monkeypatch.setattr(providers, "_post", fake_post)
    assert a.submit("continue via openrouter") == ("replied", "paid answer")
    assert len(sent_bodies) == 1
    sys_msg = sent_bodies[0]["messages"][0]["content"]
    assert "USER_AGENT_RULE_XYZ" in sys_msg
    assert "Handoff from Antigravity" in sys_msg
    assert "apply_patch" not in sys_msg and "`bash`" in sys_msg
    assert "Edit file" in sys_msg and "pytest -q" in sys_msg
    assert "secret_internal" not in sys_msg and "Inspecting files" not in sys_msg
    # transcript.json itself stays untouched by the outbound system addon.
    assert "USER_AGENT_RULE_XYZ" not in json.dumps(a.items)
    # /credits once automatically resets back to False after the paid turn completes.
    assert a.cfg["openrouter_credits"] is False
    assert json.loads((a.h / "config.json").read_text())["openrouter_credits"] is False


def test_warm_agy_resume_after_openrouter_turn_and_bounded_handoff(neon, monkeypatch):
    from freehand.runtime import providers
    a, homes, remaining = neon
    monkeypatch.setattr(agent.Agent, "call_model", _ORIG_CALL_MODEL)
    assert a.submit("hello") == ("replied", "answer")
    assert a.meta["antigravity"]["id"] == "conversation-first"

    # Turn 2: exhaust profiles, run an OpenRouter turn that executes a tool call and replies.
    for h in homes:
        remaining[h] = 0
    session.set_credits(a, "once")
    monkeypatch.setattr(providers, "api_key", lambda env: "fake-key")
    step = [0]

    def fake_post(owner, url, headers, body, read):
        step[0] += 1
        if step[0] == 1:
            return {"choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": "",
                "tool_calls": [{"id": "c1", "type": "function",
                                "function": {"name": "bash",
                                             "arguments": json.dumps({"command": "echo hi", "description": "Say hi"})}}]
            }}], "usage": {"prompt_tokens": 500, "completion_tokens": 15, "cost": 0.01}}
        return {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "or done"}}],
                "usage": {"prompt_tokens": 600, "completion_tokens": 10, "cost": 0.01}}

    monkeypatch.setattr(providers, "_post", fake_post)
    monkeypatch.setattr(a, "tool_bash", lambda args, k: "hi\n[exit 0, 0.1s]")
    assert a.submit("run echo on openrouter") == ("replied", "or done")
    assert a.meta.get("antigravity_prev", {}).get("id") == "conversation-first"

    # Turn 3: quota returns on Profile 1 -> resumes warm conversation-first with OpenRouter delta (including tool summary).
    remaining[homes[0]] = 50
    for h in homes:
        key = a._profile_keys.get(str(h))
        if key:
            subs.cooldowns.clear(key)
    a.agy_balances.clear()
    assert a.submit("back on agy") == ("replied", "answer")
    assert "antigravity_prev" not in a.meta
    assert a.meta["antigravity"]["id"] == "conversation-first"
    records = [json.loads(ln) for ln in (homes[0] / "meta.jsonl").read_text().splitlines()]
    assert any(r["method"] == "session/resume" for r in records)
    last_prompt = [r for r in records if r["method"] == "session/prompt"][-1]["params"]["prompt"][0]["text"]
    assert "Intervening turn(s) ran via OpenRouter" in last_prompt
    assert "echo hi" in last_prompt and "[exit 0, 0.1s]" in last_prompt and "or done" in last_prompt

    # Verify cold handoff bounds very long histories without losing first or last turns.
    long_hist = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"turn-{i} " + ("x" * 2000)} for i in range(40)]
    bounded = subs._format_history_turns(long_hist, max_chars=8000)
    assert len(bounded) <= 8200 and "turn-0" in bounded and "turn-39" in bounded and "omitted for length" in bounded


def test_max_fallback_usd_caps_openrouter_without_blocking_subscription(neon, monkeypatch):
    from freehand.runtime import providers
    a, homes, remaining = neon
    monkeypatch.setattr(agent.Agent, "call_model", _ORIG_CALL_MODEL)
    a.cfg["max_fallback_usd"] = 0.05
    for h in homes:
        remaining[h] = 0
    session.set_credits(a, True)
    monkeypatch.setattr(providers, "api_key", lambda env: "fake-key")
    monkeypatch.setattr(providers, "_post", lambda *args: {
        "choices": [{"finish_reason": "stop", "message": {"content": "paid once"}}],
        "usage": {"prompt_tokens": 500, "completion_tokens": 10, "cost": 0.06},
    })
    assert a.submit("first paid") == ("replied", "paid once")
    assert a.meta["fallback_usd"] == 0.06
    # Next turn while still exhausted hits max_fallback_usd before making another OpenRouter call.
    monkeypatch.setattr(providers, "_post", lambda *args: pytest.fail("exceeded max_fallback_usd"))
    status, summary = a.submit("second paid")
    assert status == "stopped_max_cost" and "max_fallback_usd=$0.05" in summary
    # Subscription turns are NOT blocked by max_fallback_usd once quota returns.
    remaining[homes[0]] = 50
    for h in homes:
        key = a._profile_keys.get(str(h))
        if key:
            subs.cooldowns.clear(key)
    a.agy_balances.clear()
    assert a.submit("hello") == ("replied", "answer")


def test_midturn_quota_rollover_only_before_mutation(neon):
    a, homes, _ = neon
    # Pre-mutation 429 on Profile 1 safely rolls over to Profile 2.
    assert a.submit("quota_before_edit") == ("replied", "answer")
    assert a.meta["antigravity"]["id"] == "conversation-second"
    assert a.agy_balances[str(homes[0])][0] == "exhausted"
    assert (homes[1] / "events").exists()

    # Post-mutation 429 stops cleanly without rolling over or replaying.
    a.close_neon()
    a.meta.pop("antigravity", None)
    a.agy_balances.clear()
    for h in homes:
        key = a._profile_keys.get(str(h))
        if key:
            subs.cooldowns.clear(key)
    (homes[1] / "events").unlink()
    status, err = a.submit("quota_after_edit")
    assert status == "error" and "workspace actions had already started" in err
    assert not (homes[1] / "events").exists()


def test_openrouter_xhigh_effort_falls_back_to_high_on_400(neon, monkeypatch):
    from freehand.runtime import providers
    a, homes, remaining = neon
    monkeypatch.setattr(agent.Agent, "call_model", _ORIG_CALL_MODEL)
    a.cfg["reasoning_effort"] = "xhigh"
    for h in homes:
        remaining[h] = 0
    session.set_credits(a, "once")
    monkeypatch.setattr(providers, "api_key", lambda env: "fake-key")
    efforts = []

    def fake_post(owner, url, headers, body, read):
        efforts.append((body.get("reasoning") or {}).get("effort"))
        if efforts[-1] == "xhigh":
            raise providers.HTTPStatusError(400, json.dumps({"error": {"message": "Unsupported reasoning_effort xhigh"}}))
        return {"choices": [{"finish_reason": "stop", "message": {"content": "ok at high"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.01}}

    monkeypatch.setattr(providers, "_post", fake_post)
    assert a.submit("run xhigh") == ("replied", "ok at high")
    assert efforts == ["xhigh", "high"]
    assert a.cfg["reasoning_effort"] == "xhigh"  # saved effort preserved


def test_refresh_quotas_wakes_paused_subscription_wait(neon, tmp_path, monkeypatch):
    a, homes, remaining = neon
    for h in homes:
        remaining[h] = 0
    c = control.Controller(a.h, tmp_path)
    c.agent.cfg.update(a.cfg)
    session.set_credits(c.agent, False)
    paused = threading.Event()
    orig_observe = c.observe

    def spy_observe(kind, data):
        orig_observe(kind, data)
        if kind == "retry" and data.get("layer") == "subscription":
            paused.set()

    c.agent.observer = spy_observe
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(c.agent.submit, "hello")
            assert paused.wait(5), "turn did not pause on exhausted quota"
            remaining[homes[0]] = 50
            c.refresh_quotas()
            assert fut.result(timeout=10) == ("replied", "answer")
    finally:
        c.closed = True
        c.agent.close_neon()


def test_cross_profile_agy_cycles_state_and_resumes_without_handoff(neon, monkeypatch):
    import sqlite3
    import stat

    a, homes, remaining = neon
    monkeypatch.setattr(subs, "login_status", lambda h: (True, subs.cooldowns.account_key("neon", h)))

    def write_conv_db(profile: Path, cid: str, step_label: str) -> None:
        conv_dir = profile / ".gemini/antigravity-cli/conversations"
        conv_dir.mkdir(parents=True, exist_ok=True)
        db = conv_dir / f"{cid}.db"
        with sqlite3.connect(str(db)) as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("CREATE TABLE IF NOT EXISTS steps (idx INTEGER PRIMARY KEY, label TEXT)")
            con.execute("INSERT OR REPLACE INTO steps VALUES ((SELECT COALESCE(MAX(idx), 0) + 1 FROM steps), ?)",
                        (step_label,))
        brain = profile / ".gemini/antigravity-cli/brain" / cid
        brain.mkdir(parents=True, exist_ok=True)
        (brain / "plan.md").write_text(f"# {step_label}\n", encoding="utf-8")
        # Plant a credential file and a symlink inside brain/ to verify neither is ever copied across profiles.
        cred = profile / ".gemini/antigravity-cli/antigravity-oauth-token"
        cred.write_text(f"token-for-{profile.name}", encoding="utf-8")
        link = brain / "evil-link"
        if not link.exists() and not link.is_symlink():
            link.symlink_to(cred)

    # Turn 1 on Profile 1 creates conversation-first + its SQLite trajectory DB.
    assert a.submit("hello") == ("replied", "answer")
    cid = a.meta["antigravity"]["id"]
    assert cid == "conversation-first"
    write_conv_db(homes[0], cid, "turn1-on-p1")

    # Profile 1 runs out of quota -> cycles to Profile 2 natively via synced DB + session/resume (NO text handoff!).
    remaining[homes[0]] = 0
    assert a.submit("continue on p2") == ("replied", "answer")
    assert a.meta["antigravity"]["id"] == cid
    assert a.meta["antigravity"]["home"] == str(homes[1])

    p2_db = homes[1] / ".gemini/antigravity-cli/conversations" / f"{cid}.db"
    assert p2_db.is_file() and stat.S_IMODE(p2_db.stat().st_mode) == 0o600
    with sqlite3.connect(str(p2_db)) as con:
        labels = [r[0] for r in con.execute("SELECT label FROM steps ORDER BY idx").fetchall()]
    assert labels == ["turn1-on-p1"]
    assert (homes[1] / ".gemini/antigravity-cli/brain" / cid / "plan.md").read_text() == "# turn1-on-p1\n"
    assert not (homes[1] / ".gemini/antigravity-cli/brain" / cid / "evil-link").exists()
    assert not (homes[1] / ".gemini/antigravity-cli/antigravity-oauth-token").exists()

    p2_records = [json.loads(ln) for ln in (homes[1] / "meta.jsonl").read_text().splitlines()]
    assert any(r["method"] == "session/resume" and r["params"]["sessionId"] == cid for r in p2_records)
    assert not any(r["method"] == "session/new" for r in p2_records)
    p2_prompt = [r for r in p2_records if r["method"] == "session/prompt"][-1]["params"]["prompt"][0]["text"]
    assert p2_prompt == "continue on p2"  # zero text handoff on agy -> agy!

    # Profile 2 updates the trajectory DB, then runs out while Profile 1 resets -> cycles back P2 -> P1 natively!
    write_conv_db(homes[1], cid, "turn2-on-p2")
    remaining[homes[1]] = 0
    remaining[homes[0]] = 50
    for h in homes:
        key = a._profile_keys.get(str(h))
        if key:
            subs.cooldowns.clear(key)
    a.agy_balances.clear()
    assert a.submit("back on p1") == ("replied", "answer")
    assert a.meta["antigravity"]["id"] == cid and a.meta["antigravity"]["home"] == str(homes[0])
    with sqlite3.connect(str(homes[0] / ".gemini/antigravity-cli/conversations" / f"{cid}.db")) as con:
        labels = [r[0] for r in con.execute("SELECT label FROM steps ORDER BY idx").fetchall()]
    assert labels == ["turn1-on-p1", "turn2-on-p2"]
    assert (homes[0] / ".gemini/antigravity-cli/brain" / cid / "plan.md").read_text() == "# turn2-on-p2\n"
    p1_records = [json.loads(ln) for ln in (homes[0] / "meta.jsonl").read_text().splitlines()]
    last_p1_prompt = [r for r in p1_records if r["method"] == "session/prompt"][-1]["params"]["prompt"][0]["text"]
    assert last_p1_prompt == "back on p1"

    # A cross-profile resume rejected during setup may fall back cleanly to session/new + handoff.
    (homes[1] / "reject_cross_resume").touch()
    remaining[homes[0]] = 0
    remaining[homes[1]] = 50
    for h in homes:
        key = a._profile_keys.get(str(h))
        if key:
            subs.cooldowns.clear(key)
    a.agy_balances.clear()
    assert a.submit("reject_cross_resume") == ("replied", "answer")
    assert a.meta["antigravity"]["id"] == "conversation-second"
    p2_records2 = [json.loads(ln) for ln in (homes[1] / "meta.jsonl").read_text().splitlines()]
    assert any(r["method"] == "session/new" for r in p2_records2)
    fallback_prompt = [r for r in p2_records2 if r["method"] == "session/prompt"][-1]["params"]["prompt"][0]["text"]
    assert "Previous conversation (for context):" in fallback_prompt and "back on p1" in fallback_prompt


def test_neon_completed_read_trajectory_error_never_starts_fresh_session(neon, monkeypatch):
    import sqlite3

    a, homes, remaining = neon
    monkeypatch.setattr(subs, "login_status", lambda h: (True, subs.cooldowns.account_key("neon", h)))
    assert a.submit("hello") == ("replied", "answer")
    cid = a.meta["antigravity"]["id"]
    conv_dir = homes[0] / ".gemini/antigravity-cli/conversations"
    conv_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(conv_dir / f"{cid}.db")) as con:
        con.execute("CREATE TABLE steps (idx INTEGER PRIMARY KEY, label TEXT)")
        con.execute("INSERT INTO steps VALUES (1, 'completed read')")

    remaining[homes[0]] = 0
    remaining[homes[1]] = 50
    for home in homes:
        key = a._profile_keys.get(str(home))
        if key:
            subs.cooldowns.clear(key)
    a.agy_balances.clear()
    before = [json.loads(line) for line in (homes[1] / "meta.jsonl").read_text().splitlines()] \
        if (homes[1] / "meta.jsonl").exists() else []
    journal_before = (a.h / "log/journal.jsonl").read_text().splitlines()
    status, _ = a.submit("trajectory_after_read")
    assert status == "error"
    records = [json.loads(line) for line in (homes[1] / "meta.jsonl").read_text().splitlines()]
    new_records = records[len(before):]
    assert len([r for r in new_records if r["method"] == "session/prompt"]) == 1
    assert not any(r["method"] == "session/new" for r in new_records)
    journal = [json.loads(line) for line in (a.h / "log/journal.jsonl").read_text().splitlines()]
    current_rows = journal[len(journal_before):]
    assert any(row.get("kind") == "agy_tool" and row.get("tool_kind") == "read"
               and row.get("status") == "completed" for row in current_rows)


@pytest.mark.parametrize("diagnostic", ["quota check OK", "RESOURCE_EXHAUSTED: quota exceeded"])
@pytest.mark.parametrize("warm", [True, False])
def test_neon_quota_stderr_never_rotates_after_completed_read(neon, warm, diagnostic):
    a, homes, _ = neon
    (homes[0] / "quota_stderr").write_text(diagnostic)
    assert a.submit("hello") == ("replied", "answer")
    if not warm:
        a.close_neon()
    first_before = (homes[0] / "events").read_text().splitlines()

    status, err = a.submit("trajectory_after_read")
    assert status == "error" and "Incompatible trajectory signature" in err
    first_after = (homes[0] / "events").read_text().splitlines()
    new_first = first_after[len(first_before):]
    assert new_first.count("session/prompt") == 1
    assert "session/cancel" in new_first
    assert not (homes[1] / "events").exists()


def test_neon_unconfirmed_quota_after_dispatch_never_rotates(neon):
    a, homes, _ = neon
    (homes[0] / "quota_stderr").write_text("RESOURCE_EXHAUSTED: quota exceeded")

    status, _ = a.submit("rpc_error")
    assert status == "error"
    assert (homes[0] / "events").read_text().splitlines().count("session/prompt") == 1
    assert not (homes[1] / "events").exists()


def test_neon_flush_failure_after_prompt_receipt_never_starts_fresh_session(neon, monkeypatch):
    import sqlite3

    a, homes, remaining = neon
    monkeypatch.setattr(subs, "login_status", lambda h: (True, subs.cooldowns.account_key("neon", h)))
    assert a.submit("hello") == ("replied", "answer")
    cid = a.meta["antigravity"]["id"]
    conv_dir = homes[0] / ".gemini/antigravity-cli/conversations"
    conv_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(conv_dir / f"{cid}.db")) as con:
        con.execute("CREATE TABLE steps (idx INTEGER PRIMARY KEY, label TEXT)")
        con.execute("INSERT INTO steps VALUES (1, 'completed read')")
    remaining[homes[0]] = 0
    remaining[homes[1]] = 50
    for home in homes:
        key = a._profile_keys.get(str(home))
        if key:
            subs.cooldowns.clear(key)
    a.agy_balances.clear()

    real_popen = neon_acp.subprocess.Popen
    received = homes[1] / "flush_prompt_received"

    class FlushAfterReceipt:
        def __init__(self, stream):
            self.stream = stream
            self.prompt_pending = False
            self.failed = False

        def write(self, data):
            try:
                request = json.loads(data)
                self.prompt_pending = request.get("method") == "session/prompt"
            except (TypeError, ValueError):
                self.prompt_pending = False
            return self.stream.write(data)

        def flush(self):
            result = self.stream.flush()
            if self.prompt_pending and not self.failed:
                self.failed = True
                wait_until(received.exists, 5, "peer prompt receipt")
                raise OSError("injected flush failure after peer receipt")
            return result

        def __getattr__(self, name):
            return getattr(self.stream, name)

    def popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        proc.stdin = FlushAfterReceipt(proc.stdin)
        return proc

    monkeypatch.setattr(neon_acp.subprocess, "Popen", popen)
    before = (homes[1] / "events").read_text().splitlines() if (homes[1] / "events").exists() else []
    status, err = a.submit("flush_after_receipt")
    assert status == "error" and "after prompt dispatch" in err
    records = (homes[1] / "events").read_text().splitlines()
    new_records = records[len(before):]
    assert new_records.count("session/prompt") == 1
    assert "session/new" not in new_records


def test_neon_session_unavailable_callback_after_completed_edit_never_replays(neon, monkeypatch):
    a, homes, _ = neon
    assert a.submit("hello") == ("replied", "answer")
    original_observe = a.observe

    def unavailable_after_edit(kind, **data):
        original_observe(kind, **data)
        if (kind == "agy_tool" and data.get("tool_kind") == "edit"
                and data.get("status") == "completed"):
            raise neon_acp.SessionUnavailable("injected callback failure")

    monkeypatch.setattr(a, "observe", unavailable_after_edit)
    before = [json.loads(line) for line in (homes[0] / "meta.jsonl").read_text().splitlines()]
    journal_before = (a.h / "log/journal.jsonl").read_text().splitlines()
    status, _ = a.submit("callback_after_edit")
    assert status == "error"
    records = [json.loads(line) for line in (homes[0] / "meta.jsonl").read_text().splitlines()]
    new_records = records[len(before):]
    assert len([r for r in new_records if r["method"] == "session/prompt"]) == 1
    assert not any(r["method"] == "session/new" for r in new_records)
    journal = [json.loads(line) for line in (a.h / "log/journal.jsonl").read_text().splitlines()]
    current_rows = journal[len(journal_before):]
    assert any(row.get("kind") == "agy_tool" and row.get("tool_kind") == "edit"
               and row.get("status") == "completed" for row in current_rows)


def test_openrouter_detour_resumes_natively_on_cycled_agy_profile(neon, monkeypatch):
    import sqlite3
    from freehand.runtime import providers

    a, homes, remaining = neon
    monkeypatch.setattr(agent.Agent, "call_model", _ORIG_CALL_MODEL)
    monkeypatch.setattr(subs, "login_status", lambda h: (True, subs.cooldowns.account_key("neon", h)))
    assert a.submit("hello") == ("replied", "answer")
    cid = a.meta["antigravity"]["id"]
    conv_dir = homes[0] / ".gemini/antigravity-cli/conversations"
    conv_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(conv_dir / f"{cid}.db")) as con:
        con.execute("CREATE TABLE steps (idx INTEGER PRIMARY KEY)")

    # Turn 2: both profiles exhausted -> OpenRouter handles one turn.
    for h in homes:
        remaining[h] = 0
    session.set_credits(a, "once")
    monkeypatch.setattr(providers, "api_key", lambda env: "fake-key")
    monkeypatch.setattr(providers, "_post", lambda *args: {
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "handled by openrouter"}}],
        "usage": {"prompt_tokens": 300, "completion_tokens": 12, "cost": 0.01},
    })
    assert a.submit("via openrouter") == ("replied", "handled by openrouter")

    # Turn 3: ONLY Profile 2 regains quota -> syncs Profile 1's DB into Profile 2 and resumes with OpenRouter delta!
    remaining[homes[1]] = 50
    for h in homes:
        key = a._profile_keys.get(str(h))
        if key:
            subs.cooldowns.clear(key)
    a.agy_balances.clear()
    assert a.submit("continue on p2") == ("replied", "answer")
    assert a.meta["antigravity"]["id"] == cid and a.meta["antigravity"]["home"] == str(homes[1])
    p2_records = [json.loads(ln) for ln in (homes[1] / "meta.jsonl").read_text().splitlines()]
    assert any(r["method"] == "session/resume" and r["params"]["sessionId"] == cid for r in p2_records)
    last_prompt = [r for r in p2_records if r["method"] == "session/prompt"][-1]["params"]["prompt"][0]["text"]
    assert "Intervening turn(s) ran via OpenRouter" in last_prompt and "handled by openrouter" in last_prompt


def test_agy_tool_label_deduplicates_paths_already_in_title(tmp_path):
    from freehand import ui

    rel = lambda p: p.replace("/home/jordan/", "")  # noqa: E731
    assert neon_acp.tool_label(
        "File Documents/athena/AGENTS.md", ["/home/jordan/Documents/athena/AGENTS.md"], rel
    ) == "File Documents/athena/AGENTS.md"
    assert neon_acp.tool_label(
        "File Documents/athena/AGENTS.md", ["/home/jordan/Documents/athena/AGENTS.md"]
    ) == "File Documents/athena/AGENTS.md"
    assert neon_acp.tool_label(
        "Edit file", ["/home/jordan/a.py", "/home/jordan/b.py"], rel
    ) == "Edit file · a.py, b.py"
    assert neon_acp.tool_label(
        "Edit a.py", ["/home/jordan/src/a.py"], rel
    ) == "Edit a.py · src/a.py"

    buf = io.StringIO()
    r = ui.Renderer(Console(file=buf, force_terminal=False, width=120), live=True, workdir=tmp_path)
    r("agy_tool", {"id": "1", "first": True, "tool_kind": "read", "status": "failed",
                   "title": "File notes/AGENTS.md", "paths": [str(tmp_path / "notes/AGENTS.md")],
                   "output": "file does not exist"})
    text = r.agy_group_text(r.agy_group).plain
    assert "File notes/AGENTS.md" in text
    assert "File notes/AGENTS.md · notes/AGENTS.md" not in text


def test_tui_busy_placeholder_reflects_queue_after_turn(tmp_path):
    from prompt_toolkit.history import InMemoryHistory
    from prompt_toolkit.input import DummyInput
    from prompt_toolkit.output import DummyOutput
    from freehand import tui

    class FakeHost:
        busy = True
        palette = {"bar_low": "green", "bar_mid": "yellow", "bar_high": "red"}
        queues_after_turn = True

        def activity(self): return []
        def footer_parts(self): return ("Neon", 0.1, "")
        def interrupt(self): pass
        def on_paste(self, data): return data
        def paste_image(self): return None
        def expand_last(self): pass
        def take_back(self): return None

    host = FakeHost()
    area = tui.InputArea(host, commands={}, files=None, history=InMemoryHistory(),
                         style=None, input=DummyInput(), output=DummyOutput())
    proc = area.input_window.content.input_processors[0].processor
    assert proc.text()[0][1] == "Queue a message; it runs after this turn"
    host.queues_after_turn = False
    assert proc.text()[0][1] == "Write to the model; it reads this before its next step"


@pytest.fixture
def neon_terminal(neon, tmp_path, monkeypatch):
    a, homes, _ = neon
    monkeypatch.setattr(session, "credentials_problem", lambda cfg: None)
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path / "terminal"))
    monkeypatch.setenv("FREEHAND_SESSION_ID", a.h.name)
    # Phone chat rejects symlinked sessions. Don't inherit a host opt-in in this ACP-only fixture.
    monkeypatch.setenv("FREEHAND_PHONE_CHAT", "0")
    # The pytest tree can exceed sockaddr_un's path limit, especially on macOS.
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        short = Path(directory) / a.h.name
        short.symlink_to(a.h, target_is_directory=True)
        drv = Driver(short, tmp_path)
        try:
            yield drv, homes[0]
        finally:
            if drv.app.busy:
                drv.app.interrupt()
                drv.wait_idle()
            if drv.app.prompt.buffer.text:
                drv.send("\x03")
                wait_until(lambda: not drv.app.prompt.buffer.text)
            drv.quit()


def test_neon_timeout_drains_only_unsubmitted_wakes_without_enter(neon_terminal):
    drv, home = neon_terminal
    app = drv.app
    app.agent.cfg["mid_turn_steering"] = "off"
    app.agent.cfg["stream_idle_timeout_ms"] = 1500
    drv.send("initial stall-acp\r")
    wait_until(lambda: (home / "stalled").exists(), 4, "first ACP prompt")
    drv.send("follow-up\r")
    wait_until(lambda: "follow-up" in app.queued)
    drv.send("unfinished draft")
    wait_until(lambda: app.prompt.buffer.text == "unfinished draft")
    notices = [("verse", "part one\n\n" + "α" * 5100), ("lead", "second"), ("lead", "second")]
    for source, text in notices:
        assert wake.send_wake(app.dir, text, source=source)["status"] == "queued"
    wait_until(lambda: (home / "events").read_text().count("session/prompt") == 4, 6, "three fresh prompts")
    drv.wait_idle()
    assert "ACP timed out" in drv.out
    assert app.prompt.buffer.text == "follow-up\n\nunfinished draft"
    submitted = [item["content"] for item in app.agent.items if item.get("role") == "user"]
    assert submitted[0].endswith("initial stall-acp")
    assert submitted[1:] == [wake.format_wake_message(t, source=s) for s, t in notices]
    assert not list((app.dir / ".state" / "wakes").glob("*.json"))


def test_neon_quota_banner_is_not_a_successful_wake(neon_terminal):
    drv, home = neon_terminal
    app = drv.app
    assert wake.send_wake(app.dir, "banner-after-tool", source="worker")["status"] == "started"
    wait_until(lambda: app.turns_started == 1, 3)
    drv.wait_idle()
    assert app.agent.meta["status"] == "error"
    assert "quota reached" in drv.out and "Worked for" not in drv.out
    assert (home / "events").read_text().count("session/prompt") == 1
    assert not (home.parent / "second" / "events").exists()
    [receipt] = (app.dir / ".state" / "wakes").glob("*.unconfirmed.json")
    assert json.loads(receipt.read_text()) == {"source": "worker", "text": "banner-after-tool"}
    assert not app.prompt.buffer.text
    journal = [json.loads(line) for line in (app.dir / "log/journal.jsonl").read_text().splitlines()]
    assert any(e["kind"] == "model_call" and e["status"] == "incomplete" for e in journal)
    assert not any(e["kind"] == "assistant" for e in journal)


def test_neon_interrupt_holds_pending_wakes_and_never_replays_the_active_one(neon_terminal):
    drv, home = neon_terminal
    app = drv.app
    receipts = app.dir / ".state" / "wakes"
    app.agent.cfg["mid_turn_steering"] = "off"
    wake.send_wake(app.dir, "active stall-acp", source="coordinator")
    wait_until(lambda: (home / "stalled").exists(), 4)
    assert wake.send_wake(app.dir, "never submitted", source="worker")["status"] == "queued"
    [pending] = receipts.glob("*.pending.json")
    assert json.loads(pending.read_text()) == {"source": "worker", "text": "never submitted"}
    assert pending.stat().st_mode & 0o077 == 0
    assert not app.queued and not app.take_back()
    app.interrupt()
    drv.wait_idle()
    assert pending.exists() and not app.prompt.buffer.text
    [unconfirmed] = receipts.glob("*.unconfirmed.json")
    assert json.loads(unconfirmed.read_text())["text"] == "active stall-acp"
    assert (home / "events").read_text().count("session/prompt") == 1
    assert "Pending wakes saved" in drv.out
    drv.send("continue\r")
    wait_until(lambda: app.turns_started == 3, 4)
    drv.wait_idle()
    assert app.agent.items[-2]["content"] == wake.format_wake_message("never submitted", source="worker")
    assert unconfirmed.exists() and not pending.exists()
    assert (home / "events").read_text().count("session/prompt") == 3


def test_neon_wake_during_successful_turn_does_not_merge_with_user_text(neon_terminal, monkeypatch):
    drv, home = neon_terminal
    app = drv.app
    app.agent.cfg["mid_turn_steering"] = "off"
    entered, release = threading.Event(), threading.Event()
    acp = subs._acp

    def hold(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return acp(*args, **kwargs)

    monkeypatch.setattr(subs, "_acp", hold)
    drv.send("quota-discussion\r")
    try:
        assert entered.wait(4)
        assert wake.send_wake(app.dir, "notice", source="worker")["status"] == "queued"
        drv.send("ordinary follow-up\r")
        wait_until(lambda: "ordinary follow-up" in app.queued)
    finally:
        release.set()
    wait_until(lambda: (home / "events").exists() and (home / "events").read_text().count("session/prompt") == 3, 5)
    drv.wait_idle()
    assert app.agent.items[1]["content"] == "Individual quota reached. This is a log example."
    messages = [item["content"] for item in app.agent.items if item.get("role") == "user"]
    assert len(messages) == 3
    assert "ordinary follow-up" in messages and wake.format_wake_message("notice", source="worker") in messages
    assert not app.prompt.buffer.text


class NativeWorker:
    """A native child can keep appending steps while its parent emits no ACP traffic."""

    def __init__(self, home, parent="conversation-first", state="RUNNING"):
        root = home / ".gemini" / "antigravity-cli"
        cid = "aaacccee-1111-4111-8111-ccccccccc001"
        self.log = root / "brain" / cid / ".system_generated/logs/transcript.jsonl"
        self.log.parent.mkdir(parents=True)
        db = sqlite3.connect(root / "conversation_summaries.db")
        try:
            db.execute("CREATE TABLE conversation_summaries (conversation_id, parent_conversation_id, status, killed)")
            db.execute("INSERT INTO conversation_summaries VALUES (?, ?, ?, 0)",
                       (cid, parent, "CASCADE_RUN_STATUS_" + state))
            db.commit()
        finally:
            db.close()

    def step(self, index, status="DONE"):
        with self.log.open("a") as f:
            print(json.dumps(dict(step_index=index, type="GENERIC", status=status,
                                  created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                  content="private child output")), file=f)


@pytest.mark.parametrize("prompt", ["native-wait", "native-quota"])
def test_native_child_progress_keeps_silent_acp_parent_alive_without_replay(neon, prompt):
    a, homes, _ = neon
    a.cfg["stream_idle_timeout_ms"] = 500
    worker = NativeWorker(homes[0])
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(a.submit, prompt)
        try:
            wait_until(lambda: (homes[0] / "waiting").exists(), 3)
            for i in range(1, 15):
                worker.step(i)
                time.sleep(0.1)
        finally:
            (homes[0] / "release").touch()
        status, answer = result.result(timeout=4)
    events = (homes[0] / "events").read_text()
    assert events.count("session/prompt") == 1 and not (homes[1] / "events").exists()
    if prompt == "native-quota":
        assert status == "error" and "no task was replayed" in answer
    else:
        assert (status, answer) == ("replied", "answer") and "session/cancel" not in events
    journal = (a.h / "log/journal.jsonl").read_text()
    assert "agy_subagent_progress" in journal and "private child output" not in journal
    assert "private child output" not in (a.h / "transcript.json").read_text()


def test_silent_child_still_times_out_without_replay(neon):
    a, homes, _ = neon
    worker = NativeWorker(homes[0])
    a.cfg["stream_idle_timeout_ms"] = 500
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(a.submit, "hang")
        try:
            wait_until(lambda: (homes[0] / "events").exists() and
                       "session/prompt" in (homes[0] / "events").read_text(), 3)
            time.sleep(0.25)
            worker.step(8)
            status, error = result.result(timeout=3)
        finally:
            a.cancel()
    assert status == "error" and "timed out during session/prompt" in error
    assert (homes[0] / "events").read_text().count("session/prompt") == 1
    assert not (homes[1] / "events").exists()
    assert (a.h / "log/journal.jsonl").read_text().count("agy_subagent_progress") == 1


@pytest.mark.parametrize("parent,state,status", [
    ("other-parent", "RUNNING", "DONE"),
    ("parent", "IDLE", "DONE"),
    ("parent", "RUNNING", "CANCELED"),
    ("parent", "RUNNING", "ERROR"),
])
def test_unrelated_or_terminal_native_child_cannot_extend_timeout(tmp_path, parent, state, status):
    watch = neon_acp._ChildProgress(str(tmp_path), "parent")
    worker = NativeWorker(tmp_path, parent, state)
    worker.step(3, status)
    assert watch.remaining(300) == 0


def test_native_wait_uses_step_age_and_rejects_stale_or_unreadable_evidence(tmp_path, monkeypatch):
    worker = NativeWorker(tmp_path, "parent")
    clock = int(time.time())
    monkeypatch.setattr(neon_acp.time, "time", lambda: clock)
    watch = neon_acp._ChildProgress(str(tmp_path), "parent")
    worker.step(3)
    os.utime(worker.log, (clock - 30, clock - 30))
    assert watch.remaining(300) == 0
    worker.step(4)
    os.utime(worker.log, (clock + 120, clock + 120))
    clock += 300
    assert watch.remaining(300) == pytest.approx(120)
    os.utime(worker.log, (clock, clock))
    assert watch.remaining(300) == 0
    new_prompt = neon_acp._ChildProgress(str(tmp_path), "parent")
    os.utime(worker.log, (clock + 1, clock + 1))
    assert new_prompt.remaining(300) == 0  # copied stale log
    worker.log.write_text("invalid json\n")
    assert watch.remaining(300) == 0
    worker.log.unlink()
    assert watch.remaining(300) == 0
    (watch.root / "conversation_summaries.db").write_bytes(b"invalid database")
    assert watch.remaining(300) == 0


def test_native_child_progress_does_not_prevent_manual_cancel(neon):
    a, homes, _ = neon
    a.cfg["stream_idle_timeout_ms"] = 700
    worker = NativeWorker(homes[0])
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(a.submit, "hang")
        try:
            wait_until(lambda: (homes[0] / "events").exists() and
                       "session/prompt" in (homes[0] / "events").read_text(), 3)
            time.sleep(0.4)
            worker.step(3)
            wait_until(lambda: "agy_subagent_progress" in (a.h / "log/journal.jsonl").read_text(), 3)
        finally:
            a.cancel()
        with pytest.raises(agent.Cancelled):
            result.result(timeout=3)
    assert "session/cancel" in (homes[0] / "events").read_text()


def test_neon_worker_policy_only_when_detached_launcher_available(neon, tmp_path, monkeypatch):
    a, homes, _ = neon
    monkeypatch.setenv("PATH", str(tmp_path))
    assert "freehand-worker" not in subs._system_append(a)
    launcher = tmp_path / "freehand-worker"
    launcher.write_text("#!/bin/sh\nexit 1\n")
    launcher.chmod(0o700)
    assert a.submit("hello") == ("replied", "answer")
    records = [json.loads(line) for line in (homes[0] / "meta.jsonl").read_text().splitlines()]
    opened = next(r for r in records if r["method"] == "session/new")
    policy = opened["params"]["_meta"]["antigravity"]["systemPrompt"]["append"]
    assert "freehand-worker" in policy and "tmux" in policy and "invoke_subagent" in policy


def hold_for_wake(drv, home):
    drv.send("hold-for-wake\r")
    wait_until(lambda: (home / "waiting").exists(), 4, "primary prompt is open")
    return drv.app.dir / ".state" / "wakes"


def test_live_wakes_handoff_on_same_acp_stream_without_resubmission(neon_terminal):
    drv, home = neon_terminal
    app = drv.app
    inbox = hold_for_wake(drv, home)
    drv.send("unsent draft")
    wait_until(lambda: app.prompt.buffer.text == "unsent draft")
    notices = [("one", "keep-waiting"), ("one", "keep-waiting"), ("two", "α" * 5000 + "\n\nlast")]
    for i, (source, text) in enumerate(notices):
        assert wake.send_wake(app.dir, text, source=source)["status"] == "queued"
        wait_until(lambda: (home / "events").read_text().count("session/prompt") == i + 2, 3)
        if i < 2:
            assert app.busy and len(list(inbox.glob("*.unconfirmed.json"))) == i + 1
    drv.wait_idle()
    assert app.agent.meta["status"] == "idle" and app.turns_started == 1
    assert app.prompt.buffer.text == "unsent draft" and not list(inbox.iterdir())
    messages = [wake.format_wake_message(t, source=s) for s, t in notices]
    assert [x["content"] for x in app.agent.items[1:]] == [*messages, "answer"]
    events = [json.loads(l) for l in (app.dir / "log/journal.jsonl").read_text().splitlines()]
    assert [e["text"] for e in events if e.get("steered")] == messages
    assert sum(e["kind"] == "model_call" for e in events) == 1
    drv.send("\x15hello\r")
    wait_until(lambda: app.turns_started == 2)
    drv.wait_idle()
    log = (home / "events").read_text()
    assert log.count("session/new") == 1 and log.count("session/prompt") == 5 and "session/resume" not in log
    assert "session/cancel" not in log and not (home.parent / "second" / "events").exists()


def test_live_wake_out_of_order_replies_do_not_drop_user_queue(neon_terminal):
    drv, home = neon_terminal
    app = drv.app
    inbox = hold_for_wake(drv, home)
    drv.send("typed follow-up\r")
    wait_until(lambda: "typed follow-up" in app.queued)
    wake.send_wake(app.dir, "reverse-first")
    wait_until(lambda: (home / "events").read_text().count("session/prompt") == 2, 3)
    assert "typed follow-up" in app.queued
    wake.send_wake(app.dir, "reverse-last")
    drv.wait_idle()
    assert not list(inbox.iterdir())
    assert [it["content"] for it in app.agent.items[1:]] == [
        wake.format_wake_message("reverse-first"), wake.format_wake_message("reverse-last"),
        "both wakes", "typed follow-up", "answer"]
    assert (home / "events").read_text().count("session/prompt") == 4
    assert app.agent.meta["input_tokens"] == 321 + 400


@pytest.mark.parametrize("text", ["steer-disconnect", "steer-quota", "steer-banner", "keep-waiting", "interrupt"])
def test_unconfirmed_live_wakes_are_never_replayed(neon_terminal, text):
    drv, home = neon_terminal
    app = drv.app
    app.agent.cfg["stream_idle_timeout_ms"] = 900
    inbox = hold_for_wake(drv, home)
    notice = "keep-waiting" if text == "interrupt" else text
    wake.send_wake(app.dir, notice, source="probe")
    wait_until(lambda: (home / "handoff").exists(), 3)
    if text == "interrupt":
        app.interrupt()
    drv.wait_idle()
    [receipt] = inbox.glob("*.unconfirmed.json")
    assert json.loads(receipt.read_text()) == {"source": "probe", "text": notice}
    assert "unconfirmed" in drv.out.lower() and not app.prompt.buffer.text
    assert app.turns_started == 1 and not (home.parent / "second" / "events").exists()
    assert (home / "events").read_text().count("session/prompt") == 2
    assert not list(inbox.glob("*.pending.json"))


def test_rejected_steering_preserves_original_turn_and_receipt(neon_terminal):
    drv, home = neon_terminal
    inbox = hold_for_wake(drv, home)
    wake.send_wake(drv.app.dir, "steer-rejected")
    wait_until(lambda: (home / "events").read_text().count("session/prompt") == 2, 3)
    drv.wait_idle()
    assert drv.app.agent.items[-1]["content"] == "original response"
    assert len(drv.app.agent.items) == 2 and "session/cancel" not in (home / "events").read_text()
    assert "unconfirmed" in drv.out.lower() and len(list(inbox.glob("*.unconfirmed.json"))) == 1


def test_controller_wake_steers_with_permission_and_preserves_deferred(neon, tmp_path):
    a, homes, _ = neon
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        short = Path(directory) / a.h.name
        short.symlink_to(a.h, target_is_directory=True)
        ctl = control.Controller(short, tmp_path)
        ctl.agent.cfg.update(a.cfg)
        try:
            assert ctl.send("hold-for-wake") == "started"
            wait_until(lambda: (homes[0] / "waiting").exists(), 4)
            assert ctl.send("ordinary", mode="queue") == "queued"
            key = "9" * 32
            assert wake.send_wake(short, "steer-review", wake_id=key)["status"] == "delivered"
            wait_until(lambda: ctl.state()["pending_permission"], 4)
            ledger = short / ".state/wake-receipts" / f"{key}.json"
            assert json.loads(ledger.read_text())["state"] == "started"
            assert ctl.state()["queued"] == ["ordinary"]
            ctl.answer_permission(ctl.state()["pending_permission"]["id"], option_id="allow_once")
            ctl.worker.join(timeout=8)
            assert not ctl.busy and not list((short / ".state/wakes").iterdir())
            assert [x["content"] for x in ctl.agent.items[1:]] == [
                wake.format_wake_message("steer-review"), "answer", "ordinary", "answer"]
            assert json.loads(ledger.read_text())["state"] == "completed"
            assert "approved:allow_once" in (homes[0] / "events").read_text()
        finally:
            if ctl.busy:
                ctl.interrupt()
                ctl.worker.join(timeout=6)
            ctl.closed = True
            ctl.agent.close_neon()
            ctl._wake_server.close()


def test_web_idle_wake_preflight_and_recovery_in_order(neon, tmp_path, monkeypatch):
    a, homes, _ = neon
    inbox = a.h / ".state/wakes"
    earlier = wake.Notice("worker", "earlier").save(inbox)
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        short = Path(directory) / a.h.name
        short.symlink_to(a.h, target_is_directory=True)
        ctl = control.Controller(short, tmp_path)
        ctl.agent.cfg.update(a.cfg, mid_turn_steering="off")
        try:
            monkeypatch.setattr(session, "credentials_problem", lambda cfg: "not ready")
            with pytest.raises(wake.WakeUnavailable):
                wake.send_wake(short, "rejected")
            assert list(inbox.iterdir()) == [earlier.pending] and not ctl.busy
            monkeypatch.setattr(session, "credentials_problem", lambda cfg: None)
            assert wake.send_wake(short, "later")["status"] == "started"
            wait_until(lambda: not ctl.busy and not list(inbox.iterdir()), 6)
            messages = [x["content"] for x in ctl.agent.items if x.get("role") == "user"]
            assert len(messages) == 2 and messages[0].endswith(earlier.message)
            assert messages[1] == wake.format_wake_message("later")
            assert (homes[0] / "events").read_text().count("session/prompt") == 2
        finally:
            if ctl.busy:
                ctl.interrupt()
                ctl.worker.join(timeout=6)
            ctl.closed = True
            ctl.agent.close_neon()
            ctl._wake_server.close()


def test_quota_banner_before_mutation_rotates_profiles_without_paid_fallback(neon, monkeypatch):
    a, homes, _ = neon
    monkeypatch.setattr(subs, "login_status", lambda h: (True, subs.cooldowns.account_key("neon", h)))

    # Pre-mutation quota banner on Profile 1 records cooldown and seamlessly switches to Profile 2.
    assert a.submit("banner_before_edit") == ("replied", "answer")
    assert a.meta["antigravity"]["home"] == str(homes[1])
    assert a.agy_balances[str(homes[0])][0] == "exhausted"
    assert subs.cooldowns.read(a._profile_keys[str(homes[0])]) is not None
    assert (homes[1] / "events").exists()

    # If every profile emits an unconfirmed banner (usage still >0%), never authorize paid OpenRouter fallback.
    a.close_neon()
    a.meta.pop("antigravity", None)
    a.agy_balances.clear()
    for h in homes:
        key = a._profile_keys.get(str(h))
        if key:
            subs.cooldowns.clear(key)
    status, err = a.submit("banner_before_edit_all")
    assert status == "error" and "quota reached" in err.lower()


def _write_conversation_db(home: Path, cid: str) -> None:
    conv_dir = home / ".gemini/antigravity-cli/conversations"
    conv_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(conv_dir / f"{cid}.db")) as con:
        con.execute("CREATE TABLE IF NOT EXISTS steps (idx INTEGER PRIMARY KEY, label TEXT)")
        con.execute("INSERT INTO steps (label) VALUES ('completed read')")


def _prompt_texts(home: Path) -> list[str]:
    path = home / "meta.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return [record["params"]["prompt"][0]["text"] for record in records
            if record["method"] == "session/prompt"]


def _prepare_terminal_read_turn(a, homes, original: str, warm: bool, with_db: bool) -> None:
    if warm:
        assert a.submit("hello") == ("replied", "answer")
        cid = a.meta["antigravity"]["id"]
    else:
        cid = "conversation-first"
    if with_db:
        _write_conversation_db(homes[0], cid)


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("with_db", [False, True])
def test_quota_banner_after_completed_read_never_replays_original(neon, monkeypatch, warm, with_db):
    a, homes, _ = neon
    monkeypatch.setattr(subs, "login_status", lambda h: (True, subs.cooldowns.account_key("neon", h)))
    original = "banner_after_read"
    _prepare_terminal_read_turn(a, homes, original, warm, with_db)

    status, _ = a.submit(original)
    prompts = _prompt_texts(homes[0]) + _prompt_texts(homes[1])
    assert prompts.count(original) == 1
    second_prompts = _prompt_texts(homes[1])
    if with_db:
        assert status == "replied"
        assert second_prompts and "Continue from where" in second_prompts[-1]
        assert original not in second_prompts[-1]
    else:
        assert status == "error" and not second_prompts


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("stale_status", [None, "in_progress"])
@pytest.mark.parametrize("with_db", [False, True])
def test_rpc_quota_after_stale_completed_read_never_replays_original(
        neon, monkeypatch, warm, stale_status, with_db):
    a, homes, _ = neon
    monkeypatch.setattr(subs, "login_status", lambda h: (True, subs.cooldowns.account_key("neon", h)))
    suffix = "null" if stale_status is None else "active"
    original = f"rpc_after_read_stale-{suffix}"
    _prepare_terminal_read_turn(a, homes, original, warm, with_db)

    status, _ = a.submit(original)
    prompts = _prompt_texts(homes[0]) + _prompt_texts(homes[1])
    assert prompts.count(original) == 1
    second_prompts = _prompt_texts(homes[1])
    if with_db:
        assert status == "replied"
        assert second_prompts and "Continue from where" in second_prompts[-1]
        assert original not in second_prompts[-1]
    else:
        assert status == "error" and not second_prompts


def test_quota_banner_after_mutation_syncs_db_and_continues_on_second_profile(neon, monkeypatch):
    a, homes, remaining = neon
    monkeypatch.setattr(subs, "login_status", lambda h: (True, subs.cooldowns.account_key("neon", h)))
    observed = []
    a.observer = lambda kind, data: observed.append((kind, data))

    # Even when usage API lags (>0%), a mid-turn banner rotates cleanly to another free subscription profile.
    status, reply = a.submit("banner_after_edit_db")
    assert status == "replied" and reply == "Progress on first.\n\nanswer"
    assert a.meta["turn"] == 1
    assert a.meta["antigravity"]["id"] == "conversation-first"
    assert a.meta["antigravity"]["home"] == str(homes[1])
    assert a.agy_balances[str(homes[0])][0] == "exhausted"

    # Profile 2 received synced DB + brain and resumed natively with a continuation prompt (never session/new).
    p2_db = homes[1] / ".gemini/antigravity-cli/conversations/conversation-first.db"
    assert p2_db.is_file()
    with sqlite3.connect(str(p2_db)) as con:
        assert [r[0] for r in con.execute("SELECT label FROM steps ORDER BY idx")] == ["step-first"]
    assert (homes[1] / ".gemini/antigravity-cli/brain/conversation-first/plan.md").read_text() == "# first\n"
    p2_records = [json.loads(ln) for ln in (homes[1] / "meta.jsonl").read_text().splitlines()]
    assert any(r["method"] == "session/resume" and r["params"]["sessionId"] == "conversation-first"
               for r in p2_records)
    assert not any(r["method"] == "session/new" for r in p2_records)
    p2_prompt = [r for r in p2_records if r["method"] == "session/prompt"][-1]["params"]["prompt"][0]["text"]
    assert "Continue from where" in p2_prompt and "banner_after_edit_db" not in p2_prompt
    assert any(k == "transport_fallback" and d.get("preserve_output") for k, d in observed)
    journal = [json.loads(ln) for ln in (a.h / "log/journal.jsonl").read_text().splitlines()]
    assert any(e["kind"] == "agy_profile_switch" and e.get("midturn") and e.get("resumed") for e in journal)
    assert any(e["kind"] == "agy_tool" and e.get("title") == "Edit on first" for e in journal)
    assert any(e["kind"] == "agy_tool" and e.get("title") == "Edit file" for e in journal)


def test_rpc_quota_after_mutation_syncs_db_and_continues_on_second_profile(neon, monkeypatch):
    a, homes, _ = neon
    monkeypatch.setattr(subs, "login_status", lambda h: (True, subs.cooldowns.account_key("neon", h)))

    assert a.submit("rpc_after_edit_db") == ("replied", "answer")
    assert a.meta["antigravity"]["id"] == "conversation-first"
    assert a.meta["antigravity"]["home"] == str(homes[1])
    p2_records = [json.loads(ln) for ln in (homes[1] / "meta.jsonl").read_text().splitlines()]
    assert any(r["method"] == "session/resume" for r in p2_records)
    assert not any(r["method"] == "session/new" for r in p2_records)
    journal = [json.loads(ln) for ln in (a.h / "log/journal.jsonl").read_text().splitlines()]
    assert any(e["kind"] == "agy_tool" and e.get("title") == "Edit before 429" for e in journal)


def test_midturn_continuation_fails_closed_when_second_profile_rejects_resume(neon, monkeypatch):
    a, homes, _ = neon
    monkeypatch.setattr(subs, "login_status", lambda h: (True, subs.cooldowns.account_key("neon", h)))
    (homes[1] / "reject_resume").touch()

    status, err = a.submit("banner_after_edit_db")
    assert status == "error" and "could not resume" in err.lower()
    p2_records = [json.loads(ln) for ln in (homes[1] / "meta.jsonl").read_text().splitlines()]
    assert any(r["method"] == "session/resume" for r in p2_records)
    assert not any(r["method"] == "session/new" for r in p2_records)


def test_midturn_all_exhausted_waits_with_credits_off_and_preserves_cid_with_credits_on(neon, tmp_path, monkeypatch):
    a, homes, remaining = neon
    monkeypatch.setattr(subs, "login_status", lambda h: (True, subs.cooldowns.account_key("neon", h)))

    # 1. With /credits on and every profile exhausted mid-turn: never calls OpenRouter, preserves cid for manual resume.
    remaining[homes[1]] = 0
    orig_run = subs._run

    def run_depleting(owner, args, *, home):
        if args == ["usage", "--json"] and Path(home) == homes[0] and (homes[0] / "events").exists():
            return quota(0)
        return orig_run(owner, args, home=home)

    monkeypatch.setattr(subs, "_run", run_depleting)
    status, err = a.submit("banner_after_edit_db")
    assert status == "error" and "quota reached" in err.lower()
    assert a.meta["antigravity"]["id"] == "conversation-first"
    assert a.meta["antigravity"]["home"] == str(homes[0])
    # Once Profile 2 regains quota, a follow-up "continue" resumes the saved trajectory natively on Profile 2.
    remaining[homes[1]] = 50
    subs.cooldowns.clear(a._profile_keys[str(homes[1])])
    a.agy_balances.clear()
    assert a.submit("continue") == ("replied", "answer")
    assert a.meta["antigravity"]["id"] == "conversation-first"
    assert a.meta["antigravity"]["home"] == str(homes[1])

    # 2. With /credits off and every profile confirmed exhausted mid-turn: waits until refresh, then resumes seamlessly.
    a.close_neon()
    a.meta.pop("antigravity", None)
    a.agy_balances.clear()
    for h in homes:
        for fname in ("events", "meta.jsonl"):
            p = h / fname
            if p.exists():
                p.unlink()
        subs.cooldowns.clear(a._profile_keys[str(h)])
    remaining[homes[0]] = 25
    remaining[homes[1]] = 0
    c = control.Controller(a.h, tmp_path)
    c.agent.cfg.update(a.cfg)
    session.set_credits(c.agent, False)
    paused = threading.Event()
    orig_observe = c.observe

    def spy_observe(kind, data):
        orig_observe(kind, data)
        if kind == "retry" and data.get("layer") == "subscription":
            paused.set()

    c.agent.observer = spy_observe
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(c.agent.submit, "banner_after_edit_db")
            assert paused.wait(5), "mid-turn wait did not trigger when all profiles exhausted"
            remaining[homes[1]] = 50
            c.refresh_quotas()
            st, rep = fut.result(timeout=10)
            assert st == "replied" and rep == "Progress on first.\n\nanswer"
            assert c.agent.meta["antigravity"]["home"] == str(homes[1])
            assert c.agent.meta["antigravity"]["id"] == "conversation-first"
    finally:
        c.closed = True
        c.agent.close_neon()
        c._wake_server.close()


def test_midturn_banner_chains_across_three_profiles(neon, tmp_path, monkeypatch):
    a, homes, remaining = neon
    third = tmp_path / "third"
    third.mkdir()
    homes.append(third)
    remaining[third] = 25
    a.cfg["agy_homes"] = list(map(str, homes))
    monkeypatch.setattr(subs, "login_status", lambda h: (True, subs.cooldowns.account_key("neon", h)))
    (homes[1] / "banner_on_continue").touch()

    status, reply = a.submit("banner_after_edit_db")
    assert status == "replied" and reply == "Progress on first.\n\nProgress on second.\n\nanswer"
    assert a.meta["turn"] == 1
    assert a.meta["antigravity"]["id"] == "conversation-first"
    assert a.meta["antigravity"]["home"] == str(third)
    p3_db = third / ".gemini/antigravity-cli/conversations/conversation-first.db"
    assert p3_db.is_file()
    with sqlite3.connect(str(p3_db)) as con:
        assert [r[0] for r in con.execute("SELECT label FROM steps ORDER BY idx")] == ["step-first", "step-second"]
    p3_records = [json.loads(ln) for ln in (third / "meta.jsonl").read_text().splitlines()]
    assert any(r["method"] == "session/resume" and r["params"]["sessionId"] == "conversation-first"
               for r in p3_records)
    assert not any(r["method"] == "session/new" for r in p3_records)


def _write_parent_steps_db(home: Path, cid: str, rows: list[tuple[int, int, int, int]]) -> Path:
    conv_dir = home / ".gemini" / "antigravity-cli" / "conversations"
    conv_dir.mkdir(parents=True, exist_ok=True)
    db_path = conv_dir / f"{cid}.db"
    with sqlite3.connect(str(db_path)) as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS steps ("
            "idx INTEGER PRIMARY KEY, step_type INTEGER, step_format INTEGER, status INTEGER)"
        )
        con.execute("DELETE FROM steps")
        con.executemany("INSERT INTO steps (idx, step_type, step_format, status) VALUES (?, ?, ?, ?)", rows)
    return db_path


def test_parent_running_step_extends_silent_acp_wait(neon):
    a, homes, _ = neon
    a.cfg["stream_idle_timeout_ms"] = 600
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(a.submit, "native-wait")
        try:
            wait_until(lambda: (homes[0] / "waiting").exists(), 4, "waiting marker")
            _write_parent_steps_db(homes[0], "conversation-first", [(10, 132, 0, 2)])
            # Exceed two full idle windows while silent; running_step keeps the stream alive.
            wait_until(
                lambda: any(
                    json.loads(ln).get("kind") == "agy_active_wait"
                    and json.loads(ln).get("reason") == "running_step"
                    for ln in (a.h / "log/journal.jsonl").read_text().splitlines()
                ) if (a.h / "log/journal.jsonl").exists() else False,
                4,
                "agy_active_wait journal",
            )
            assert not fut.done()
            (homes[0] / "release").touch()
            assert fut.result(timeout=6) == ("replied", "answer")
        finally:
            (homes[0] / "release").touch()
    events = (homes[0] / "events").read_text().splitlines()
    assert events.count("session/prompt") == 1
    assert "session/cancel" not in events


def test_child_progress_active_wait_boundaries(tmp_path, monkeypatch):
    clock = 1_800_000_000.0
    monkeypatch.setattr(neon_acp.time, "time", lambda: clock)
    cid = "conv-active-1"
    # Pre-existing running step (e.g. passive watch from prior turn) must NOT extend a new turn.
    db_path = _write_parent_steps_db(tmp_path, cid, [(1, 132, 0, 2)])
    os.utime(db_path, (clock - 5, clock - 5))
    watch = neon_acp._ChildProgress(str(tmp_path), cid)
    assert watch.active_wait(300.0) == (0.0, None)

    # Planner / UserInput / Checkpoint / SystemMessage running steps must NOT extend.
    clock += 10
    _write_parent_steps_db(tmp_path, cid, [(1, 132, 0, 2), (2, 14, 0, 2), (3, 15, 0, 2),
                                           (4, 23, 0, 2), (5, 101, 0, 2)])
    os.utime(db_path, (clock, clock))
    assert watch.active_wait(300.0) == (0.0, None)

    # New tool/command running step (132, status=2) extends up to timeout, bounded by max_wait_s.
    _write_parent_steps_db(tmp_path, cid, [(1, 132, 0, 2), (6, 132, 0, 2)])
    os.utime(db_path, (clock, clock))
    assert watch.active_wait(300.0, max_wait_s=7200.0) == (300.0, "running_step")
    assert watch.active_wait(300.0, max_wait_s=20.0) == (10.0, "running_step")

    # Stale DB mtime older than turn start is ignored.
    os.utime(db_path, (watch.started - 5, watch.started - 5))
    assert watch.active_wait(300.0) == (0.0, None)

    # Once the step finishes (status=3), running_step stops extending.
    _write_parent_steps_db(tmp_path, cid, [(1, 132, 0, 2), (6, 132, 0, 3)])
    os.utime(db_path, (clock, clock))
    assert watch.active_wait(300.0) == (0.0, None)

    # Advancing parent task log extends once per growth, then stops when quiet.
    tasks_dir = tmp_path / ".gemini" / "antigravity-cli" / "brain" / cid / ".system_generated" / "tasks"
    tasks_dir.mkdir(parents=True)
    tlog = tasks_dir / "task-6.log"
    tlog.write_text("line 1\n", encoding="utf-8")
    clock += 100
    os.utime(tlog, (clock, clock))
    assert watch.active_wait(300.0) == (300.0, "task_log")
    # Without new writes, the same stamp does not re-extend.
    assert watch.active_wait(300.0) == (0.0, None)
    # Symlinked task logs are ignored.
    real_other = tmp_path / "other.log"
    real_other.write_text("x\n", encoding="utf-8")
    link_log = tasks_dir / "task-9.log"
    link_log.symlink_to(real_other)
    os.utime(real_other, (clock + 5, clock + 5))
    assert watch.active_wait(300.0) == (0.0, None)

    # Wall-clock cap stops all active-wait extensions.
    _write_parent_steps_db(tmp_path, cid, [(6, 132, 0, 2)])
    os.utime(db_path, (clock, clock))
    clock = watch.started + 7201
    assert watch.active_wait(300.0, max_wait_s=7200.0) == (0.0, None)


def test_active_command_child_extends_wait_and_cancel_still_aborts(neon, monkeypatch):
    # Verify MCP helper classifier directly.
    assert neon_acp._is_idle_mcp_helper_argv(["python3", "/usr/local/bin/agy-shell-mcp.py"])
    assert not neon_acp._is_idle_mcp_helper_argv(["bash", "-lc", "sleep 60"])

    a, homes, _ = neon
    a.cfg["stream_idle_timeout_ms"] = 600
    # 1. Live non-MCP child command keeps silent ACP turn alive and finishes cleanly.
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(a.submit, "spawn-command")
        try:
            wait_until(lambda: (homes[0] / "waiting").exists(), 4, "spawn-command waiting")
            wait_until(
                lambda: any(
                    json.loads(ln).get("kind") == "agy_active_wait"
                    and json.loads(ln).get("reason") == "running_command"
                    for ln in (a.h / "log/journal.jsonl").read_text().splitlines()
                ) if (a.h / "log/journal.jsonl").exists() else False,
                4,
                "running_command active wait",
            )
            assert not fut.done()
            (homes[0] / "release").touch()
            assert fut.result(timeout=6) == ("replied", "answer")
        finally:
            (homes[0] / "release").touch()

    # 2. Manual cancel still interrupts immediately during an active wait.
    (homes[0] / "waiting").unlink(missing_ok=True)
    (homes[0] / "release").unlink(missing_ok=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(a.submit, "spawn-command")
        try:
            wait_until(lambda: (homes[0] / "waiting").exists(), 4, "second spawn-command waiting")
            a.cancel()
            with pytest.raises(agent.Cancelled):
                fut.result(timeout=6)
        finally:
            (homes[0] / "release").touch()


def test_midturn_acp_timeout_recovers_via_resume_and_keeps_queued_user_turn(neon_terminal):
    drv, home = neon_terminal
    app = drv.app
    app.agent.cfg["mid_turn_steering"] = "off"
    app.agent.cfg["stream_idle_timeout_ms"] = 700
    drv.send("timeout_after_db\r")
    wait_until(lambda: (home / "stalled").exists(), 4, "initial ACP stall")
    drv.send("queued follow-up\r")
    wait_until(lambda: "queued follow-up" in app.queued, 4, "queued follow-up")
    drv.wait_idle(timeout=15)

    assert "Not sent:" not in drv.out
    assert not app.prompt.buffer.text
    records = [json.loads(ln) for ln in (home / "meta.jsonl").read_text().splitlines()]
    methods = [r["method"] for r in records]
    assert methods.count("session/new") == 1
    assert any(r["method"] == "session/resume" and r["params"]["sessionId"] == "conversation-first" for r in records)
    prompts = [r["params"]["prompt"][0]["text"] for r in records if r["method"] == "session/prompt"]
    assert len(prompts) == 3
    assert prompts[0].endswith("timeout_after_db")
    assert "timed out mid-turn" in prompts[1] and "timeout_after_db" not in prompts[1]
    assert prompts[2] == "queued follow-up"

    assistant_replies = [it["content"] for it in app.agent.items if it.get("role") == "assistant"]
    assert assistant_replies == ["Partial before timeout.\n\nanswer", "answer"]
    journal = [json.loads(ln) for ln in (app.agent.h / "log/journal.jsonl").read_text().splitlines()]
    assert any(e["kind"] == "agy_acp_recover" and e.get("reason") == "timed out" for e in journal)
    assert any(e["kind"] == "agy_tool" and e.get("title") == "Edit before timeout" for e in journal)


def test_midturn_acp_disconnect_recovers_once_and_bounds_retries(neon):
    a, homes, _ = neon
    observed = []
    a.observer = lambda kind, data: observed.append((kind, data))

    # 1. Single mid-turn disconnect with persisted DB recovers transparently via session/resume.
    status, reply = a.submit("disconnect_after_db")
    assert status == "replied" and reply == "Partial before drop.\n\nanswer"
    assert a.meta["turn"] == 1
    assert a.meta["antigravity"]["id"] == "conversation-first"
    assert any(k == "transport_fallback" and d.get("preserve_output") for k, d in observed)
    journal = [json.loads(ln) for ln in (a.h / "log/journal.jsonl").read_text().splitlines()]
    assert any(e["kind"] == "agy_acp_recover" and e.get("reason") == "disconnected" for e in journal)
    assert any(e["kind"] == "agy_tool" and e.get("title") == "Edit before drop" for e in journal)

    # 2. If the resumed attempt also disconnects, stop after 1 recovery and preserve cid for next turn.
    (homes[0] / "disconnect_on_continue").touch()
    st2, err2 = a.submit("disconnect_after_db")
    assert st2 == "error" and "disconnected" in err2.lower()
    assert a.meta["antigravity"]["id"] == "conversation-first"
    # Removing the fault lets the next user turn resume conversation-first natively.
    (homes[0] / "disconnect_on_continue").unlink()
    assert a.submit("continue") == ("replied", "answer")
    records = [json.loads(ln) for ln in (homes[0] / "meta.jsonl").read_text().splitlines()]
    assert [r["method"] for r in records].count("session/new") == 1


def test_midturn_acp_recovery_safety_gates(neon, monkeypatch):
    a, homes, remaining = neon
    monkeypatch.setattr(subs, "login_status", lambda h: (True, subs.cooldowns.account_key("neon", h)))

    # 1. Running native child prevents automatic recovery (fail closed, preserve cid).
    NativeWorker(homes[0], parent="conversation-first", state="RUNNING")
    st, err = a.submit("disconnect_after_db")
    assert st == "error" and "disconnected" in err.lower()
    assert a.meta["antigravity"]["id"] == "conversation-first"
    records = [json.loads(ln) for ln in (homes[0] / "meta.jsonl").read_text().splitlines()]
    assert not any(r["method"] == "session/resume" for r in records)

    # Clean native child index for next gates.
    (homes[0] / ".gemini/antigravity-cli/conversation_summaries.db").unlink()
    a.close_neon()
    a.meta.pop("antigravity", None)
    (homes[0] / "meta.jsonl").unlink()
    (homes[0] / "events").unlink()

    # 2. Turn 2 disconnect BEFORE writing to the existing Turn 1 DB must NOT send a blind "Continue" prompt.
    assert a.submit("write_db_and_reply") == ("replied", "answer")
    st2, err2 = a.submit("silent_disconnect_no_db_write")
    assert st2 == "error" and "disconnected" in err2.lower()
    records2 = [json.loads(ln) for ln in (homes[0] / "meta.jsonl").read_text().splitlines()]
    assert not any(
        r["method"] == "session/prompt" and "Continue from where" in r["params"]["prompt"][0]["text"]
        for r in records2
    )

    # 3. Quota-exhausted disconnect with all profiles exhausted (credits on) must NOT trigger transient same-profile retry.
    a.close_neon()
    a.meta.pop("antigravity", None)
    a.agy_balances.clear()
    remaining[homes[1]] = 0
    (homes[0] / "meta.jsonl").unlink()
    st3, err3 = a.submit("quota_drop_after_db")
    assert st3 == "error"
    records3 = [json.loads(ln) for ln in (homes[0] / "meta.jsonl").read_text().splitlines()]
    assert not any(
        r["method"] == "session/prompt" and "disconnected mid-turn" in r["params"]["prompt"][0]["text"]
        for r in records3
    )


@pytest.mark.parametrize("notice,expected_prefix", [
    ("steer-banner-db", "Handled steered wake on first."),
    ("steer-quota-db", "Handled steered wake before 429."),
])
def test_midturn_quota_after_steered_wake_syncs_db_and_confirms_receipts(neon_terminal, monkeypatch, notice, expected_prefix):
    drv, home = neon_terminal
    second = home.parent / "second"
    app = drv.app
    monkeypatch.setattr(subs, "login_status", lambda h: (True, subs.cooldowns.account_key("neon", h)))

    inbox = hold_for_wake(drv, home)
    assert wake.send_wake(app.dir, notice, source="peer")["status"] == "queued"
    wait_until(lambda: (home / "handoff").exists(), 4, "steered wake handed off")
    drv.wait_idle(timeout=12)

    assert app.agent.meta["status"] == "idle"
    assert app.agent.meta["antigravity"]["id"] == "conversation-first"
    assert app.agent.meta["antigravity"]["home"] == str(second)
    assert not list(inbox.iterdir()), "steered wake receipt must be confirmed and removed after cross-profile completion"
    assert not app.agent.acp_receipts

    expected_wake = wake.format_wake_message(notice, source="peer")
    assert [it["content"] for it in app.agent.items[1:]] == [expected_wake, f"{expected_prefix}\n\nanswer"]
    p2_records = [json.loads(ln) for ln in (second / "meta.jsonl").read_text().splitlines()]
    assert any(r["method"] == "session/resume" and r["params"]["sessionId"] == "conversation-first" for r in p2_records)
    assert not any(r["method"] == "session/new" for r in p2_records)
    journal = [json.loads(ln) for ln in (app.dir / "log/journal.jsonl").read_text().splitlines()]
    assert any(e["kind"] == "agy_profile_switch" and e.get("midturn") and e.get("resumed") for e in journal)
    assert any(e["kind"] == "user" and e.get("steered") and e["text"] == expected_wake for e in journal)


def test_midturn_quota_banner_allows_finished_child_and_preserves_cid_when_running(neon, monkeypatch):
    a, homes, _ = neon
    monkeypatch.setattr(subs, "login_status", lambda h: (True, subs.cooldowns.account_key("neon", h)))
    a.cfg["stream_idle_timeout_ms"] = 500

    # 1. Historical completed native child does NOT block mid-turn cross-profile DB continuation.
    worker = NativeWorker(homes[0], parent="conversation-first", state="RUNNING")
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(a.submit, "native-child-then-banner-db")
        try:
            wait_until(lambda: (homes[0] / "waiting").exists(), 3)
            for i in range(1, 15):
                worker.step(i)
                if "agy_subagent_progress" in (a.h / "log/journal.jsonl").read_text():
                    break
                time.sleep(0.1)
            assert "agy_subagent_progress" in (a.h / "log/journal.jsonl").read_text()
            db = sqlite3.connect(homes[0] / ".gemini/antigravity-cli/conversation_summaries.db")
            try:
                db.execute("UPDATE conversation_summaries SET status='CASCADE_RUN_STATUS_IDLE'")
                db.commit()
            finally:
                db.close()
        finally:
            (homes[0] / "release").touch()
        status, reply = fut.result(timeout=6)
    assert status == "replied" and reply == "Subagent done on first.\n\nanswer"
    assert a.meta["antigravity"]["id"] == "conversation-first"
    assert a.meta["antigravity"]["home"] == str(homes[1])

    # 2. A STILL-RUNNING native child fails closed, NEVER touches profile 2, and preserves meta["antigravity"].
    a.close_neon()
    a.meta.pop("antigravity", None)
    a.agy_balances.clear()
    for h in homes:
        for fname in ("events", "meta.jsonl", "waiting", "release"):
            (h / fname).unlink(missing_ok=True)
        key = a._profile_keys.get(str(h))
        if key:
            subs.cooldowns.clear(key)
    db = sqlite3.connect(homes[0] / ".gemini/antigravity-cli/conversation_summaries.db")
    try:
        db.execute("UPDATE conversation_summaries SET status='CASCADE_RUN_STATUS_RUNNING'")
        db.commit()
    finally:
        db.close()
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(a.submit, "native-child-then-banner-db")
        try:
            wait_until(lambda: (homes[0] / "waiting").exists(), 3)
        finally:
            (homes[0] / "release").touch()
        st2, err2 = fut.result(timeout=6)
    assert st2 == "error" and "quota reached" in err2.lower()
    assert not (homes[1] / "events").exists()
    assert a.meta["antigravity"]["id"] == "conversation-first"
    assert a.meta["antigravity"]["home"] == str(homes[0])


def test_midturn_unconfirmed_banner_waits_with_credits_off(neon, tmp_path, monkeypatch):
    a, homes, remaining = neon
    monkeypatch.setattr(subs, "login_status", lambda h: (True, subs.cooldowns.account_key("neon", h)))
    # Both profiles emit unconfirmed banners (usage API lags >0%) while --credits off.
    (homes[1] / "banner_on_continue").touch()
    c = control.Controller(a.h, tmp_path)
    c.agent.cfg.update(a.cfg)
    session.set_credits(c.agent, False)
    paused = threading.Event()
    orig_observe = c.observe

    def spy_observe(kind, data):
        orig_observe(kind, data)
        if kind == "retry" and data.get("layer") == "subscription":
            paused.set()

    c.agent.observer = spy_observe
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(c.agent.submit, "banner_after_edit_db")
            assert paused.wait(5), "credits-off session must pause rather than error when all profiles hit banners"
            (homes[1] / "banner_on_continue").unlink()
            for h in homes:
                key = c.agent._profile_keys.get(str(h))
                if key:
                    subs.cooldowns.clear(key)
            c.refresh_quotas()
            st, rep = fut.result(timeout=10)
            assert st == "replied" and rep == "Progress on first.\n\nProgress on second.\n\nanswer"
            assert c.agent.meta["antigravity"]["id"] == "conversation-first"
    finally:
        c.closed = True
        c.agent.close_neon()
        c._wake_server.close()


def test_transient_login_status_failure_does_not_poison_profile_key_or_stale_cooldown(neon, monkeypatch):
    a, homes, remaining = neon
    key0 = subs.cooldowns.account_key("neon", "acct-0@example.com")
    key1 = subs.cooldowns.account_key("neon", "acct-1@example.com")
    # Seed a stale (>30m old) future cooldown on profile 1 (as from an old weekly zero before early refresh).
    subs.cooldowns.save(key0, time.time() + 86400)
    stale_mtime = time.time() - 3600
    os.utime(key0, (stale_mtime, stale_mtime))
    remaining[homes[1]] = 0
    calls = {"n": 0}

    def flaky_login(home):
        calls["n"] += 1
        if Path(home) == homes[0] and calls["n"] == 1:
            return False, None  # transient startup timeout
        return True, (key0 if Path(home) == homes[0] else key1)

    monkeypatch.setattr(subs, "login_status", flaky_login)
    # First turn: profile 1 login_status timed out, must NOT cache None permanently.
    assert a.submit("hello") == ("replied", "answer")
    assert str(homes[0]) not in a._profile_keys
    # Second turn: login_status retries, resolves key0, and clears stale cooldown once quota is available.
    assert a.submit("follow") == ("replied", "answer")
    assert a._profile_keys[str(homes[0])] == key0
    assert subs.cooldowns.read(key0) is None


def test_acknowledged_text_chat_commits_in_wire_order(neon):
    a, _, _ = neon
    first = ("first", [], "1" * 32)
    second = ("second", [], "2" * 32)
    a.acp_prompt_order = [("chat", first), ("chat", second)]
    a.acp_chats[first[2]] = first
    a.acp_chat_attempted.add(first[2])
    a.acp_chat_acknowledged.add(first[2])
    a.acp_chats[second[2]] = second
    a.acp_chat_attempted.add(second[2])
    a.flush_acp_text_chats()
    assert a.acp_chat_committed == {first[2]}
    assert a.acp_prompt_order == [("chat", second)]
    rows = [json.loads(line) for line in (a.h / "log/journal.jsonl").read_text().splitlines()]
    assert [row["requestId"] for row in rows if row.get("requestId") == first[2]] == [first[2]]


def test_real_acp_phone_handoff_preserves_order_and_reply(neon, monkeypatch):
    import queue
    from types import SimpleNamespace as NS
    from test_phonechat import _phone_message, PNG as PHONE_PNG

    a, homes, _ = neon
    app = ui.Interactive(a.h, homes[0], console=Mock())
    app.agent = a
    app.busy = True
    a.cfg.update(mid_turn_steering=True, stream_idle_timeout_ms=350, openrouter_credits=False)
    a.take_acp_chat = app._take_acp_chat
    a.take_acp_wake = app._take_acp_wake
    chat = _phone_message('phone handoff', '1' * 32, [('phone', base64.b64decode(PHONE_PNG.split(',')[1]))])
    app._chat_pending.append(chat)
    a.observer = lambda kind, data: app.observe(kind, data)
    wire = []
    def peer(owner, home, model, mode, resume, fork_from, blocks, **kwargs):
        client = neon_acp.Client.__new__(neon_acp.Client)
        client.session = 'cid'
        client.sequence = 0
        client.identity = NS(home=home)
        client.proc = NS(pid=None, poll=lambda: 1)
        client.inbox = queue.Queue()
        client._stderr_thread = Mock()
        client.stderr_tail = []
        def send(**message):
            wire.append(message)
            if message.get('id') == 2:
                client.inbox.put(dict(method='session/update', params=dict(sessionId='cid', update=dict(
                    sessionUpdate='agent_message_chunk', content=dict(type='text', text='handoff reply')))))
                client.inbox.put(dict(id=2, result=dict(stopReason='end_turn', usage=dict(inputTokens=200))))
                client.inbox.put(dict(id=1, result=dict(stopReason='end_turn', usage=dict(inputTokens=100))))
        client._send = send
        return client.prompt(owner, blocks)
    monkeypatch.setattr(subs, '_acp', peer)
    assert a.submit('start') == ('replied', 'handoff reply')
    assert len(wire) == 2 and not app._chat_pending and not a.acp_chats and chat.reply.closed
    assert chat.reply.text == 'handoff reply'
    journal = [json.loads(line) for line in (a.h / 'log/journal.jsonl').read_text().splitlines()]
    sent = [row for row in journal if row.get('steered') and row.get('receipt') == 'chat']
    assert [row['requestId'] for row in sent] == [chat.request_id]
    assert subs._acp_blocks(a.items[-2]) == [
        {'type': 'text', 'text': 'phone handoff'},
        {'type': 'image', 'mimeType': 'image/png', 'data': PHONE_PNG.split(',')[1]},
    ]


@pytest.mark.parametrize("partial", [False, True], ids=["both-queued", "first-attempted"])
def test_acp_interrupt_preserves_two_phone_chats(neon, monkeypatch, partial):
    import contextlib
    import queue
    from types import SimpleNamespace as NS
    from test_phonechat import _phone_message, PNG as PHONE_PNG

    a, homes, _ = neon
    app = ui.Interactive(a.h, homes[0], console=Mock())
    app.agent = a
    app.renderer = Mock()
    app.prompt = Mock()
    app.prompt.app.is_running = False
    app.setup_due = False
    app.busy = True
    a.cfg.update(mid_turn_steering=True, stream_idle_timeout_ms=60000, openrouter_credits=False)
    a.take_acp_wake = app._take_acp_wake
    a.observer = app.observe
    first = _phone_message("first exact ACP draft 🦉", "11" * 16)
    second = _phone_message("second exact ACP draft", "22" * 16,
                            [("phone image", base64.b64decode(PHONE_PNG.split(",", 1)[1]))])
    owner = Mock(chat=Mock(), contract=None)
    app._wake_server = owner
    assert app._on_chat(owner, first) == "queued"
    assert app._on_chat(owner, second) == "queued"
    assert [str(chat) for chat in app._chat_pending] == [str(first), str(second)]

    primary_started = threading.Event()
    chat_attempted = threading.Event()
    allow_chat = threading.Event()
    wire = []
    cancelled = []
    failures = []
    client = neon_acp.Client.__new__(neon_acp.Client)
    client.session = "cid"
    client.sequence = 0
    client.identity = NS(home=str(homes[0]))
    client.proc = NS(pid=None, poll=lambda: 1)
    client.inbox = queue.Queue()
    client._stderr_thread = Mock()
    client.stderr_tail = []
    client.capabilities = {}

    def send(**message):
        wire.append(message)
        if message.get("method") == "session/prompt":
            text = message["params"]["prompt"][0].get("text", "")
            if text == "start":
                primary_started.set()
            elif str(first) in text:
                chat_attempted.set()

    client._send = send

    def take_chat():
        return app._take_acp_chat() if allow_chat.is_set() else None

    a.take_acp_chat = take_chat

    abort = Mock(side_effect=lambda: client.inbox.put(None))

    def peer(owner, home, model, mode, resume, fork_from, blocks, **kwargs):
        a._set_abort(abort)
        return client.prompt(owner, blocks)

    monkeypatch.setattr(subs, "_acp", peer)

    def send_turn(text, images):
        try:
            status, _ = a.submit(str(text), clear_cancel=False)
            cancelled.append(str(text))
            assert a._cancel.is_set(), f"turn ended without interruption: {status}"
            return status in ("replied", "done")
        except agent.Cancelled:
            cancelled.append(str(text))
            return False
        except subs.AntigravityError as exc:
            assert a._cancel.is_set(), f"unexpected ACP error: {exc}"
            assert "disconnected" in str(exc), str(exc)
            cancelled.append(str(text))
            return False
        except Exception as exc:
            failures.append(exc)
            raise

    app.send = send_turn
    try:
        ui.Interactive.start_turn(app, "start")
        assert primary_started.wait(3), "primary ACP prompt was not sent"
        if partial:
            allow_chat.set()
            assert chat_attempted.wait(3), "first phone chat was not attempted over ACP"
            assert first.request_id in a.acp_chat_attempted
            assert [str(chat) for chat in app._chat_pending] == [str(second)]
        else:
            assert not a.acp_chat_attempted
            assert [str(chat) for chat in app._chat_pending] == [str(first), str(second)]

        app.interrupt()
        app.worker.join(5)
        assert not app.worker.is_alive() and not app.busy and app._chat_paused
        assert abort.call_count == 1, "interrupt did not abort the in-flight ACP exchange"
        assert a._cancel.is_set()
        assert cancelled == ["start"]
        assert not failures
        assert any(message.get("method") == "session/cancel" for message in wire)
        expected_states = {"first": "uncertain" if partial else "pending", "second": "pending"}
        records = {
            chat.request_id: json.loads((app.dir / ".state/phone-chat" / f"{chat.request_id}.json").read_text())
            for chat in (first, second)
        }
        assert records[first.request_id]["message"] == str(first)
        assert records[second.request_id]["message"] == str(second)
        assert records[first.request_id]["state"] == expected_states["first"]
        assert records[second.request_id]["state"] == expected_states["second"]
        assert records[second.request_id]["image_count"] == 1
        assert len(records[second.request_id]["images"]) == 1
        png = base64.b64decode(PHONE_PNG.split(",", 1)[1])
        assert records[second.request_id]["images"][0]["sha256"] == hashlib.sha256(png).hexdigest()
        assert records[first.request_id]["image_count"] == 0
        assert records[first.request_id]["images"] == []
        assert all(row["state"] not in ("committed", "completed") for row in records.values())
        if partial:
            assert first.request_id in app._chat_uncertain
            assert [str(chat) for chat in app._chat_pending] == [str(second)]
        else:
            assert [str(chat) for chat in app._chat_pending] == [str(first), str(second)]
        assert not app._chat_ready()
        prompts = [message for message in wire if message.get("method") == "session/prompt"]
        assert sum(str(first) in message["params"]["prompt"][0].get("text", "") for message in prompts) == int(partial)
        assert all(str(second) not in str(message) for message in prompts)

        app._close_listeners()
        other = ui.Interactive(app.dir, app.cwd, console=Mock())
        other.prompt = Mock()
        other.renderer = Mock()
        other.prompt.app.is_running = False
        assert other._chat_paused and not other._chat_ready()
        assert other._chat_known == {first.request_id, second.request_id}
        if partial:
            assert first.request_id in other._chat_uncertain
            assert [str(chat) for chat in other._chat_pending] == [str(second)]
        else:
            assert [str(chat) for chat in other._chat_pending] == [str(first), str(second)]
        assert other._chat_pending[-1].images[0][1] == second.images[0][1]
        reloaded = {
            chat.request_id: json.loads((other.dir / ".state/phone-chat" / f"{chat.request_id}.json").read_text())
            for chat in (first, second)
        }
        assert reloaded[first.request_id]["message"] == str(first)
        assert reloaded[second.request_id]["message"] == str(second)
        assert reloaded[first.request_id]["state"] == expected_states["first"]
        assert reloaded[second.request_id]["state"] == "pending"
        assert reloaded[second.request_id]["image_count"] == 1
        other._check_interrupts()
        other._recover_wakes()
        other.prompt.interrupt_for_wake.assert_not_called()
        assert other._take_acp_chat() is None
        other.start_turn = Mock()
        other.prompt.read.side_effect = EOFError
        other.loop(lambda raw: contextlib.nullcontext())
        other.start_turn.assert_not_called()
        del other.start_turn

        # A non-owner turn start is not explicit owner resumption and must not replay either chat.
        other.send = Mock(return_value=True)
        ui.Interactive.start_turn(other, "ordinary wake turn", turn_origin="wake")
        other.worker.join(5)
        assert other.send.call_count == 1 and other.send.call_args.args[0] == "ordinary wake turn"
        assert other._chat_paused
        assert [str(chat) for chat in other._chat_pending] == (
            [str(second)] if partial else [str(first), str(second)])
        other._close_listeners()
    finally:
        a._set_abort(None)
        if app.busy:
            app.interrupt()
            app.worker.join(5)
        app._close_listeners()
