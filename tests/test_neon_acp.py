"""A local ACP peer. No credentials, CLI installation, or network needed."""
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from freehand import ui
from freehand.runtime import agent, subscriptions as subs
from test_subscriptions import quota, routed

pytestmark = pytest.mark.skipif(os.name != "posix", reason="executable fixture uses a shebang")

PEER = '''
import json, os, sys
from pathlib import Path

assert sys.argv[1:] == ["acp", "--sandbox"]
assert "AGY_ADC_AUTH" not in os.environ
home = Path.home()
log = home / "events"

def send(**msg):
    print(json.dumps(dict(jsonrpc="2.0", **msg)), flush=True)

def update(kind, **data):
    send(method="session/update", params=dict(sessionId=sid, update=dict(sessionUpdate=kind, **data)))

def text(value):
    return dict(type="text", text=value)

for line in sys.stdin:
    req = json.loads(line)
    method, params = req["method"], req["params"]
    with log.open("a") as f:
        print(method, file=f)
    result = {}
    if method == "initialize":
        result = dict(protocolVersion=1, agentCapabilities=dict(sessionCapabilities=dict(resume={})))
    elif method == "session/new":
        assert params["cwd"] == os.getcwd() and not params["mcpServers"]
        sid = "conversation-" + home.name
        result = dict(sessionId=sid)
    elif method == "session/resume":
        sid = params["sessionId"]
        assert sid == "conversation-" + home.name
        update("agent_message_chunk", content=text("old message"))
    elif method == "session/set_model":
        assert params == dict(sessionId=sid, modelId="gemini-4-neon-xhigh")
    elif method == "session/set_mode":
        assert params == dict(sessionId=sid, modeId="auto")
    elif method == "session/cancel":
        break
    elif method == "session/prompt":
        assert params["sessionId"] == sid
        prompt = params["prompt"][0]["text"]
        if home.name == "second":
            assert "hello" in prompt and "answer" in prompt and prompt.endswith("switch")
        else:
            assert "Previous conversation" not in prompt
        send(method="session/update", params=dict(sessionId="other", update=dict(
             sessionUpdate="agent_message_chunk", content=text("unrelated"))))
        update("agent_thought_chunk", content=text("internal"))
        update("tool_call", toolCallId="one", title="Read a file", status="in_progress",
               rawInput={"hidden": "internal"})
        if prompt == "hang":
            continue
        if prompt == "disconnect":
            break
        if prompt == "review":
            send(id=999, method="session/request_permission", params=dict(sessionId=sid))
            answer = json.loads(sys.stdin.readline())
            assert answer["id"] == 999 and answer["result"] == {"outcome":{"outcome":"cancelled"}}
            with log.open("a") as f:
                print("denied", file=f)
        update("tool_call", toolCallId="two", title="Edit file", status="completed",
               content=[dict(type="diff", path="test.py", newText="internal")])
        update("tool_call_update", toolCallId="one", status="completed",
               content=[dict(type="content", content=text("file output"))])
        update("agent_message_chunk", content=text("ans"))
        update("agent_message_chunk", content=text("wer"))
        result = dict(stopReason="end_turn", _meta=dict(antigravity=dict(turnUsage=dict(
                      inputTokens=320, outputTokens=16, cachedReadTokens=5, thoughtTokens=6))))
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
    homes = [tmp_path / n for n in ("first", "second")]
    for home in homes:
        home.mkdir()
    a = routed(tmp_path, monkeypatch, "neon", agy_homes=list(map(str, homes)), agy_transport="acp",
               reasoning_effort="xhigh", openrouter_credits=True)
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


def test_acp_streams_once_reuses_worker_resumes_and_hands_off(neon):
    a, homes, remaining = neon
    events = []
    a.observer = lambda kind, data: events.append((kind, data))
    assert a.submit("hello") == ("replied", "answer")
    assert [d["data"]["delta"] for k, d in events if k == "stream" and "delta" in d["data"]] == ["ans", "wer"]
    assert [d["profile"] for k, d in events if k == "route"] == [None, 1, None]
    tools = [d for k, d in events if k == "agy_tool"]
    assert [d["id"] for d in tools] == ["one", "two", "one"]
    assert tools[1]["paths"] == ["test.py"] and tools[2]["output"] == "file output"
    assert tools[2]["title"] == "Read a file" and a.meta["tool_calls"] == 2
    assert a.meta["input_tokens"] == 320 and a.meta["cached_tokens"] == 5 and a.meta["reasoning_tokens"] == 6
    assert not any(word in json.dumps(events) for word in ("internal", "unrelated"))
    assert "file output" not in (a.h / "log/journal.jsonl").read_text()
    assert "file output" not in json.dumps(a.items)
    child = a._neon_client.proc
    assert a.submit("follow") == ("replied", "answer") and a._neon_client.proc is child
    a.close_neon()
    assert child.poll() is not None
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
        assert "exhausted" in ui.profile_rows(b)[0] and b.meta["cost_usd"] == 0
    finally:
        b.close_neon()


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
