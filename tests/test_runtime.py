"""Offline tests for the runtime: a fake Responses API scripts the model; bash, files and the loop are real.

The loop, the editable context, the runner and the tools:
API key header, /v1 base URL, the templated transcript path and per-model pricing, and the model-facing harness
(two tools, images through the transcript, tool errors returned, tool calls without a result repaired).
"""
from __future__ import annotations

import base64
import copy
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import freehand
from fakes import (FakeResponses, call, developer_texts, expected_prompt, load_runtime, make_session, meta, run_runner,
                   say, send_sse, transcript)


def serve(handler_cls):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def reply(handler, status, payload):
    data = json.dumps(payload).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


# ---- basics --------------------------------------------------------------------------------------------------------- #
def test_versions_match(tmp_path):
    assert load_runtime(tmp_path / "s").VERSION == freehand.__version__


def test_truncate_middle_keeps_head_and_tail(tmp_path):
    mod = load_runtime(tmp_path / "s")
    s = mod.truncate_middle("a" * 100 + "b" * 100, 50, "/x/out.txt")
    assert s.startswith("a" * 25) and s.endswith("b" * 25) and "150 chars truncated; full output: /x/out.txt" in s
    assert mod.truncate_middle("short", 50, None) == "short"


def test_loop_runs_bash_then_finishes_and_carries_reasoning(tmp_path):
    srv = FakeResponses([
        [say("Let me create the file."), call("bash", 1, command="echo hello > hello.txt && cat hello.txt && ls")],
        [say("hello.txt written")],
    ])
    try:
        h = make_session(tmp_path, srv.url + "/v1")
        rc = load_runtime(h).Agent(h).run()
    finally:
        srv.close()
    assert rc == 0
    assert (tmp_path / "work" / "hello.txt").read_text() == "hello\n"
    assert srv.paths == ["/v1/responses", "/v1/responses"]
    items = transcript(h)
    kinds = [(i.get("type"), i.get("role")) for i in items]
    assert kinds[0] == ("message", "user")
    assert ("reasoning", None) in kinds and ("function_call", None) in kinds and ("function_call_output", None) in kinds
    out = next(i for i in items if i.get("type") == "function_call_output")
    assert "hello" in out["output"] and "[exit 0" in out["output"]
    status = [t for t in developer_texts(items) if "[harness] turn 1" in t]
    assert status and "context 1,000 tokens" in status[0] and "$0.0" in status[0]
    req2 = srv.requests[1]
    assert any(i.get("type") == "reasoning" and i.get("encrypted_content") == "enc0" for i in req2["input"])
    assert not [i for i in req2["input"] if "id" in i]                       # output items go back without their IDs
    assert [i for i in transcript(h) if i.get("type") == "reasoning" and i.get("id")]   # the transcript keeps them
    assert req2["instructions"] == expected_prompt(h)
    assert req2["reasoning"] == {"effort": "high"} and req2["store"] is False
    m = meta(h)
    assert m["status"] == "done" and m["turn"] == 2 and m["model_calls"] == 2 and m["bash_calls"] == 1
    assert m["finish_summary"] == "hello.txt written" and (h / "log" / "result.md").exists()
    assert m["version"] == freehand.__version__ and m["cost_known"] is True
    assert m["cost_usd"] == pytest.approx(2 * ((100 * 1e-5 + 900 * 1e-6) + 50 * 5e-5) + 1e-5, rel=0.05)


def test_max_turns_limits_each_headless_run_after_resume(tmp_path):
    srv = FakeResponses([[call("bash", k, command="true")] for k in range(1, 5)] + [[say("done")]])
    try:
        h = make_session(tmp_path, srv.url, max_turns=2)
        mod = load_runtime(h)
        for total in (2, 4):
            assert mod.Agent(h).run() == 0
            m = meta(h)
            assert m["status"] == "stopped_max_turns"
            assert m["finish_summary"] == "max_turns=2 reached"
            assert m["turn"] == m["model_calls"] == m["bash_calls"] == total
            assert len(srv.requests) == total
        assert mod.Agent(h).run() == 0
    finally:
        srv.close()
    m = meta(h)
    assert m["status"] == "done" and m["finish_summary"] == "done"
    assert m["turn"] == m["model_calls"] == len(srv.requests) == 5
    assert any("[harness] turn 5" in text for text in developer_texts(transcript(h)))
    assert (h / "log" / "outputs" / "t004_c1.txt").exists()


def test_max_turns_resets_for_each_submission_without_restarting(tmp_path):
    srv = FakeResponses([[call("bash", k, command="true")] for k in range(1, 5)] + [[say("done")]])
    try:
        h = make_session(tmp_path, srv.url, max_turns=2)
        agent = load_runtime(h).Agent(h)
        agent.start()
        for total in (2, 4):
            assert agent.submit("keep going") == ("stopped_max_turns", "max_turns=2 reached")
            assert meta(h)["turn"] == meta(h)["model_calls"] == len(srv.requests) == total
        assert agent.submit("finish") == ("replied", "done")
    finally:
        srv.close()
    assert meta(h)["turn"] == meta(h)["model_calls"] == len(srv.requests) == 5
    assert meta(h)["status"] == "idle"


# ---- Freehand changes ----------------------------------------------------------------------------------------------- #
def test_prompt_names_the_real_transcript_path(tmp_path):
    srv = FakeResponses([[say("ok")]])
    try:
        h = make_session(tmp_path, srv.url)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    sent = srv.requests[0]["instructions"]
    assert "{transcript_path}" not in sent and "{image_part}" not in sent
    assert f"Your editable context is stored in {h / 'transcript.json'}." in sent
    assert (f"so you can stay more focused and do better work. To view an image, add it as an input_image part to "
            f"{h / 'transcript.json'}; you will see it on the next turn.") in sent
    assert "Tool: bash." in sent and "finish" not in sent
    assert "When the task is done, reply without calling a tool" in sent
    assert [t["name"] for t in srv.requests[0]["tools"]] == ["bash"]
    assert "setsid" not in json.dumps(srv.requests[0]["tools"])     # not on macOS; nohup is everywhere


def test_gateway_model_names_get_the_builtin_price(tmp_path):
    mod = load_runtime(tmp_path / "s")
    assert mod.base_model("gw-gpt-6-astra") == "gpt-6-astra"
    assert mod.base_model("my-gateway-claude-opus-5-5") == "claude-opus-5-5"
    assert mod.base_model("gpt-6.1-sol") == "gpt-6.1-sol" and mod.base_model("mystery") == "mystery"
    srv = FakeResponses([[say("ok")]])
    try:
        h = make_session(tmp_path, srv.url, model="gw-gpt-6-astra", pricing_per_token=None)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    assert meta(h)["cost_known"] is True and meta(h)["cost_usd"] > 0


def test_accounts_pin_the_gateway_deployment_but_keep_the_configured_name(tmp_path):
    srv = FakeResponses([[call("bash", 1, command="echo hi")], [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url, model="gw-gpt-6-astra", pricing_per_token=None,
                         accounts={"gw-": "team-a"})
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    assert [r["model"] for r in srv.requests] == ["gw/gpt-6-astra@team-a"] * 2
    assert meta(h)["cost_known"] is True and meta(h)["cost_usd"] > 0      # priced as gpt-6-astra
    from freehand.runtime import providers
    assert providers.deployment("gpt-6.1-sol", {"gw-": "team-a"}) == "gpt-6.1-sol"
    assert providers.deployment("gw-gpt-6-astra", None) == "gw-gpt-6-astra"


def test_api_key_is_sent_only_from_the_configured_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_TEST_KEY", "test-key-123")
    srv = FakeResponses([[say("ok")]])
    try:
        h = make_session(tmp_path, srv.url, api_key_env="FREEHAND_TEST_KEY")
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    assert srv.headers[0].get("Authorization") == "Bearer test-key-123"
    assert "test-key-123" not in (h / "config.json").read_text()
    assert "test-key-123" not in (h / "transcript.json").read_text()

    srv = FakeResponses([[say("ok")]])
    try:
        h2 = make_session(tmp_path / "second", srv.url)          # api_key_env: None
        assert load_runtime(h2).Agent(h2).run() == 0
    finally:
        srv.close()
    assert "Authorization" not in srv.headers[0]


def test_unknown_model_shows_no_cost_and_known_model_uses_builtin_price(tmp_path):
    script = [[call("bash", 1, command="true")], [say("ok")]]
    srv = FakeResponses(script)
    try:
        h = make_session(tmp_path, srv.url, pricing_per_token=None)       # model "fake": no built-in price
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    status = [t for t in developer_texts(transcript(h)) if "[harness] turn 1" in t][0]
    assert "$" not in status and meta(h)["cost_known"] is False and meta(h)["cost_usd"] == 0

    srv = FakeResponses(script)
    try:
        h2 = make_session(tmp_path / "second", srv.url, pricing_per_token=None, model="gpt-6-astra")
        assert load_runtime(h2).Agent(h2).run() == 0
    finally:
        srv.close()
    assert meta(h2)["cost_known"] is True and meta(h2)["cost_usd"] > 0


# ---- editable context ------------------------------------------------------------------------------------------------ #
def test_context_suffix_edit_preserves_prefix_without_reloading_framework(tmp_path):
    def compact_and_try_self_edit(body):
        # Keep the complete first stage; replace only the second stage with a summary.
        keep = len(srv.requests[1]["input"])
        command = "\n".join([
            "python3 - <<'PY'",
            "import json, os",
            "from pathlib import Path",
            "h = Path(os.environ['FREEHAND_SESSION'])",
            "p = h / 'transcript.json'",
            "t = json.loads(p.read_text())",
            "summary = {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'Stage two complete; hello.txt verified.'}]}",
            f"t['items'] = t['items'][:{keep}] + [summary]",
            "p.write_text(json.dumps(t))",
            "(h / 'prompt.md').write_text('REPLACEMENT PROMPT')",
            "p = h / 'config.json'",
            "c = json.loads(p.read_text())",
            "c.update(model='replacement-model', reasoning_effort='low', max_turns=1, api_base='http://127.0.0.1:1')",
            "p.write_text(json.dumps(c))",
            "with (h / 'src' / 'agent.py').open('a') as f: f.write('\\ndef broken(:\\n')",
            "PY",
        ])
        return [call("bash", 3, command=command)]

    srv = FakeResponses([
        [call("bash", 1, command="echo hello > hello.txt && cat hello.txt")],
        [call("bash", 2, command="echo dispensable-stage-two-detail && test -s hello.txt")],
        compact_and_try_self_edit,
        [say("hello.txt verified")],
    ])
    try:
        h = make_session(tmp_path, srv.url)
        approved_prompt = expected_prompt(h)
        result = run_runner(h)
    finally:
        srv.close()

    assert result.returncode == 0, result.stderr
    assert len(srv.requests) == 4
    prefix = srv.requests[1]["input"]
    sent = srv.requests[3]["input"]
    assert sent[:len(prefix)] == prefix
    assert sent[len(prefix)]["content"][0]["text"] == "Stage two complete; hello.txt verified."
    assert not any(i.get("call_id") == "call_bash_2" for i in sent)
    assert any(i.get("type") == "function_call_output" and i.get("call_id") == "call_bash_3" for i in sent)
    assert {i["call_id"] for i in sent if i.get("type") == "function_call"} == {
        i["call_id"] for i in sent if i.get("type") == "function_call_output"
    }
    for request in srv.requests:
        assert request["instructions"] == approved_prompt
        assert request["model"] == "fake"
        assert request["reasoning"] == {"effort": "high"}
    m = meta(h)
    assert m["status"] == "done"
    assert m["transcript_edits"] == 1 and m["model_calls"] == 4
    assert m["cached_tokens"] == 3600 and m["cost_usd"] > 0
    assert m["restarts"] == m["crashes"] == m["prompt_reloads"] == m["config_reloads"] == 0
    assert (tmp_path / "work" / "hello.txt").read_text() == "hello\n"
    assert (h / "log" / "outputs" / "t002_c1.txt").read_text().count("dispensable-stage-two-detail") >= 1
    assert "def broken(:" in (h / "src" / "agent.py").read_text()


def test_invalid_transcript_json_keeps_the_previous_context(tmp_path):
    srv = FakeResponses([
        [call("bash", 1, command="echo 'not json' > \"$FREEHAND_SESSION/transcript.json\"")],
        [say("ok")],
    ])
    try:
        h = make_session(tmp_path, srv.url)
        result = run_runner(h)
    finally:
        srv.close()
    assert result.returncode == 0, result.stderr
    sent = srv.requests[1]["input"]
    assert sent[0] == srv.requests[0]["input"][0]
    assert any("could not be loaded" in t for t in developer_texts(sent))
    assert meta(h)["status"] == "done"


# ---- transcript edit schema guard ---------------------------------------------------------------- #
def _guard_agent(tmp_path, provider="openai-responses"):
    h = make_session(tmp_path, "http://127.0.0.1:1")
    mod = load_runtime(h)
    agent = mod.Agent(h)
    agent.load_config()
    agent.provider = mod._providers.get(provider)
    if provider == mod._providers.ANTHROPIC:
        initial = {"role": "user", "content": [{"type": "text", "text": "original"}]}
    elif provider == mod._providers.CHAT:
        initial = {"role": "user", "content": "original"}
    else:
        initial = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "original"}]}
    agent.items = [initial]
    agent.save_transcript()
    return agent, h, mod


def _assert_guard_rejects(agent, h, raw):
    previous_items = copy.deepcopy(agent.items)
    previous_raw = (h / "transcript.json").read_bytes()
    previous_good = (h / ".state" / "transcript.last_good.json").read_bytes()
    if isinstance(raw, str):
        raw = raw.encode()
    (h / "transcript.json").write_bytes(raw)
    agent.load_transcript_if_edited()
    assert agent.items == previous_items
    assert (h / "transcript.json").read_bytes() == previous_raw
    assert (h / ".state" / "transcript.last_good.json").read_bytes() == previous_good
    assert not agent.edited_pending
    assert any("could not be loaded" in note for note in agent.notes)


@pytest.mark.parametrize("items", [
    [{"content": "missing role"}],
    [{"role": "user"}],
    [{"role": "user", "content": {}}],
    [{"role": "invalid", "content": "bad"}],
])
def test_transcript_guard_rejects_bare_or_invalid_messages(tmp_path, items):
    agent, h, _ = _guard_agent(tmp_path)
    _assert_guard_rejects(agent, h, json.dumps({"items": items}))


@pytest.mark.parametrize("items", [
    [{"type": "function_call", "name": "bash", "arguments": "{}"}],
    [{"type": "function_call", "call_id": "c1", "arguments": "{}"}],
    [{"type": "function_call", "call_id": "c1", "name": "bash"}],
    [{"type": "function_call_output", "output": "orphan"}],
    [{"type": "function_call_output", "call_id": "c1", "output": "orphan"}],
    [{"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{}"},
     {"type": "function_call_output", "call_id": "other", "output": "mismatch"}],
    [{"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{}"},
     {"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{}"},
     {"type": "function_call_output", "call_id": "c1", "output": "one"}],
    [{"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{}"},
     {"type": "function_call_output", "call_id": "c1", "output": "one"},
     {"type": "function_call_output", "call_id": "c1", "output": "two"}],
    [{"type": "function_call_output", "call_id": "c1", "output": "early"},
     {"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{}"}],
    [{"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{}"}],
])
def test_transcript_guard_rejects_responses_tool_pairing_errors(tmp_path, items):
    agent, h, _ = _guard_agent(tmp_path)
    _assert_guard_rejects(agent, h, json.dumps({"items": items}))


@pytest.mark.parametrize("items", [
    [{"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "bash", "arguments": "{}"}}]}],
    [{"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]}],
    [{"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "function": {"arguments": "{}"}}]}],
    [{"role": "tool", "content": "orphan"}],
    [{"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
     {"role": "tool", "content": "missing id"}],
    [{"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
     {"role": "tool", "tool_call_id": "other", "content": "mismatch"}],
    [{"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
     {"role": "tool", "tool_call_id": "c1", "content": "one"},
     {"role": "tool", "tool_call_id": "c1", "content": "two"}],
])
def test_transcript_guard_rejects_chat_tool_errors(tmp_path, items):
    test_agent, h, _ = _guard_agent(tmp_path, "openai-chat")
    _assert_guard_rejects(test_agent, h, json.dumps({"items": items}))


@pytest.mark.parametrize("items", [
    [{"role": "assistant", "content": [{"type": "tool_use", "name": "bash", "input": {}}]}],
    [{"role": "user", "content": [{"type": "tool_result", "content": "orphan"}]}],
    [{"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "bash", "input": {}}]},
     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "other", "content": "bad"}]}],
])
def test_transcript_guard_rejects_anthropic_tool_errors(tmp_path, items):
    agent, h, _ = _guard_agent(tmp_path, "anthropic")
    _assert_guard_rejects(agent, h, json.dumps({"items": items}))


@pytest.mark.parametrize("provider,items", [
    ("openai-responses", [{"type": "message", "role": "user", "content": None}]),
    ("openai-responses", [{"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{"}]),
    ("openai-responses", [{"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "[]"}]),
    ("openai-responses", [{"type": "function_call_output", "call_id": "c1", "output": None}]),
    ("openai-chat", [{"role": "user", "content": None}]),
    ("openai-chat", [{"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "function": {"name": "bash", "arguments": "{"}}]}]),
    ("anthropic", [{"role": "user", "content": None}]),
    ("anthropic", [{"role": "assistant", "content": [
        {"type": "tool_use", "id": "c1", "name": "bash", "input": {}}]}]),
])
def test_transcript_guard_rejects_invalid_content_and_arguments(tmp_path, provider, items):
    agent, h, _ = _guard_agent(tmp_path, provider)
    _assert_guard_rejects(agent, h, json.dumps({"items": items}))


def test_transcript_guard_accepts_null_chat_assistant_content(tmp_path):
    agent, h, mod = _guard_agent(tmp_path, "openai-chat")
    edited = [copy.deepcopy(agent.items[0]), {"role": "assistant", "content": None}]
    (h / "transcript.json").write_text(json.dumps({"items": edited}))
    agent.load_transcript_if_edited()
    assert agent.items == edited


@pytest.mark.parametrize("provider", ["openai-responses", "openai-chat", "anthropic"])
def test_transcript_guard_accepts_valid_tool_sequences(tmp_path, provider):
    agent, h, mod = _guard_agent(tmp_path, provider)
    initial = copy.deepcopy(agent.items[0])
    if provider == mod._providers.RESPONSES:
        edited = [initial,
                  {"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{}"},
                  {"type": "function_call_output", "call_id": "c1", "output": "done"}]
    elif provider == mod._providers.CHAT:
        edited = [initial,
                  {"role": "assistant", "content": None, "tool_calls": [
                      {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
                  {"role": "tool", "tool_call_id": "c1", "content": "done"}]
    else:
        edited = [initial,
                  {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "bash", "input": {}}]},
                  {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "done"}]}]
    (h / "transcript.json").write_text(json.dumps({"items": edited}))
    agent.load_transcript_if_edited()
    assert agent.items == edited
    assert agent.edited_pending


def test_transcript_guard_accepts_other_native_responses_items(tmp_path):
    agent, h, _ = _guard_agent(tmp_path)
    native = {"type": "web_search_call", "id": "search-1", "action": {"type": "search"}}
    edited = [copy.deepcopy(agent.items[0]), native]
    (h / "transcript.json").write_text(json.dumps({"items": edited}))
    agent.load_transcript_if_edited()
    assert agent.items == edited


@pytest.mark.parametrize("raw", [
    "not json",
    "null",
    "42",
    "{}",
    '{"items": {}}',
    '{"items": [1]}',
    '{"items": ["bad"]}',
])
def test_transcript_guard_rejects_malformed_json_and_collections(tmp_path, raw):
    agent, h, _ = _guard_agent(tmp_path)
    _assert_guard_rejects(agent, h, raw)


def test_transcript_guard_preserves_last_good_and_rejected_file(tmp_path):
    agent, h, _ = _guard_agent(tmp_path)
    previous_raw = (h / "transcript.json").read_bytes()
    (h / "transcript.json").write_text('{"items": [{"role": "user"}]}')
    good = h / ".state" / "transcript.last_good.json"
    previous_good = good.read_bytes()
    agent.load_transcript_if_edited()
    assert agent.items == [{"type": "message", "role": "user",
                            "content": [{"type": "input_text", "text": "original"}]}]
    assert good.read_bytes() == previous_good
    assert (h / "transcript.json").read_bytes() == previous_raw
    assert any("could not be loaded" in note for note in agent.notes)


@pytest.mark.parametrize("rejection", ["http-400", "response.failed", "error"])
@pytest.mark.parametrize("resume", [False, True], ids=["same-run", "resumed-edit"])
def test_api_rejected_transcript_edit_restores_last_accepted_context(tmp_path, rejection, resume):
    requests = []
    edit = "\n".join([
        "python3 - <<'PY'",
        "import json, os",
        "from pathlib import Path",
        "p = Path(os.environ['FREEHAND_SESSION']) / 'transcript.json'",
        "t = json.loads(p.read_text())",
        # Unpaired outputs are now dropped locally. Use a well-formed pair whose ID the fake server rejects.
        "t['items'] = t['items'][:1] + [",
        "    dict(type='function_call', call_id='orphan', name='bash', arguments='{}'),",
        "    dict(type='function_call_output', call_id='orphan', output='invalid edit')]",
        "p.write_text(json.dumps(t))",
        "PY",
    ])

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            if any(i.get("call_id") == "orphan" for i in request["input"]):
                error = {"code": "validation_error",
                         "message": "No tool call found for function call output with call_id orphan."}
                if rejection == "http-400":
                    reply(self, 400, {"error": error})
                elif rejection == "response.failed":
                    send_sse(self, [{"type": rejection, "response": {"status": "failed", "error": error}}])
                else:
                    send_sse(self, [{"type": rejection, **error}])
            else:
                output = ([call("bash", 1, command=edit)] if len(requests) == 1 else
                          [say("recovered")])
                reply(self, 200, {"id": f"resp{len(requests)}", "status": "completed", "output": output,
                                  "usage": {"input_tokens": 10, "output_tokens": 1}})

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url, max_turns=1 if resume else 4)
        if resume:
            assert run_runner(h).returncode == 0
            assert meta(h)["transcript_edit_pending"] is True
            good = json.loads((h / ".state" / "transcript.last_good.json").read_text())["items"]
            assert good == requests[0]["input"]
            config = json.loads((h / "config.json").read_text())
            config["max_turns"] = 4
            (h / "config.json").write_text(json.dumps(config))
        result = run_runner(h)
    finally:
        server.shutdown()
        server.server_close()
    assert result.returncode == 0, result.stderr
    assert len(requests) == 3
    assert requests[2]["input"][0] == requests[0]["input"][0]
    assert not any(i.get("call_id") == "orphan" for i in transcript(h))
    assert any("last accepted transcript was restored" in t for t in developer_texts(requests[2]["input"]))
    assert meta(h)["status"] == "done" and meta(h)["model_calls"] == 2
    assert meta(h)["bash_calls"] == 1 and meta(h)["transcript_edit_pending"] is False
    journal = [json.loads(line) for line in (h / "log" / "journal.jsonl").read_text().splitlines()]
    assert len([item for item in journal if item["kind"] == "transcript_revert"]) == 1
    assert "; retrying in " not in (h / "log" / "harness.log").read_text()


# ---- runner and failure handling ------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("exit_code", [1, 75])
def test_runner_propagates_failure_without_restart(tmp_path, exit_code):
    h = make_session(tmp_path, "http://127.0.0.1:1")
    (h / "src" / "agent.py").write_text(
        "from pathlib import Path\n"
        "with Path('invocations').open('a') as f: f.write('started\\n')\n"
        f"raise SystemExit({exit_code})\n"
    )
    result = run_runner(h, timeout=10)
    assert result.returncode == exit_code
    assert (h / "invocations").read_text() == "started\n"


def test_unhandled_runtime_error_is_recorded_as_stopped(tmp_path):
    h = make_session(tmp_path, "http://127.0.0.1:1")
    config = json.loads((h / "config.json").read_text())
    config["max_turns"] = {"invalid": "type"}
    (h / "config.json").write_text(json.dumps(config))
    result = run_runner(h, timeout=10)
    assert result.returncode == 1
    assert meta(h)["status"] == "error" and meta(h)["crashes"] == 1
    assert "TypeError" in (h / ".state" / "last_error.txt").read_text()


# ---- tools ----------------------------------------------------------------------------------------------------------- #
IMAGE_INTO_TRANSCRIPT = "\n".join([
    "python3 - <<'PY'",
    "import base64, json, os",
    "from pathlib import Path",
    "p = Path(os.environ['FREEHAND_SESSION']) / 'transcript.json'",
    "t = json.loads(p.read_text())",
    "data = base64.b64encode(Path('img.png').read_bytes()).decode()",
    "t['items'].append({'type': 'message', 'role': 'user', 'content': [",
    "    {'type': 'input_image', 'image_url': 'data:image/png;base64,' + data}]})",
    "p.write_text(json.dumps(t))",
    "PY",
])


def test_bash_timeout_kills_process_group(tmp_path):
    srv = FakeResponses([[call("bash", 1, command="sleep 30; echo late", timeout_s=1)], [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    outs = [i["output"] for i in transcript(h) if i.get("type") == "function_call_output"]
    assert "[killed after 1s timeout]" in outs[0]


def test_the_model_views_an_image_by_adding_it_to_the_transcript(tmp_path):
    """No view_image tool: the model adds the image to transcript.json and the next request carries it."""
    srv = FakeResponses([[call("bash", 1, command=IMAGE_INTO_TRANSCRIPT)], [say("seen")]])
    try:
        h = make_session(tmp_path, srv.url)
        (tmp_path / "work" / "img.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    parts = [c for i in srv.requests[1]["input"] if isinstance(i.get("content"), list) for c in i["content"]]
    assert any(c.get("type") == "input_image" and c["image_url"].startswith("data:image/png;base64,") for c in parts)
    assert meta(h)["transcript_edits"] == 1 and meta(h)["status"] == "done"
    edits = [json.loads(ln) for ln in (h / "log" / "journal.jsonl").read_text().splitlines() if '"transcript_edit"' in ln]
    assert [e["viewed"] for e in edits] == [[{"kb": 0, "w": 0, "h": 0}]]     # an image viewed, not a context edit


def test_a_tool_that_raises_answers_the_model_instead_of_crashing(tmp_path):
    srv = FakeResponses([[call("bash", 1, command="true"), call("bash", 2, command="true", timeout_s="soon")],
                         [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url)
        (tmp_path / "file").write_text("x")
        cfg = json.loads((h / "config.json").read_text())
        cfg["workdir"] = str(tmp_path / "file" / "sub")            # mkdir fails: the tool raises
        (h / "config.json").write_text(json.dumps(cfg))
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    outs = [i["output"] for i in transcript(h) if i.get("type") == "function_call_output"]
    assert outs[0].startswith("bash: the tool call failed (") and "timeout_s must be a number" in outs[1]
    assert meta(h)["status"] == "done" and meta(h)["crashes"] == 0


def test_a_tool_call_left_without_a_result_is_repaired_on_resume(tmp_path):
    srv = FakeResponses([[call("bash", 1, command="sleep 30", timeout_s=60)], [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url)
        mod = load_runtime(h)
        agent = mod.Agent(h)
        agent.tool_bash = lambda args, k: (_ for _ in ()).throw(KeyboardInterrupt())   # dies mid-command
        with pytest.raises(KeyboardInterrupt):
            agent.run()
        agent.save_transcript(good=False)                    # what main() saves after a crash
        agent.save_meta()
        assert [i.get("type") for i in transcript(h)][-1] == "function_call"
        assert mod.Agent(h).run() == 0
    finally:
        srv.close()
    sent = srv.requests[1]["input"]
    out = [i for i in sent if i.get("type") == "function_call_output"]
    assert len(out) == 1 and out[0]["output"].startswith("[harness] this tool call has no result")
    assert any("1 tool call(s) had no result" in t for t in developer_texts(sent))


def test_a_reply_without_a_tool_call_ends_a_headless_run(tmp_path):
    srv = FakeResponses([[call("bash", 1, command="true")], [say("all done")], [say("never asked")]])
    try:
        h = make_session(tmp_path, srv.url)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    m = meta(h)
    assert m["status"] == "done" and m["finish_summary"] == "all done" and len(srv.requests) == 2


def test_a_reply_cut_off_by_the_output_limit_does_not_end_the_run(tmp_path):
    """Cut off is not the model deciding it is done: it gets another call."""
    answers = [("incomplete", "half a"), ("completed", "whole answer")]
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            status, text = answers[len(hits)]
            hits.append(text)
            reply(self, 200, {"id": f"r{len(hits)}", "status": status, "model": "fake", "output": [say(text)],
                              "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
                              "usage": {"input_tokens": 10, "output_tokens": 1}})

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        server.shutdown()
        server.server_close()
    m = meta(h)
    assert hits == ["half a", "whole answer"] and m["status"] == "done" and m["finish_summary"] == "whole answer"


def test_view_image_is_no_longer_a_tool(tmp_path):
    srv = FakeResponses([[call("view_image", 1, path="img.png")], [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    outs = [i["output"] for i in transcript(h) if i.get("type") == "function_call_output"]
    assert outs[0] == "unknown tool view_image"


def test_image_rejected_by_the_api_is_dropped_instead_of_killing_the_run(tmp_path):
    """An image the model added to its transcript that the API rejects: the edit is reverted and the run goes on."""
    state = {"rejected": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            has_image = any(c.get("type") == "input_image"
                            for i in body["input"] if isinstance(i.get("content"), list) for c in i["content"])
            if has_image:
                state["rejected"] += 1
                reply(self, 400, {"error": {"message": "The image data you provided does not represent a valid image.",
                                            "code": "invalid_value"}})
                return
            out = ([{"type": "function_call", "id": "fc1", "call_id": "c1", "name": "bash",
                     "arguments": json.dumps({"command": IMAGE_INTO_TRANSCRIPT})}] if "asked" not in state else
                   [say("recovered")])
            state["asked"] = True
            reply(self, 200, {"id": "r", "status": "completed", "model": "fake", "output": out,
                              "usage": {"input_tokens": 10, "output_tokens": 1}})

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url)
        (tmp_path / "work" / "img.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)   # valid magic, unusable payload
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        server.shutdown()
        server.server_close()
    assert state["rejected"] == 1
    items = transcript(h)
    assert not [c for i in items if isinstance(i.get("content"), list) for c in i["content"]
                if c.get("type") == "input_image"]
    assert any("rejected your edited transcript" in c.get("text", "")
               for i in items if isinstance(i.get("content"), list) for c in i["content"])
    assert meta(h)["status"] == "done"


# ---- Harbor adapter --------------------------------------------------------------------------------------------------- #
def test_harbor_adapter_points_at_the_packaged_runtime():
    pytest.importorskip("harbor")
    from freehand.integrations import harbor as adapter
    assert (adapter.RUNTIME / "agent.py").is_file() and adapter.PROMPT.is_file()
    assert adapter.FreehandAgent.name() == "freehand"


def test_the_context_estimate_after_an_edit_counts_images_not_their_bytes(tmp_path):
    mod = load_runtime(tmp_path / "s")
    text = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "x" * 4000}]}]
    image = {"type": "message", "role": "user", "content": [
        {"type": "input_image", "image_url": "data:image/png;base64," + "A" * 1_000_000}]}
    assert mod.text_size(text + [image])[1] == 1 and mod.text_size(text + [image])[0] < 5000
    est, i0, i1 = mod.estimate_tokens(10_000, text, text + [image])
    assert est == pytest.approx(10_000 + mod.IMAGE_TOKENS_EST, rel=0.05)    # was ~2.5M when scaled by bytes
    assert (i0, i1) == (0, 1)
    est, _, _ = mod.estimate_tokens(10_000 + mod.IMAGE_TOKENS_EST, text + [image], text)
    assert est == pytest.approx(10_000, rel=0.05)


def test_a_second_edit_before_the_next_request_starts_from_the_first_edits_estimate(tmp_path):
    mod = load_runtime(tmp_path / "s")
    h = tmp_path / "s"
    agent = mod.Agent(h)
    agent.start()
    text = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "x" * 4000}]}
    image = {"type": "message", "role": "user", "content": [
        {"type": "input_image", "image_url": "data:image/png;base64," + "A" * 200_000}]}
    agent.items = [text]
    agent.save_transcript()
    agent.meta["last_context_tokens"] = 10_000
    seen = []
    agent.observer = lambda kind, data: seen.append(data) if kind == "transcript_edit" else None
    for items in ([text, image, image], [text]):                     # add two images, then take them out again
        (h / "transcript.json").write_text(json.dumps({"items": items}))
        agent.load_transcript_if_edited()
        agent.save_transcript()
    first, second = seen
    assert (first["images_before"], first["images_after"]) == (0, 2)
    assert first["tokens_after_est"] == pytest.approx(10_000 + 2 * mod.IMAGE_TOKENS_EST, rel=0.05)
    assert second["tokens_before"] == first["tokens_after_est"]
    assert second["tokens_after_est"] == pytest.approx(10_000, rel=0.05)


def test_an_edit_counts_as_viewing_images_only_when_it_adds_images_and_nothing_else(tmp_path):
    mod = load_runtime(tmp_path / "s")
    png = base64.b64encode(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + (1400).to_bytes(4, "big") + (954).to_bytes(4, "big")
                           + b"\x00" * 64).decode()
    old_png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x01" * 64).decode()
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}}       # Messages
    shown = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": old_png}}
    before = [{"role": "user", "content": "look at my screenshots"},
              {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
              {"role": "user", "content": [{"type": "text", "text": "earlier"}, shown]}]
    labelled = [{"role": "user", "content": [{"type": "text", "text": "look at my screenshots"},
                                             {"type": "text", "text": "[screenshots attached]"}, image, image]}, *before[1:]]
    assert mod.viewed_images(before, labelled) == [{"kb": 0, "w": 1400, "h": 954}] * 2
    swapped = [*before[:2], {"role": "user", "content": [{"type": "text", "text": "earlier"}, image]}]
    assert mod.viewed_images(before, swapped) == [{"kb": 0, "w": 1400, "h": 954}]
    appended = [*before, {"type": "message", "role": "user", "content": [
        {"type": "input_image", "image_url": "data:image/png;base64," + png}]}]                         # Responses
    assert mod.viewed_images(before, appended) == [{"kb": 0, "w": 1400, "h": 954}]
    assert mod.viewed_images(labelled, before) is None                       # images taken out: an edit
    assert mod.viewed_images(before, [before[0], *labelled[1:2], *before[2:]]) is None
    assert mod.viewed_images(before, [{"role": "user", "content": "rewritten"}, *before[1:], appended[-1]]) is None
    assert mod.viewed_images(before, [*before[1:], appended[-1]]) is None   # an item dropped as well


def test_submit_finalization_failure_clears_live_state_and_next_request(tmp_path, monkeypatch):
    from freehand.runtime import agent as runtime

    for failure in ("cancel", "receipt", "turn_end", "save_meta"):
        root = tmp_path / failure
        a = runtime.Agent(root)
        a.start()
        a.provider = type("Provider", (), {
            "user": lambda self, parts: {"role": "user", "content": parts},
            "open_calls": lambda self, items: [],
            "tool_result": lambda self, call_id, output: {"role": "tool", "content": output},
        })()
        a._live_turn_active = True
        a._live_text = "old"
        a._live_request_id = "old-request"
        a._live_native_calls = {"bash": ["old"]}
        a._submit_chat_ids = ["queued"]
        monkeypatch.setattr(a, "run_turn", lambda interactive: ("error", "failed"))
        if failure == "cancel":
            a.run_turn = lambda interactive: (_ for _ in ()).throw(runtime.Cancelled())
            on_cancel = lambda: (_ for _ in ()).throw(OSError("cancel callback failed"))
        else:
            on_cancel = None
        if failure == "receipt":
            original_journal = a.journal
            def journal(kind, **fields):
                if kind == "chat_committed":
                    raise OSError("receipt failed")
                return original_journal(kind, **fields)
            monkeypatch.setattr(a, "journal", journal)
            a.run_turn = lambda interactive: ("replied", "ok")
        if failure == "turn_end":
            original_journal = a.journal
            def journal(kind, **fields):
                if kind == "turn_end":
                    raise OSError("turn_end failed")
                return original_journal(kind, **fields)
            monkeypatch.setattr(a, "journal", journal)
        if failure == "save_meta":
            monkeypatch.setattr(a, "save_meta", lambda: (_ for _ in ()).throw(OSError("save failed")))
        with pytest.raises(OSError):
            a.submit("first", request_id="first", on_cancel=on_cancel)
        assert not a._live_turn_active and not a._live_text and not a._live_request_id
        assert not a._live_native_calls and not a._submit_chat_ids
        monkeypatch.undo()
        previous = json.loads(a.live_turn.path.read_text())
        a.run_turn = lambda interactive: (a.observe("model_call", turn=a.meta["turn"] + 1) or ("replied", "next"))
        assert a.submit("second", request_id="second") == ("replied", "next")
        current = json.loads(a.live_turn.path.read_text())
        assert current["seq"] > previous["seq"] and current["request_id"] is None
        assert not a._live_turn_active and not a._live_request_id


def test_retry_resets_live_output_instead_of_concatenating(tmp_path):
    from freehand.runtime import agent as runtime

    a = runtime.Agent(tmp_path)
    a.observe("model_call", turn=1)
    a._on_stream("response.output_text.delta", {"delta": "first"})
    a.live_turn._flush()
    assert json.loads(a.live_turn.path.read_text())["text"] == "first"
    a._reset_live_output()
    a._on_stream("response.output_text.delta", {"delta": "second"})
    a.live_turn._flush()
    assert json.loads(a.live_turn.path.read_text())["text"] == "second"
    a.observe("transport_fallback", message="fallback")
    a.live_turn._flush()
    assert json.loads(a.live_turn.path.read_text())["text"] == ""
    a._on_stream("response.output_text.delta", {"delta": "continued"})
    a.observe("transport_fallback", message="continue", preserve_output=True)
    a.live_turn._flush()
    assert json.loads(a.live_turn.path.read_text())["text"] == "continued"
    a.finish_live_turn()


def test_tagged_response_waits_for_confirmed_continuation(tmp_path):
    from freehand.runtime import agent as runtime

    a = runtime.Agent(tmp_path)
    a.observe("model_call", turn=1)
    a._on_stream("response.output_text.delta", {"delta": "primary"})
    a._on_stream("response.output_text.delta", {"delta": "followup", "request_id": "B"})
    a.live_turn._flush()
    data = json.loads(a.live_turn.path.read_text())
    assert data["text"] == "primary" and data["request_id"] is None
    a.observe("steer_continued", messages=[], request_id="B")
    a.live_turn._flush()
    data = json.loads(a.live_turn.path.read_text())
    assert data["text"] == "followup" and data["request_id"] == "B"
    # A primary with no phone ID still clears on a confirmed continuation.
    a.observe("steer_continued", messages=[], request_id=None)
    a.live_turn._flush()
    assert json.loads(a.live_turn.path.read_text())["text"] == ""
    a.finish_live_turn()
