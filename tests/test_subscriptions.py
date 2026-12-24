"""Subscription routes with offline CLI and HTTP transports."""
import json

import pytest

from fakes import make_session
from freehand import session
from freehand.runtime import agent, providers, subscriptions as subs


def routed(tmp_path, monkeypatch, name, **extra):
    monkeypatch.setattr(subs, "login_status", lambda home: (True, None))
    cfg = dict(model=subs.ASTRA, provider=providers.RESPONSES, auth="chatgpt")
    if name == "neon":
        extra.setdefault("agy_transport", "print")
        cfg = dict(model=subs.NEON, provider=providers.CHAT, auth="api_key",
                   api_base=subs.OPENROUTER, api_key_env=subs.KEY)
    monkeypatch.setattr(session, "load_settings", lambda: dict(cfg, subscription_route=name, **extra))
    config = session.new_config(tmp_path, interactive=False, overrides=extra)
    assert subs.route(config) == name
    assert not subs.route(dict(config, api_base="http://localhost"))
    assert not subs.route(dict(config, subscription_route=None))
    a = agent.Agent(make_session(tmp_path, config.pop("api_base"), **config))
    a.start()
    return a


def quota(left):
    return {"status": "SUCCESS", "response": f"Gemini Models\tWeekly Limit Remaining\t{left}%\n"
            "Gemini Models\tFive Hour Limit Remaining\t50%"}


def test_profile_handoff_and_restart(tmp_path, monkeypatch):
    homes = [str(tmp_path / n) for n in ("first", "second")]
    for n in ("first", "second"):
        (tmp_path / n).mkdir()
    a = routed(tmp_path, monkeypatch, "neon", agy_homes=homes)
    calls = []
    remaining = dict.fromkeys(homes, 50)

    def run(owner, args, message=None, *, home, **kwargs):
        if message is None:
            return quota(remaining[home])
        calls.append((home, args, message))
        return {"conversation_id": str(len(calls)), "response": "answer"}

    monkeypatch.setattr(subs, "_run", run)
    assert a.submit("begin") == ("replied", "answer")
    a = agent.Agent(a.h)
    a.start()
    assert a.submit("follow") == ("replied", "answer")
    assert calls[-1][1][-2:] == ["--conversation", "1"]
    remaining[homes[0]] = 0
    assert a.submit("switch") == ("replied", "answer")
    home, args, message = calls[-1]
    assert home == homes[1] and "--conversation" not in args
    assert "begin" in message and "follow" in message and message.endswith("switch")
    remaining[homes[0]] = 100
    a.submit("stay")
    assert calls[-1][0] == homes[1] and calls[-1][1][-2:] == ["--conversation", "3"]
    assert a.meta["cost_usd"] == 0


@pytest.mark.parametrize("bad", [True, False])
def test_neon_no_replay(tmp_path, monkeypatch, bad):
    a = routed(tmp_path, monkeypatch, "neon")

    def run(owner, args, message=None, **kwargs):
        if message is None:
            return {} if bad else quota(10)
        raise subs.AntigravityError("interrupted")

    monkeypatch.setattr(subs, "_run", run)
    monkeypatch.setattr(a, "call_model", lambda: pytest.fail("paid request"))
    assert a.submit("hello")[0] == "error"


def test_empty_reply_identifies_profile_and_never_replays(tmp_path, monkeypatch):
    homes = [str(tmp_path), str(tmp_path.parent)]
    a = routed(tmp_path, monkeypatch, "neon", agy_homes=homes, openrouter_credits=True)
    tasks = []

    def run(owner, args, message=None, *, home):
        if message is None:
            return quota(0 if home == homes[0] else 100)
        tasks.append((home, message))
        return {"status": "SUCCESS", "response": ""}

    monkeypatch.setattr(subs, "_run", run)
    monkeypatch.setattr(a, "call_model", lambda: pytest.fail("paid request"))
    status, summary = a.submit("continue")
    assert status == "error" and "Antigravity profile 2" in summary and "approval" in summary
    assert tasks == [(homes[1], "continue")] and not a._openrouter


@pytest.mark.parametrize("name", ["neon", "astra"])
def test_paid_turn(tmp_path, monkeypatch, name):
    a = routed(tmp_path, monkeypatch, name, openrouter_credits=True)
    monkeypatch.setattr(subs, "_run", lambda *args, **kwargs: quota(0))
    monkeypatch.setattr(providers, "api_key", lambda env: object())
    credentials = a.credentials
    if name == "astra":
        monkeypatch.setattr(a, "credentials", lambda force: credentials(force) if a._openrouter else (None, "chatgpt"))

        def limit(*args):
            raise providers.HTTPStatusError(429, json.dumps({"error": {"code": agent.USAGE_LIMIT_CODE}}))

        monkeypatch.setattr(a.provider, "send", limit)

    def post(owner, url, headers, body, read):
        assert url == subs.OPENROUTER + "/chat/completions"
        assert body["model"] == (subs.NEON if name == "neon" else "openai/" + subs.ASTRA)
        assert body["messages"][-1]["content"] == "hello"
        return {"choices": [{"finish_reason": "stop", "message": {"content": "paid reply"}}],
                "usage": {"cost": 0.125}}

    monkeypatch.setattr(providers, "_post", post)
    assert a.submit("hello") == ("replied", "paid reply")
    assert a.meta["fallback_usd"] == 0.125
    from freehand import ui
    assert "paid OpenRouter" in ui.plan_text(a)
    assert ui.cost_text(a) == "$0.12 OpenRouter total"
    assert not a._openrouter
    if name == "neon":
        monkeypatch.setattr(subs, "_run", lambda *args, **kwargs: quota(10) if len(args) == 2 else {"response": "ok"})
        assert a.submit("next") == ("replied", "ok")
    else:
        monkeypatch.setattr(a.provider, "send", lambda *args: (_ for _ in ()).throw(
            providers.HTTPStatusError(403, "denied")))
        assert a.submit("next")[0] == "error"
    assert not a._openrouter


def test_argon_restricted_to_direct_openrouter(tmp_path, monkeypatch):
    a = routed(tmp_path, monkeypatch, "neon")
    for bad in ("gemini-pro-orchestrator-argon", *subs.ARGON_MODELS):
        a.cfg["model"] = bad
        assert not subs.route(a.cfg) and not subs.argon_route(a.cfg)
        monkeypatch.setattr(a, "call_model", lambda: pytest.fail("disallowed argon request"))
        status, msg = a.submit("hello")
        assert status == "error" and subs.ARGON in msg

    for model in subs.ARGON_MODELS:
        cfg = dict(provider=providers.CHAT, model=model, api_base=subs.OPENROUTER, api_key_env=subs.KEY, auth="api_key")
        assert subs.argon_route(cfg) and not subs.route(cfg)
        for change in (dict(model="google/gemini-4-argon:other"), dict(model="gemini-pro-orchestrator-argon"),
                       dict(subscription_route="neon"), dict(api_base="http://localhost:8010/v1"),
                       dict(provider=providers.RESPONSES), dict(auth="none"), dict(gateway=True), dict(accounts=True)):
            assert not subs.argon_route(dict(cfg, **change))


def test_openrouter_argon_normal_streams_chat_without_batch(tmp_path, monkeypatch):
    h = make_session(tmp_path, subs.OPENROUTER, provider=providers.CHAT, model=subs.ARGON_NORMAL,
                     api_key_env=subs.KEY, auth="api_key", reasoning_effort="high")
    monkeypatch.setattr(providers, "api_key", lambda env: "sk-or-test")

    def post(owner, url, headers, body, read):
        assert url == subs.OPENROUTER + "/chat/completions"
        assert body["model"] == "google/gemini-4-argon" and body["stream"]
        assert body["reasoning"] == {"effort": "high"}
        return {"choices": [{"finish_reason": "stop", "message": {"content": "normal ok"}}]}

    monkeypatch.setattr(providers, "_post", post)
    monkeypatch.setattr(providers.Chat, "send_openrouter_batch", lambda *args: pytest.fail("unexpected batch"))
    a = agent.Agent(h)
    a.start()
    assert a.submit("hello") == ("replied", "normal ok")


def test_openrouter_argon_batch_api_polling_results_and_no_background_jobs(tmp_path, monkeypatch):
    from freehand.suggestions import Suggestions

    cfg = dict(provider=providers.CHAT, model=subs.ARGON, api_key_env=subs.KEY, auth="api_key",
               reasoning_effort="high", pricing_per_token=None, batch_poll_s=0.01, batch_max_poll_s=0.02)
    h = make_session(tmp_path, subs.OPENROUTER, **cfg)
    (h / "session.json").write_text(json.dumps({"cwd": str(tmp_path)}))
    monkeypatch.setattr(providers, "api_key", lambda env: "sk-or-test")
    monkeypatch.setattr(providers, "_post", lambda *args, **kwargs: pytest.fail("chat/completions must not be called"))

    calls = []
    states = ["validating", "in_progress", "completed"]
    inline_mode = [True]

    def fake_json_call(owner, method, url, headers, body=None, **kwargs):
        calls.append((method, url, body))
        if method == "POST" and url == subs.OPENROUTER + "/batches":
            assert list(body.keys()) == ["endpoint", "model", "completion_window", "requests"]
            assert body["endpoint"] == "/v1/chat/completions"
            assert body["model"] == "google/gemini-4-argon"
            assert body["completion_window"] == "24h"
            inner = body["requests"][0]["body"]
            assert "model" not in inner and "stream" not in inner and "stream_options" not in inner
            assert inner["reasoning"] == {"effort": "high"}
            fake_json_call.cid = body["requests"][0]["custom_id"]
            return {"id": "batch-test-1", "status": "validating"}
        if method == "GET" and url == subs.OPENROUTER + "/batches/batch-test-1":
            st = states.pop(0) if states else "completed"
            res = {
                "id": "batch-test-1",
                "status": st,
                "model": "google/gemini-4-argon-20261013",
                "usage": {"prompt_tokens": 41, "completion_tokens": 5, "cost": 0.000132},
            }
            if st == "completed" and inline_mode[0]:
                res["results"] = [{
                    "custom_id": fake_json_call.cid,
                    "response": {
                        "status_code": 200,
                        "body": {
                            "model": "google/gemini-4-argon",
                            "choices": [{"finish_reason": "stop", "message": {
                                "role": "assistant",
                                "content": "batch ok",
                                "reasoning": "checked meter",
                                "reasoning_details": [{"type": "reasoning.encrypted", "data": "sig"}],
                            }}],
                            "usage": {"prompt_tokens": 41, "completion_tokens": 5},
                        },
                    },
                    "error": None,
                }]
            return res
        if method == "GET" and url == subs.OPENROUTER + "/batches/batch-test-1/results":
            return [{"custom_id": fake_json_call.cid, "response": {"status_code": 200, "body": {
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "results endpoint"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3},
            }}}]
        raise AssertionError(f"unexpected call: {method} {url}")

    monkeypatch.setattr(providers, "_json_call", fake_json_call)
    streamed = []
    a = agent.Agent(h)
    a.stream_listener = lambda kind, data: streamed.append((kind, data))
    a.start()
    assert a.submit("hello batch") == ("replied", "batch ok")
    assert [c[0] for c in calls] == ["POST", "GET", "GET", "GET"]
    assert a.meta["cost_usd"] == pytest.approx(0.000132)
    assert ("response.output_text.delta", {"delta": "batch ok"}) in streamed
    assert ("response.reasoning_summary_text.delta", {"delta": "checked meter"}) in streamed

    # Second turn exercises `/batches/{id}/results` fallback when inline `results` is absent.
    inline_mode[0] = False
    states[:] = ["completed"]
    assert a.submit("second") == ("replied", "results endpoint")
    assert calls[-1][1].endswith("/batches/batch-test-1/results")

    # Background auto_title and next-message suggestions must not fire batch jobs.
    before = len(calls)
    monkeypatch.setattr(session, "load_settings", lambda: {})
    assert session.auto_title(h) is None
    assert Suggestions(h / "suggestions.json", lambda r: None).request("t1", a.cfg, [])["status"] == "empty"
    assert len(calls) == before
    assert providers._parse_json_or_ndjson('{"a": 1}\n{"b": 2}\n') == [{"a": 1}, {"b": 2}]


def test_openrouter_argon_batch_cancel_aborts_remote_batch(tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    cfg = dict(provider=providers.CHAT, model=subs.ARGON, api_key_env=subs.KEY, auth="api_key",
               batch_poll_s=5.0, batch_max_poll_s=5.0)
    h = make_session(tmp_path, subs.OPENROUTER, **cfg)
    monkeypatch.setattr(providers, "api_key", lambda env: "sk-or-test")
    submitted = threading.Event()
    cancelled = []

    def fake_json_call(owner, method, url, headers, body=None, **kwargs):
        if method == "POST" and url.endswith("/batches"):
            submitted.set()
            return {"id": "batch-cancel-9", "status": "validating"}
        if method == "POST" and url.endswith("/batches/batch-cancel-9/cancel"):
            assert owner is None
            cancelled.append(url)
            return {"id": "batch-cancel-9", "status": "cancelling"}
        return {"id": "batch-cancel-9", "status": "in_progress"}

    monkeypatch.setattr(providers, "_json_call", fake_json_call)
    a = agent.Agent(h)
    a.start()
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(a.submit, "abort me")
        assert submitted.wait(3)
        a.cancel()
        with pytest.raises(agent.Cancelled):
            fut.result(timeout=3)
    assert cancelled == [subs.OPENROUTER + "/batches/batch-cancel-9/cancel"]


@pytest.mark.parametrize("model, native", [
    (subs.NEON, "gemini-4-neon-medium"), (subs.CARBON, "gemini-4-carbon-medium")])
def test_cli_protocol(tmp_path, monkeypatch, model, native):
    import os
    import sys
    if os.name != "posix":
        pytest.skip("executable fixture uses a shebang")
    a = routed(tmp_path, monkeypatch, "neon", agy_homes=[str(tmp_path)])
    a.cfg.update(model=model, reasoning_effort="medium")
    exe = tmp_path / "agy"
    exe.write_text(f"""#!{sys.executable}
import json, os, sys
assert os.environ['HOME'] == {str(tmp_path)!r}
assert 'AGY_ADC_AUTH' not in os.environ
if sys.argv[1] == 'usage':
    print(json.dumps({quota(20)!r}))
else:
    assert '--disable-slash-commands' in sys.argv
    assert sys.argv[sys.argv.index('--model') + 1] == {native!r}
    assert json.loads(sys.stdin.readline())['message']['content'] == 'hello'
    print(json.dumps(dict(event='step_update', step_update=dict(text='internal'))))
    print(json.dumps(dict(event='result', result=dict(status='SUCCESS', response='done', conversation_id='cid'))))
""")
    exe.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("AGY_ADC_AUTH", "1")
    assert a.submit("hello") == ("replied", "done")
    assert a.meta["antigravity"]["id"] == "cid"
    assert "internal" not in json.dumps(a.items)

    status, advice = a.submit("inspect", [agent.image_part(b"\x89PNG\r\n\x1a\n")])
    assert status == "error" and "ACP transport or OpenRouter" in advice


def test_connection_selection(tmp_path, monkeypatch, capsys):
    from freehand import cli, connections
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path))
    direct = dict(provider=providers.CHAT, model=subs.NEON, api_key_env=subs.KEY, api_base=subs.OPENROUTER)
    neon = dict(direct, subscription_route="neon", auth="api_key")
    assert connections.identity(direct) != connections.identity(neon)
    session.write_settings(dict(direct, active_connection="direct", connections={
        "direct": {"name": "Direct", "config": direct}, "neon": {"name": "Neon", "config": neon}}))
    assert cli.main(["connection", "neon"]) == 0
    assert "* neon" in capsys.readouterr().out
    assert subs.route(session.new_config(tmp_path, interactive=True)) == "neon"
    cfg = session.new_config(tmp_path, interactive=True, overrides={"api_base": "http://localhost"})
    assert not subs.route(cfg) and not cfg["api_key_env"]
    assert cli.main(["connection", "missing"]) == 2
    assert cli.main(["connection", "direct"]) == 0
    assert not subs.route(session.new_config(tmp_path, interactive=True))


def test_profile_setup_resumes_without_changing_default(tmp_path, monkeypatch):
    from freehand import cli
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path / ".freehand"))
    neon = dict(provider=providers.CHAT, model=subs.NEON, api_key_env=subs.KEY, api_base=subs.OPENROUTER,
                subscription_route="neon", auth="api_key")
    session.write_settings(dict(active_connection="astra", connections={
        "astra": {"name": "Astra", "config": {}}, "neon": {"name": "Neon", "config": neon}}))
    signed = [str(tmp_path)]
    monkeypatch.setattr(cli.shutil, "which", lambda _: "agy")

    def check(args, env, **kwargs):
        assert args == ["agy", "login", "--status"]
        return cli.subprocess.CompletedProcess(args, int(env["HOME"] not in signed))

    def login(args, env):
        assert args == ["agy", "login", "--no-browser"]
        assert env["HOME"] not in signed
        signed.append(env["HOME"])
        return 0

    monkeypatch.setattr(cli.subprocess, "run", check)
    monkeypatch.setattr(cli.subprocess, "call", login)
    assert cli.main(["agy-profiles"]) == 0
    assert len(signed) == 1
    for _ in range(2):
        assert cli.main(["agy-profiles", "--setup"]) == 0
    assert len(signed) == 4
    data = session.read_settings()
    assert data["active_connection"] == "astra"
    assert data["connections"]["neon"]["config"]["agy_homes"] == signed


def weekly(fraction, reset):
    return {**quota(0), "command": {"data": {"groups": [
        {"name": "Gemini Models", "buckets": [
            {"window": "weekly", "remaining_fraction": fraction, "reset_time": reset},
            {"window": "5h", "remaining_fraction": 0, "disabled": True}]}
    ]}}}


def test_quota_uses_precise_balance_and_ignores_disabled_limit():
    assert subs.gemini_quota(weekly(0.001, None)) == (False, None)
    assert subs.gemini_quota(weekly(0, None)) == (True, None)
    tabular = quota(25)
    tabular["response"] = tabular["response"].replace("50%", "disabled")
    assert subs.gemini_quota(tabular) == (False, None)
    with pytest.raises(subs.AntigravityError):
        subs.gemini_quota(weekly(None, None))


def test_neon_waits_until_first_reset_and_skips_longer_cooldowns(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    homes = [str(tmp_path / str(i)) for i in range(4)]
    for i in range(4):
        (tmp_path / str(i)).mkdir()
    a = routed(tmp_path, monkeypatch, "neon", agy_homes=homes)
    clock = [int(subs.time.time())]
    monkeypatch.setattr(subs.time, "time", lambda: clock[0])
    monkeypatch.setattr(subs, "login_status", lambda h: (True, subs.cooldowns.account_key("neon", h)))
    probes, tasks, waits = [], [], []
    resets = dict(zip(homes, [clock[0] + days * 86400 for days in (5, 1, 2, 4)]))

    def run(owner, args, message=None, *, home):
        if message is None:
            probes.append(home)
            return weekly(int(clock[0] >= resets[home]), datetime.fromtimestamp(resets[home], timezone.utc).isoformat())
        tasks.append((home, message))
        return {"response": "ready"}

    def wake(seconds):
        waits.append(seconds)
        assert seconds == 86400
        assert a.meta["quota_resume_at"] == resets[homes[1]]
        assert a.meta["quota_plan"] == "Antigravity Gemini"
        assert "Antigravity Gemini quota exhausted" in a.meta["quota_reason"]
        assert subs.select_profile(a) == (None, resets[homes[1]])
        clock[0] += seconds

    monkeypatch.setattr(subs, "_run", run)
    monkeypatch.setattr(a.quota_wake, "wait", wake)
    monkeypatch.setattr(a, "call_model", lambda: pytest.fail("paid request"))
    assert a.submit("once") == ("replied", "ready")
    assert waits == [86400] and probes == homes + [homes[1]]
    assert tasks == [(homes[1], "once")]
    assert "quota_resume_at" not in a.meta
    assert "quota_plan" not in a.meta
    assert "quota_reason" not in a.meta


@pytest.mark.parametrize("credits", [False, True])
def test_neon_rechecks_old_zeroes_before_waiting_or_paying(tmp_path, monkeypatch, credits):
    import os
    homes = [str(tmp_path / str(i)) for i in range(4)]
    for i in range(4):
        (tmp_path / str(i)).mkdir()
    a = routed(tmp_path, monkeypatch, "neon", agy_homes=homes, openrouter_credits=credits)
    keys = {h: subs.cooldowns.account_key("neon", h) for h in homes}
    monkeypatch.setattr(subs, "login_status", lambda h: (True, keys[h]))
    now = subs.time.time()
    for key in keys.values():
        subs.cooldowns.save(key, now + 86400)
        os.utime(key, (now - 3600, now - 3600))
    probes = []

    def run(owner, args, message=None, *, home):
        if message is None:
            probes.append(home)
            return weekly(int(home == homes[2]), now + 7200)
        assert home == homes[2] and message == "hello"
        return {"response": "on plan"}

    monkeypatch.setattr(subs, "_run", run)
    monkeypatch.setattr(a, "wait_or_fallback", lambda *args: pytest.fail("usable profile skipped"))
    assert a.submit("hello") == ("replied", "on plan")
    assert probes == homes[:3]
    assert subs.cooldowns.read(keys[homes[0]]) == now + 7200
    assert subs.cooldowns.read(keys[homes[2]]) is None
    assert subs.cooldowns.read(keys[homes[3]]) == now + 86400


def test_unknown_balance_blocks_payment_but_another_plan_can_still_run(tmp_path, monkeypatch):
    homes = [str(tmp_path), str(tmp_path.parent)]
    a = routed(tmp_path, monkeypatch, "neon", agy_homes=homes, openrouter_credits=True)
    remaining = [0]
    monkeypatch.setattr(subs, "_run", lambda *args, home: {} if home == homes[0] else quota(remaining[0]))
    with pytest.raises(subs.AntigravityError):
        subs.select_profile(a)
    remaining[0] = 10
    assert subs.select_profile(a) == (homes[1], None)


def test_astra_waits_mid_task_without_replaying_tool(tmp_path, monkeypatch):
    from fakes import call, say
    a = routed(tmp_path, monkeypatch, "astra")
    clock = [1800000000]
    monkeypatch.setattr(subs.time, "time", lambda: clock[0])
    key = subs.cooldowns.account_key("astra", "account")
    monkeypatch.setattr(subs.cooldowns, "chatgpt_key", lambda: key)
    monkeypatch.setattr(a, "credentials", lambda force: (None, "chatgpt"))
    calls = []

    def send(owner, token, kind):
        calls.append(len(owner.items))
        if len(calls) == 2:
            raise providers.HTTPStatusError(429, json.dumps({"error": {"code": agent.USAGE_LIMIT_CODE}}), 7200)
        output = call("bash", 1, command="echo once >> count") if len(calls) == 1 else say("ok")
        return {"output": [output], "usage": {}, "status": "completed"}

    def wake(seconds):
        assert seconds == 7200 and subs.cooldowns.read(key) == clock[0] + seconds
        clock[0] += seconds

    monkeypatch.setattr(a.provider, "send", send)
    monkeypatch.setattr(a.quota_wake, "wait", wake)
    assert a.submit("run once") == ("replied", "ok")
    assert len(calls) == 3 and calls[1] == calls[2]
    assert (tmp_path / "count").read_text() == "once\n"
    assert subs.cooldowns.read(key) is None


def test_credits_command_wakes_only_the_current_session(tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from freehand import ui
    a = routed(tmp_path, monkeypatch, "neon")
    paused = threading.Event()
    a.observer = lambda kind, data: paused.set() if data.get("layer") == "subscription" else None
    monkeypatch.setattr(subs, "_run", lambda *args, **kwargs: quota(0))
    monkeypatch.setattr(providers, "api_key", lambda name: object())
    monkeypatch.setattr(providers, "_post", lambda *args: {
        "choices": [{"finish_reason": "stop", "message": {"content": "paid"}}]})
    app = ui.Interactive(a.h, tmp_path)
    app.agent = a
    app.busy = True
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(a.submit, "hello")
            try:
                assert paused.wait(3)
                app.handle("/credits on")
                assert pending.result(timeout=3) == ("replied", "paid")
            finally:
                a.cancel()
        assert json.loads((a.h / "config.json").read_text())["openrouter_credits"] is True
        assert not session.new_config(tmp_path, interactive=True).get("openrouter_credits")
        app.handle("/credits off")
        assert json.loads((a.h / "config.json").read_text())["openrouter_credits"] is False
    finally:
        app.release()


def test_cancel_pending_reset_never_bills(tmp_path, monkeypatch):
    a = routed(tmp_path, monkeypatch, "neon")
    monkeypatch.setattr(subs, "_run", lambda *args, **kwargs: quota(0))
    monkeypatch.setattr(a, "call_model", lambda: pytest.fail("paid request"))
    a.observer = lambda kind, data: a.cancel() if data.get("layer") == "subscription" else None
    with pytest.raises(agent.Cancelled):
        a.submit("cancel")
    assert "quota_resume_at" not in a.meta


def test_neon_paid_fallback_expires_at_first_reset(tmp_path, monkeypatch):
    homes = [str(tmp_path / str(i)) for i in range(4)]
    for i in range(4):
        (tmp_path / str(i)).mkdir()
    a = routed(tmp_path, monkeypatch, "neon", agy_homes=homes, openrouter_credits=True)
    clock = [int(subs.time.time())]
    monkeypatch.setattr(subs.time, "time", lambda: clock[0])
    monkeypatch.setattr(subs, "login_status", lambda h: (True, subs.cooldowns.account_key("neon", h)))
    probes, paid = [], []
    reset = {h: clock[0] + dt for h, dt in zip(homes, [4000, 2000, 3000, 1000])}

    def run(owner, args, message=None, *, home):
        if message is None:
            probes.append(home)
            return weekly(int(clock[0] >= reset[home]), reset[home])
        assert home == homes[3] and "paid reply" in message
        return {"response": "back on plan"}

    def post(*args):
        paid.append(clock[0])
        return {"choices": [{"finish_reason": "stop", "message": {"content": "paid reply"}}]}

    monkeypatch.setattr(subs, "_run", run)
    monkeypatch.setattr(providers, "api_key", lambda name: object())
    monkeypatch.setattr(providers, "_post", post)
    assert a.submit("one") == ("replied", "paid reply")
    assert probes == homes
    clock[0] += 999
    a = agent.Agent(a.h)
    a.start()
    assert a.submit("two") == ("replied", "paid reply")
    assert probes == homes
    clock[0] += 1
    assert a.submit("three") == ("replied", "back on plan")
    assert probes == homes + [homes[3]] and len(paid) == 2


def test_same_sign_in_does_not_create_another_quota(tmp_path, monkeypatch):
    homes = [str(tmp_path), str(tmp_path.parent)]
    a = routed(tmp_path, monkeypatch, "neon", agy_homes=homes)
    monkeypatch.setattr(subs, "login_status", lambda h: (True, subs.cooldowns.account_key("neon", "one")))
    probes = []

    def run(owner, args, *, home):
        probes.append(home)
        return quota(0)

    monkeypatch.setattr(subs, "_run", run)
    assert subs.select_profile(a)[0] is None
    assert probes == homes[:1]


def test_credits_do_not_follow_a_fork_or_trigger_background_billing(tmp_path, monkeypatch):
    from freehand.suggestions import Suggestions

    a = routed(tmp_path, monkeypatch, "neon", openrouter_credits=True)
    (a.h / "session.json").write_text(json.dumps({"cwd": str(tmp_path)}))
    a.journal("user", text="title")
    a.journal("assistant", text="answer")
    monkeypatch.setattr(agent.Agent, "call_model", lambda self: pytest.fail("background request"))
    assert session.auto_title(a.h) is None
    s = Suggestions(a.h / "suggestions.json", lambda result: None)
    assert s.request("turn", a.cfg, [])["status"] == "empty"
    assert json.loads((session.fork(a.h, items=[]) / "config.json").read_text()).get("openrouter_credits") is None


def test_credits_flag_is_session_only(tmp_path, monkeypatch):
    from freehand import cli
    runs = []
    monkeypatch.setattr(cli, "run_interactive", lambda cwd, args, overrides: runs.append(overrides) or 0)
    assert cli.main(["--credits", "on", "hello"]) == 0
    assert cli.main(["--credits", "off"]) == 0
    assert cli.main([]) == 0
    assert runs == [{"openrouter_credits": True}, {"openrouter_credits": False}, {}]
