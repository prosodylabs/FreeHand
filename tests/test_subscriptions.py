"""Subscription routes with offline CLI and HTTP transports."""
import json

import pytest

from fakes import make_session
from freehand import session
from freehand.runtime import agent, providers, subscriptions as subs


def routed(tmp_path, monkeypatch, name, **extra):
    cfg = dict(model=subs.ASTRA, provider=providers.RESPONSES, auth="chatgpt")
    if name == "neon":
        cfg = dict(model=subs.NEON, provider=providers.CHAT, auth="api_key",
                   api_base=subs.OPENROUTER, api_key_env=subs.KEY)
    monkeypatch.setattr(session, "load_settings", lambda: dict(cfg, subscription_route=name, **extra))
    config = session.new_config(tmp_path, interactive=False)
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

    def run(owner, args, message=None, *, home):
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


@pytest.mark.parametrize("name", ["neon", "astra"])
def test_paid_turn(tmp_path, monkeypatch, name):
    a = routed(tmp_path, monkeypatch, name)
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
    assert ui.cost_text(a) == "$0.12 OpenRouter"
    assert not a._openrouter
    if name == "neon":
        monkeypatch.setattr(subs, "_run", lambda *args, **kwargs: quota(10) if len(args) == 2 else {"response": "ok"})
        assert a.submit("next") == ("replied", "ok")
    else:
        monkeypatch.setattr(a.provider, "send", lambda *args: (_ for _ in ()).throw(
            providers.HTTPStatusError(403, "denied")))
        assert a.submit("next")[0] == "error"
    assert not a._openrouter


def test_cli_protocol(tmp_path, monkeypatch):
    import os
    import sys
    if os.name != "posix":
        pytest.skip("executable fixture uses a shebang")
    a = routed(tmp_path, monkeypatch, "neon", agy_homes=[str(tmp_path)])
    exe = tmp_path / "agy"
    exe.write_text(f"""#!{sys.executable}
import json, os, sys
assert os.environ['HOME'] == {str(tmp_path)!r}
assert 'AGY_ADC_AUTH' not in os.environ
if sys.argv[1] == 'usage':
    print(json.dumps({quota(20)!r}))
else:
    assert '--disable-slash-commands' in sys.argv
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
