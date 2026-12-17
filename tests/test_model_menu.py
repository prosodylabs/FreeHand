"""An optional short list of models that also switches the saved connection in a running conversation."""
from __future__ import annotations

import json

import pytest

import test_web_timeline as timeline
from freehand import cli, connections, control, server, session, ui
from freehand.runtime import subscriptions as subs

page = timeline.page
LOCAL = "inkling-2-mini"
KAYA = "qwen3.8-flash"
LABELS = ["[google] Neon", "[openai] Astra 6.3", "[local] Inkling 2 Mini", "[kaya] Qwen 3.8 Flash"]


@pytest.fixture(autouse=True)
def offline_profiles(monkeypatch):
    # The browser's quota ring must not start the installed agy with the fixture's relative homes.
    monkeypatch.setattr("freehand.limits.find_agy", lambda: None)


def setup_menu():
    astra = {"provider": "openai-responses", "model": subs.ASTRA, "auth": "chatgpt",
             "subscription_route": "astra", "reasoning_effort": "xhigh"}
    neon = {"provider": "openai-chat", "model": subs.NEON, "auth": "api_key", "api_base": subs.OPENROUTER,
            "api_key_env": subs.KEY, "subscription_route": "neon", "agy_homes": ["one", "two", "three", "four"]}
    gateway = {"provider": "openai-chat", "model": LOCAL, "auth": "none", "api_base": "http://localhost:8010/v1",
               "model_options": {LOCAL: {"context_window": 262144}, KAYA: {"context_window": 131072}}}
    profiles = {"astra": {"name": "Astra", "config": astra}, "neon": {"name": "Neon", "config": neon},
                "gateway": {"name": "Athena", "config": gateway, "models": [LOCAL, KAYA, "other"]}}
    menu = {subs.NEON: {"connection": "neon", "route": "google", "label": "Neon"},
            subs.ASTRA: {"connection": "astra", "route": "openai", "label": "Astra 6.3"},
            LOCAL: {"connection": "gateway", "route": "local", "label": "Inkling 2 Mini"},
            KAYA: {"connection": "gateway", "route": "kaya", "label": "Qwen 3.8 Flash"}}
    session.write_settings({**session.read_settings(), **astra, "active_connection": "astra",
                            "connections": profiles, "model_menu": menu})


def test_terminal_menu_changes_connection_and_preserves_session(tmp_path, monkeypatch):
    setup_menu()
    directory = session.create(tmp_path, interactive=True)
    app = ui.Interactive(directory, tmp_path, overrides={"model": "old", "auth": "auto"})
    agent = app.agent
    agent.items = [agent.provider.user([{"type": "input_text", "text": "Keep this message"}]),
                   {"type": "reasoning", "summary": []},
                   {"role": "assistant", "type": "message", "content": [{"type": "output_text", "text": "Done"}]}]
    agent.save_transcript()
    agent.save_meta()
    assert app.models() == [subs.NEON, subs.ASTRA, LOCAL, KAYA]

    def select(title, rows, **kwargs):
        assert [label for label, _ in rows] == LABELS
        assert kwargs["initial"] == 1 and rows[1][1] == "current"
        return 0

    monkeypatch.setattr(app, "select", select)
    app.command("/model")
    assert subs.route(agent.cfg) == "neon" and len(agent.cfg["agy_homes"]) == 4
    assert agent.provider.name == "openai-chat" and app.footer_parts()[0].startswith("[google] Neon")
    assert [i["content"] for i in agent.items] == ["Keep this message", "Done"]
    assert app.overrides == {}
    app.command("/credits on")
    assert "paid OpenRouter fallback on" in ui.plan_text(agent)
    assert app.footer_parts()[0].startswith("[google] Neon")
    for query, model, window, tag in [("local", LOCAL, 262144, "[local]"), ("kaya", KAYA, 131072, "[kaya]")]:
        app.command("/model " + query)
        assert agent.cfg["model"] == model and agent.cfg["context_window"] == window
        assert app.footer_parts()[0].startswith(tag)
        assert not subs.route(agent.cfg) and "agy_homes" not in agent.cfg
        assert agent.cfg["auth"] == "none" and not agent.cfg["api_key_env"]
        fresh = session.new_config(tmp_path, interactive=True)
        assert fresh["model"] == model and fresh["connection_id"] == "gateway"
        assert "openrouter_credits" not in fresh
    app.command("/model astra")
    assert agent.provider.name == "openai-responses" and subs.route(agent.cfg) == "astra"
    assert app.footer_parts()[0].startswith("[openai] Astra 6.3")
    assert "model_options" not in agent.cfg and agent.cfg["reasoning_effort"] == "xhigh"
    resumed = ui.Interactive(directory, tmp_path)
    assert resumed.footer_parts()[0] == app.footer_parts()[0]
    assert "Keep this message" in json.dumps(resumed.agent.items) and "Done" in json.dumps(resumed.agent.items)
    resumed.command("/credits off")
    assert resumed.footer_parts()[0].startswith("[openai] Astra 6.3")
    resumed.command("/model neon")
    assert resumed.footer_parts()[0].startswith("[google] Neon")
    assert "openrouter_credits" not in session.read_settings()


def setup_carbon():
    setup_menu()
    data = session.read_settings()
    data["connections"]["neon"]["config"]["reasoning_effort"] = "xhigh"
    data["model_menu"][subs.CARBON] = {"connection": "neon", "route": "google", "label": "Carbon"}
    session.write_settings(data)
    return data


def test_carbon_shares_antigravity_profiles_but_not_neon_xhigh(tmp_path):
    setup_carbon()
    app = ui.Interactive(session.create(tmp_path, interactive=True), tmp_path)
    app.command("/model carbon")
    cfg = app.agent.cfg
    assert cfg["model"] == subs.CARBON and subs.route(cfg) == "neon" and len(cfg["agy_homes"]) == 4
    assert app.footer_parts()[0].startswith("[google] Carbon · high") and not subs.credits_enabled(cfg)
    assert session.new_config(tmp_path, interactive=True)["model"] == subs.CARBON
    app.command("/model neon")
    assert cfg["model"] == subs.NEON and cfg["reasoning_effort"] == "xhigh"
    ctl = control.Controller(session.create(tmp_path, interactive=True), tmp_path)
    ctl.configure("model", "carbon")
    state = ctl.state()
    assert state["model"] == subs.CARBON and state["service"] == "Antigravity"
    assert state["efforts"] == ["low", "medium", "high"] and state["reasoning_effort"] == "high"


def test_carbon_cli_uses_saved_subscription_for_one_session_only(tmp_path, monkeypatch):
    original = setup_carbon()
    monkeypatch.chdir(tmp_path)
    calls = []

    def run_print(task, cwd, overrides, *args, **kwargs):
        calls.append(session.new_config(cwd, interactive=False, overrides=overrides))
        return 0

    monkeypatch.setattr(cli, "run_print", run_print)
    assert cli.main(["--model", "carbon", "-p", "hi"]) == 0
    assert cli.main(["--model", subs.CARBON, "--effort", "low", "-p", "hi"]) == 0
    assert [c["reasoning_effort"] for c in calls] == ["high", "low"]
    assert all(c["model"] == subs.CARBON and subs.route(c) == "neon" and not subs.credits_enabled(c) for c in calls)
    assert session.read_settings() == original
    assert cli.main(["--model", "carbon", "--effort", "xhigh", "-p", "hi"]) == 2
    assert cli.main(["--model", "carbon", "-c", "-p", "hi"]) == 2
    original["connections"]["neon"]["config"].pop("subscription_route")
    session.write_settings(original)
    assert subs.CARBON not in connections.model_menu()
    assert cli.main(["--model", "carbon", "-p", "hi"]) == 2
    assert len(calls) == 2


def setup_argon():
    setup_menu()
    ui.auth.Store().set_api_key(subs.KEY, "sk-test-offline")
    data = session.read_settings()
    data["connections"]["openrouter"] = {
        "name": "OpenRouter",
        "config": {"provider": "openai-chat", "model": subs.ARGON, "api_base": subs.OPENROUTER,
                   "api_key_env": subs.KEY, "reasoning_effort": "xhigh",
                   "model_options": {m: {"context_window": 1048576, "max_output_tokens": 32768}
                                     for m in subs.ARGON_MODELS}},
        "models": list(subs.ARGON_MODELS),
    }
    data["model_menu"][subs.ARGON] = {
        "connection": "openrouter", "route": "openrouter", "label": "Argon (Batch)"}
    data["model_menu"][subs.ARGON_NORMAL] = {
        "connection": "openrouter", "route": "openrouter", "label": "Argon (Normal)"}
    data["model_menu"]["gemini-pro-orchestrator-argon"] = {
        "connection": "neon", "route": "google", "label": "Argon (Orchestrator)"}
    session.write_settings(data)
    return data


@pytest.mark.parametrize("name,model,label", [("argon", subs.ARGON, "Batch"),
                                              ("argon-normal", subs.ARGON_NORMAL, "Normal")])
def test_argon_picker_uses_direct_openrouter(tmp_path, name, model, label):
    setup_argon()
    app = ui.Interactive(session.create(tmp_path, interactive=True), tmp_path)
    offered = app.models()
    assert subs.ARGON in offered
    assert "gemini-pro-orchestrator-argon" not in offered
    assert subs.ARGON_NORMAL in offered
    app.command("/model " + name)
    cfg = app.agent.cfg
    assert cfg["model"] == model and subs.argon_route(cfg) and not subs.route(cfg)
    assert cfg["connection_id"] == "openrouter" and "agy_homes" not in cfg
    assert session.model_efforts(cfg) == ["low", "medium", "high"]
    assert cfg["reasoning_effort"] == "high"
    assert cfg["context_window"] == 1048576 and cfg["max_output_tokens"] == 32768
    head = app.footer_parts()[0]
    assert head.startswith(f"[openrouter] Argon ({label}) · high")
    assert "[openrouter] [openrouter]" not in head
    assert session.new_config(tmp_path, interactive=True)["model"] == model
    app.command("/model neon")
    assert cfg["model"] == subs.NEON and subs.route(cfg) == "neon"


def test_missing_normal_argon_does_not_select_batch_by_substring(tmp_path):
    data = setup_argon()
    data["connections"]["openrouter"]["models"].remove(subs.ARGON_NORMAL)
    session.write_settings(data)
    app = ui.Interactive(session.create(tmp_path, interactive=True), tmp_path)
    assert subs.ARGON_NORMAL not in app.models()
    app.command("/model argon-normal")
    assert app.agent.cfg["model"] == subs.ASTRA


def test_argon_web_selection_enforces_direct_openrouter(tmp_path):
    setup_argon()
    ctl = control.Controller(session.create(tmp_path, interactive=True), tmp_path)
    for disallowed in ("gemini-pro-orchestrator-argon", "google/gemini-4-argon:other"):
        with pytest.raises(control.ControlError, match="direct OpenRouter"):
            ctl.configure("model", disallowed)
    ctl.configure("model", "argon")
    state = ctl.state()
    assert server.Hub.current_service(session.read_settings()) == "openrouter"
    assert state["model"] == subs.ARGON and state["service"] == "OpenRouter API"
    assert state["efforts"] == ["low", "medium", "high"] and state["reasoning_effort"] == "high"
    ctl.configure("model", "argon-normal")
    assert ctl.state()["model"] == subs.ARGON_NORMAL and subs.argon_route(ctl.agent.cfg)


@pytest.mark.parametrize("model,expected", [
    ("argon", subs.ARGON), ("argon-batch", subs.ARGON), (subs.ARGON, subs.ARGON),
    ("argon-normal", subs.ARGON_NORMAL), (subs.ARGON_NORMAL, subs.ARGON_NORMAL),
])
def test_argon_cli_selects_openrouter_for_this_session_only(tmp_path, monkeypatch, model, expected):
    original = setup_argon()
    monkeypatch.chdir(tmp_path)
    calls = []

    def run_print(task, cwd, overrides, *args, **kwargs):
        calls.append(session.new_config(cwd, interactive=False, overrides=overrides))
        return 0

    monkeypatch.setattr(cli, "run_print", run_print)
    assert cli.main(["--model", model, "-p", "hi"]) == 0
    cfg, = calls
    assert cfg["model"] == expected and subs.argon_route(cfg) and not subs.route(cfg)
    assert cfg["connection_id"] == "openrouter" and cfg["reasoning_effort"] == "high"
    assert session.read_settings() == original
    assert cli.main(["--model", model, "--effort", "xhigh", "-p", "hi"]) == 2
    assert cli.main(["--model", "google/gemini-4-argon:other", "-p", "hi"]) == 2
    assert cli.main(["--model", "gemini-pro-orchestrator-argon", "-p", "hi"]) == 2
    original["connections"]["openrouter"]["models"] = []
    session.write_settings(original)
    assert cli.main(["--model", model, "-p", "hi"]) == 2
    assert len(calls) == 1


def test_invalidated_entries_cannot_route_to_a_different_provider(tmp_path):
    setup_menu()
    app = ui.Interactive(session.create(tmp_path, interactive=True), tmp_path)
    data = session.read_settings()
    data["connections"]["neon"]["config"].pop("subscription_route")
    data["connections"]["gateway"]["models"].remove(KAYA)
    session.write_settings(data)
    assert list(connections.model_menu()) == [subs.ASTRA, LOCAL]
    for stale in (subs.NEON, KAYA):
        with pytest.raises(ValueError, match="no longer in the menu"):
            connections.choose_model(app.agent, stale)
    assert subs.route(app.agent.cfg) == "astra" and data == session.read_settings()
    assert ui.menu_label({"model": subs.ASTRA, "connection_id": "direct"}, app.model_menu) == subs.ASTRA
    data["connections"]["gateway"]["config"]["api_base"] = subs.OPENROUTER
    assert list(connections.model_menu(data)) == [subs.ASTRA]
    data["connections"]["gateway"]["models"] = 7
    assert list(connections.model_menu(data)) == [subs.ASTRA]


def test_old_direct_connection_cannot_display_a_subscription_badge(tmp_path, monkeypatch):
    setup_menu()
    cfg = {**session.read_settings()["connections"]["neon"]["config"], "connection_id": "neon"}
    cfg["subscription_route"] = None
    directory = session.create(tmp_path, interactive=True, overrides=cfg)
    app = ui.Interactive(directory, tmp_path)
    assert app.footer_parts()[0].startswith("[openrouter]")
    app.command("/model neon")
    assert app.footer_parts()[0].startswith("[google]")
    assert ui.service_text(app.agent.cfg) == "Antigravity"
    monkeypatch.setattr(ui.auth.Store, "api_keys", lambda self: {subs.KEY: None})
    assert not any("(in use)" in name for name in app.credentials() if subs.KEY in name)
    app.command("/model astra")
    assert ui.service_text(app.agent.cfg, "api_key") == "ChatGPT plan"


def test_browser_carbon_pick_uses_antigravity_high(page, tmp_path):
    setup_carbon()
    session.set_trust(tmp_path, True)
    page.eval("loadOverview()")
    page.eval("runCommand('/model carbon'); document.querySelector('#model-list button').click()")
    page.wait_for(f"view.overview.model === {json.dumps(subs.CARBON)}")
    assert page.eval("$('model').textContent").startswith("[google] Carbon")
    assert page.eval("$('model').querySelector('.effort')?.textContent") == "High"
    assert subs.route(session.new_config(tmp_path, interactive=True)) == "neon"


@pytest.mark.parametrize("variant,model", [("Batch", subs.ARGON), ("Normal", subs.ARGON_NORMAL)])
def test_browser_argon_pick_displays_openrouter_without_double_prefix(page, tmp_path, variant, model):
    setup_argon()
    session.set_trust(tmp_path, True)
    page.eval("loadOverview()")
    page.eval(f"runCommand('/model {variant}')")
    label = page.eval("document.querySelector('#model-list button .name').textContent")
    assert label == f"[openrouter] Argon ({variant})"
    page.eval("document.querySelector('#model-list button').click()")
    page.wait_for(f"view.overview.model === {json.dumps(model)}")
    text = page.eval("$('model').textContent")
    assert text.startswith(label)
    assert not text.startswith("[openrouter] [openrouter]")
    assert page.eval("$('model').querySelector('.effort')?.textContent") == "High"


def test_browser_short_menu_routes_new_and_existing_sessions(page, tmp_path):
    setup_menu()
    session.set_trust(tmp_path, True)
    page.eval("loadOverview()")
    page.eval("runCommand('/model')")
    labels = "[...document.querySelectorAll('#model-list button .name')].map(b => b.textContent)"
    assert page.eval(labels) == LABELS
    page.eval("document.querySelectorAll('#model-list button')[2].click()")
    page.wait_for("view.overview.connection === 'gateway'")
    assert page.eval("$('model').textContent").startswith("[local] Inkling")
    d = session.create(tmp_path, interactive=True)
    page.eval(f"openSession({json.dumps(d.name)})")
    page.eval("runCommand('/model kaya')")
    assert page.eval(labels) == LABELS[3:]
    page.eval("document.querySelector('#model-list button').click()")
    page.wait_for("view.state.context_window === 131072")
    page.eval("runCommand('/model'); document.querySelector('#model-list button').click()")
    page.wait_for("view.state.subscription_route === 'neon'")
    assert page.eval("$('model').textContent").startswith("[google] Neon")
    page.eval("runCommand('/credits on')")
    page.wait_for("view.state.openrouter_credits === true")
    page.eval("runCommand('/model')")
    assert page.eval(labels) == LABELS
    page.eval("document.querySelectorAll('#model-list button')[1].click()")
    page.wait_for("view.state.subscription_route === 'astra'")
    assert page.eval("$('model').textContent").startswith("[openai] Astra 6.3")
    assert page.eval("view.state.model_calls") == 0
    direct = dict(session.read_settings()["connections"]["neon"]["config"], subscription_route=None)
    d = session.create(tmp_path, interactive=True, overrides=dict(direct, connection_id="neon"))
    page.eval(f"openSession({json.dumps(d.name)})")
    assert page.eval("$('model').textContent").startswith("[openrouter]")
    page.eval("runCommand('/model'); document.querySelector('#model-list button').click()")
    page.wait_for("view.state.subscription_route === 'neon'")
    assert page.eval("$('model').textContent").startswith("[google] Neon")


def test_live_route_and_cumulative_spend_are_separate(tmp_path):
    setup_menu()
    data = session.read_settings()
    data["agy_profile_names"] = {"three": "Third plan"}
    session.write_settings(data)
    app = ui.Interactive(session.create(tmp_path, interactive=True), tmp_path)
    app.command("/model neon")
    a = app.agent
    a.meta["fallback_usd"] = a.meta["cost_usd"] = 11.45
    a.agy_home = "three"
    a.agy_balances["one"] = ("exhausted", None)
    head, _, tail = app.footer_parts()
    assert "[google] Neon" in head and "Third plan (3/4)" in head and not tail
    assert app.renderer.server == "Antigravity"
    assert ui.profile_rows(a)[2] == "3  Third plan · active"
    assert "exhausted" in ui.profile_rows(a)[0]
    app.command("/credits on")
    assert "[google]" in app.footer_parts()[0]
    a.agy_home = None
    assert a.wait_or_fallback("Gemini", None)
    a.account({"usage": {"cost_usd": 0.14}})
    head, _, tail = app.footer_parts()
    assert head.startswith("[openrouter] Neon") and "$0.14 this turn" in head and not tail
    assert ui.cost_text(a) == "$11.59 OpenRouter total"
    assert app.renderer.server == "OpenRouter"


def test_browser_live_profile_tools_and_paid_route(page, tmp_path):
    setup_menu()
    session.set_trust(tmp_path, True)
    d = session.create(tmp_path, interactive=True)
    page.eval("loadOverview()")
    page.eval(f"openSession({json.dumps(d.name)})")
    page.wait_for("view.state?.subscription_route === 'astra'")
    page.eval("""show({type:'route', state:{...view.state, model:'google/gemini-4-neon', connection:'neon',
      busy:true, subscription_route:'neon', service:'Antigravity', openrouter_credits:true,
      route_detail:'Third plan (3/4) · subscription', profiles:['3  Third plan · active'],
      account:'Antigravity',cost:'$11.45 OpenRouter total'}})""")
    label = page.eval("$('model').textContent")
    assert "Third plan" in label and "OpenRouter" not in label
    page.set_viewport(390, 760)
    assert page.eval("document.documentElement.scrollWidth <= innerWidth")
    assert page.eval("$('model').getBoundingClientRect().right <= innerWidth")
    page.eval("""show({type:'agy_tool',id:'a',first:true,status:'in_progress',title:'Read file',paths:[],output:''});
      show({type:'agy_tool',id:'b',first:true,status:'completed',title:'Edit file',paths:['new.py'],output:''});
      show({type:'agy_tool',id:'a',first:false,status:'completed',title:'Read file',paths:[],output:'<b>ok</b>'})""")
    assert page.eval("log.querySelectorAll('.step[data-kind=tool]').length") == 2
    assert page.eval("log.querySelector('.tool-output').textContent") == "<b>ok</b>"
    assert page.eval("log.textContent.includes('new.py') && !log.querySelector('.tool-output b')")
    page.eval("runCommand('/status')")
    page.wait_for("document.querySelector('.route-status')?.textContent.includes('Third plan · active')")
    assert "OpenRouter total" in page.eval("document.querySelector('.route-status').textContent")
    assert page.eval("document.querySelector('.route-status').getBoundingClientRect().left >= 0")
    page.eval("document.querySelector('.route-status button').click()")
    page.eval("show({type:'route',state:{...view.state,paid_turn:true,route_detail:'$0.14 this turn'}})")
    assert page.eval("$('model').textContent").startswith("[openrouter] Neon")
    assert "$0.14 this turn" in page.eval("$('model').textContent")
    page.eval("show({type:'turn_end',status:'replied',summary:''})")
