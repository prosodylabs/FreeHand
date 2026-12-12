"""An optional short list of models that also switches the saved connection in a running conversation."""
from __future__ import annotations

import json

import pytest

import test_web_timeline as timeline
from freehand import connections, session, ui
from freehand.runtime import subscriptions as subs

page = timeline.page
LOCAL = "inkling-2-mini"
KAYA = "qwen3.8-flash"
LABELS = ["[google] Neon", "[openai] Astra 6.3", "[local] Inkling 2 Mini", "[kaya] Qwen 3.8 Flash"]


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
    assert app.footer_parts()[0].startswith("[google->openrouter] Neon")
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
    assert app.footer_parts()[0].startswith("[openai->openrouter] Astra 6.3")
    assert "model_options" not in agent.cfg and agent.cfg["reasoning_effort"] == "xhigh"
    resumed = ui.Interactive(directory, tmp_path)
    assert resumed.footer_parts()[0] == app.footer_parts()[0]
    assert "Keep this message" in json.dumps(resumed.agent.items) and "Done" in json.dumps(resumed.agent.items)
    resumed.command("/credits off")
    assert resumed.footer_parts()[0].startswith("[openai] Astra 6.3")
    resumed.command("/model neon")
    assert resumed.footer_parts()[0].startswith("[google] Neon")
    assert "openrouter_credits" not in session.read_settings()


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
    assert page.eval(labels) == ["[google->openrouter] Neon", "[openai->openrouter] Astra 6.3", *LABELS[2:]]
    page.eval("document.querySelectorAll('#model-list button')[1].click()")
    page.wait_for("view.state.subscription_route === 'astra'")
    assert page.eval("$('model').textContent").startswith("[openai->openrouter] Astra 6.3")
    assert page.eval("view.state.model_calls") == 0
    direct = dict(session.read_settings()["connections"]["neon"]["config"], subscription_route=None)
    d = session.create(tmp_path, interactive=True, overrides=dict(direct, connection_id="neon"))
    page.eval(f"openSession({json.dumps(d.name)})")
    assert page.eval("$('model').textContent").startswith("[openrouter]")
    page.eval("runCommand('/model'); document.querySelector('#model-list button').click()")
    page.wait_for("view.state.subscription_route === 'neon'")
    assert page.eval("$('model').textContent").startswith("[google] Neon")
