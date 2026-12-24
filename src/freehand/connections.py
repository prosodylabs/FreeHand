"""Named, human-managed model connections. Flat settings remain the active connection for CLI compatibility."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import re
from typing import Any
import uuid
import urllib.error

from freehand import session
from freehand.runtime import auth, providers, subscriptions
from freehand.workbench import WorkbenchError, endpoint, require, validate_advanced


def config_of(settings: dict) -> dict:
    return {k: deepcopy(settings[k]) for k in session.CONNECTION_SETTINGS if k in settings}


def label(config: dict) -> str:
    if config.get("provider") == providers.COPILOT:
        return "GitHub Copilot"
    if config.get("gateway"):
        return "Gateway"
    name, base, env = identity(config)[:3]
    found = session.service_of(name, base)
    if found and env == identity(session.SERVICES[found])[2]:
        return session.SERVICES[found]["label"]
    return "Current connection"


def identity(config: dict) -> tuple:
    name = config.get("provider") or providers.RESPONSES
    prov = providers.get(name)
    base = str(config.get("api_base") or prov.api_base).rstrip("/")
    mode = config.get("auth") or "auto"
    if mode == "auto" and (name != providers.RESPONSES or base != prov.api_base.rstrip("/")):
        mode = "api_key"
    return (name, base, providers.key_env(config, prov) or "", mode,
            config.get("gateway"), config.get("subscription_route"))


def materialize(settings: dict) -> dict:
    """Migration happens only on an explicit write; merely opening Settings changes no files."""
    data = deepcopy(settings)
    profiles = data.setdefault("connections", {})
    require(isinstance(profiles, dict) and len(profiles) <= 100, "Invalid connection profiles.")
    require(all(isinstance(cid, str) and isinstance(p, dict) and isinstance(p.get("name"), str)
                and isinstance(p.get("config"), dict) for cid, p in profiles.items()),
            "Each saved connection needs an ID, a name and a configuration object.")
    cid = data.get("active_connection")
    if not cid or cid not in profiles:
        require(len(profiles) < 100, "Choose an active connection in config.json before adding another.")
        cid = "current" if "current" not in profiles else uuid.uuid4().hex[:12]
        profiles[cid] = {"name": label(config_of(data)), "config": config_of(data)}
        data["active_connection"] = cid
    session.sync_connection(data)
    return data


def activate(data: dict, cid: str) -> None:
    require(cid in data["connections"], "Connection not found.", 404)
    # Only the outgoing active connection's profile is brought in step with the flat settings; the incoming one
    # already was (materialize), and copying the flat settings over it would drop a model mutate just wrote.
    if cid != data.get("active_connection"):
        session.sync_connection(data)
    for key in session.CONNECTION_SETTINGS:
        data.pop(key, None)
    data.update(deepcopy(data["connections"][cid]["config"]))
    data.setdefault("provider", providers.RESPONSES)
    data["active_connection"] = cid


def switch_provider(settings: dict, name: str, extra: dict) -> tuple[dict, list[str]]:
    data = materialize(settings)
    config = {"provider": name, **{k: v for k, v in extra.items() if v is not None}}
    changed = identity(config) != identity(config_of(data))
    dropped = [k for k in session.PROVIDER_SETTINGS if k in data and k not in extra] if changed else []
    found = next((cid for cid, p in data["connections"].items()
                  if identity(p["config"]) == identity(config)), None)
    if found:
        activate(data, found)
    else:
        cid = uuid.uuid4().hex[:12]
        data["connections"][cid] = {"name": label(config), "config": config}
        activate(data, cid)
    return data, dropped


def credential(config: dict) -> dict:
    if subscriptions.route(config) == "neon":
        # agy checks its own sign-in at launch. A paid fallback key is not a prerequisite.
        return {"source": "sign-in", "variable": "", "ready": True, "saved": False}
    prov = providers.get(config.get("provider") or providers.RESPONSES)
    if prov.name == providers.COPILOT:
        from freehand.runtime import copilot
        return {"source": "sign-in" if copilot.ready() else "", "variable": "COPILOT_GITHUB_TOKEN",
                "ready": copilot.ready(), "saved": False}
    mode = config.get("auth") or "auto"
    if mode == "google":                                    # Vertex AI: the Google Cloud sign-in, never a saved key
        ready = auth.google_problem() is None
        return {"source": "sign-in" if ready else "", "variable": "", "ready": ready, "saved": False}
    env = (config.get("gateway") or {}).get("api_key_env") or providers.key_env(config, prov) or ""
    source = ""
    if mode == "none":
        source = "none"
    else:
        from freehand.runtime.agent import plan_signs
        if plan_signs(config):
            source = "sign-in" if auth.Store().has_login() else ""
        elif os.environ.get(env):
            source = "environment"
        elif auth.Store().api_keys().get(env):
            source = "saved"
    return {"source": source, "variable": env, "ready": bool(source),
            "saved": bool(auth.Store().api_keys().get(env))}


def service_preset(name: str, spec: dict) -> dict:
    """A built-in service as the page offers it. An address that leaves places open ("{region}") comes with them,
    their patterns and the template, filled in with what is known so far; the page asks for the rest and fills the
    template itself (validate() refuses an address left open)."""
    config = {k: v for k, v in spec.items() if k not in ("label", "region", "deployment")}
    try:
        config.update(session.service_settings(name))
    except ValueError:                                  # an Azure resource: only the person knows its name
        pass
    places = {place: {"value": value, "pattern": session.PLACES[place][0].pattern, "what": session.PLACES[place][1]}
              for place, value in session.service_places(name).items()}
    return {"id": name, "name": spec["label"], "config": {**config, "auth": spec.get("auth", "api_key")},
            **({"places": places, "address": spec["api_base"]} if places else {}),
            **({"deployment": True} if spec.get("deployment") else {}),
            **({"signin": auth.google_problem() or ""} if spec.get("auth") == "google" else {})}


def overview() -> dict:
    data = materialize(session.read_settings())
    presets = [service_preset(name, spec) for name, spec in session.SERVICES.items()]
    items = [{"id": cid, "name": p["name"], "config": p["config"], "credential": credential(p["config"]),
              "default_model": session.DEFAULT_MODELS.get(p["config"].get("provider") or providers.RESPONSES),
              "models": p.get("models") if isinstance(p.get("models"), list) else None}
             for cid, p in data["connections"].items()]
    presets[:0] = [
        {"id": "custom", "name": "Custom compatible service", "config": {"provider": providers.CHAT,
         "auth": "api_key"}},
        {"id": "copilot", "name": "GitHub Copilot", "config": {"provider": providers.COPILOT, "auth": "auto"}},
        {"id": "chatgpt", "name": "ChatGPT sign-in", "config": {"provider": providers.RESPONSES,
         "auth": "chatgpt"}},
        {"id": "ollama", "name": "Ollama (local)", "config": {"provider": providers.CHAT,
         "api_base": "http://localhost:11434/v1", "auth": "none"}},
        {"id": "lmstudio", "name": "LM Studio (local)", "config": {"provider": providers.CHAT,
         "api_base": "http://localhost:1234/v1", "auth": "none"}},
    ]
    return {"active": data["active_connection"], "items": items, "presets": presets}


def validate(config: Any) -> dict:
    require(isinstance(config, dict) and set(config) <= set(session.CONNECTION_SETTINGS),
            "Unknown connection setting.")
    require(len(json.dumps(config)) <= 100_000, "Connection is too large.")
    validate_advanced(config)
    config = {k: deepcopy(v) for k, v in config.items() if v is not None}
    config.setdefault("provider", providers.RESPONSES)
    require(config.get("auth") != "none" or config["provider"] != providers.ANTHROPIC,
            "Anthropic Messages currently requires an API key; use an API-key connection.")
    if config["provider"] == providers.COPILOT:
        require(config.get("auth") in (None, "auto") and not config.get("gateway")
                and not config.get("request_extra") and not config.get("max_output_tokens")
                and (config.get("api_base") or providers.Copilot.api_base)
                .rstrip("/") == providers.Copilot.api_base, "Copilot uses the official SDK sign-in, not a custom API.")
    if config.get("auth") == "google":
        require(config["provider"] in (providers.CHAT, providers.ANTHROPIC) and not config.get("gateway"),
                "The Google Cloud sign-in is for Vertex AI's Chat Completions or Claude.")
        require(config["provider"] != providers.ANTHROPIC or providers.VERTEX.fullmatch(str(config.get("api_base"))),
                "Claude on Vertex AI is reached at https://aiplatform.googleapis.com/v1/projects/<project>/locations/"
                "<location>.")
    if config.get("auth") == "chatgpt":
        require(config["provider"] == providers.RESPONSES and not config.get("gateway")
                and (config.get("api_base") or "https://api.openai.com/v1").rstrip("/")
                == "https://api.openai.com/v1", "ChatGPT sign-in requires the official OpenAI Responses endpoint.")
    if config.get("api_base"):
        require("{" not in str(config["api_base"]), "Fill in the region, resource or project in the service's address.")
        config["api_base"] = endpoint(config["api_base"])
    if subscriptions.is_argon(config.get("model")):
        require(subscriptions.argon_route(config), subscriptions.ARGON_ERROR)
    return config


def clean_models(models: Any) -> list[str]:
    """The model list a connection saves: nonempty IDs without control characters, de-duplicated in order,
    within the same bounds as the rest of a connection. The error names the limit and the offending count."""
    require(isinstance(models, list), "models is a list of model IDs.")
    clean = []
    seen: set[str] = set()
    for name in models:
        require(isinstance(name, str), "models is a list of model IDs.")
        name = name.strip()
        if not name:
            continue
        require(len(name) <= 1000, f"Each model ID is 1-1000 characters (got {len(name)}).")
        require(not any(ord(c) < 32 or ord(c) == 127 for c in name),
                "Each model ID must be a single line without control characters.")
        if name not in seen:
            seen.add(name)
            clean.append(name)
    require(len(clean) <= 1000, f"models is a list of up to 1000 model IDs (got {len(clean)}).")
    require(len(json.dumps(clean)) <= 100_000,
            f"models is a list whose JSON is up to 100000 characters (got {len(json.dumps(clean))}).")
    return clean


def model_menu(settings: dict | None = None) -> dict[str, dict]:
    """An optional ordered menu across saved connections. Never send connection settings to the picker."""
    data = session.load_settings() if settings is None else settings
    menu, profiles = data.get("model_menu"), data.get("connections")
    if not isinstance(menu, dict) or not isinstance(profiles, dict):
        return {}
    result = {}
    for model, item in menu.items():
        if not model or not isinstance(item, dict):
            continue
        if not all(isinstance(item.get(k), str) and item[k] for k in ("connection", "label", "route")):
            continue
        cid = item["connection"]
        profile = profiles.get(cid)
        if not isinstance(profile, dict) or not isinstance(profile.get("config"), dict):
            continue
        cfg = dict(profile["config"], model=model)
        route = item["route"]
        plan = subscriptions.route(cfg)
        if subscriptions.is_argon(model):
            if (route != "openrouter" or not subscriptions.argon_route(cfg)
                    or not isinstance(profile.get("models"), list) or model not in profile["models"]):
                continue
        elif route in ("google", "openai"):
            if plan != {"google": "neon", "openai": "astra"}[route]:
                continue
        elif plan or not isinstance(profile.get("models"), list) or model not in profile["models"]:
            continue
        elif route == "openrouter":
            if (str(cfg.get("api_base") or "").rstrip("/") != subscriptions.OPENROUTER
                    or cfg.get("provider") != providers.CHAT):
                continue
        elif route in ("local", "kaya") and str(cfg.get("api_base") or "").rstrip("/") == subscriptions.OPENROUTER:
            continue
        result[model] = {"connection": cid, "label": item["label"], "route": route, "subscription": bool(plan)}
    return result


def model_info(agent: Any, settings: dict | None = None) -> dict[str, Any]:
    """Secret-free description of the session's active model route and configured menu choices."""
    data = session.load_settings() if settings is None else settings
    menu = model_menu(data)
    cfg = agent.cfg
    model = str(cfg.get("model") or "")
    plan = subscriptions.route(cfg)
    item = menu.get(model)
    if item:
        route = item["route"]
    elif plan in ("neon", "astra"):
        route = {"neon": "google", "astra": "openai"}[plan]
    elif str(cfg.get("api_base") or "").rstrip("/") == subscriptions.OPENROUTER:
        route = "openrouter"
    else:
        route = "custom"
    paid_fallback = bool(cfg.get("openrouter_credits") or (cfg.get("max_fallback_usd") or 0) > 0)
    profiles = data.get("connections") if isinstance(data.get("connections"), dict) else {}
    available = []
    for name, entry in menu.items():
        profile = profiles.get(entry["connection"])
        entry_cfg = dict(profile["config"], model=name) if isinstance(profile, dict) and isinstance(profile.get("config"), dict) else dict(cfg, model=name)
        available.append({
            "model": name,
            "label": entry["label"],
            "route": entry["route"],
            "connection": entry["connection"],
            "subscription": bool(entry["subscription"]),
            "paid_fallback": entry["route"] == "openrouter",
            "efforts": list(session.model_efforts(entry_cfg, name)),
        })
    return {
        "model": model,
        "route": route,
        "provider": cfg.get("provider"),
        "connection_id": cfg.get("connection_id"),
        "reasoning_effort": cfg.get("reasoning_effort"),
        "efforts": list(session.model_efforts(cfg)),
        "subscription": bool(plan),
        "paid_fallback": paid_fallback,
        "available_models": available,
    }


def apply_model(agent: Any, model: str, *, effort: str | None = None,
                persist_default: bool = False, allow_paid_fallback: bool = False) -> dict[str, Any]:
    """Deterministically switch a session's model/route with zero LLM tokens."""
    with agent._session_lock(), session._settings_lock():
        agent.sync()
        data = materialize(session.read_settings())
        choice = model_menu(data).get(model)
        require(choice, "That model is no longer in the menu. Open the picker again.")
        if choice["route"] == "openrouter" and not allow_paid_fallback:
            raise WorkbenchError("Paid fallback route is disallowed.")
        activate(data, choice["connection"])
        data["model"] = model
        session.sync_connection(data)
        fresh = session.new_config(Path(agent.cfg["workdir"]), interactive=True, settings=data)
        if choice["subscription"]:
            require(subscriptions.route(fresh), "The subscription connection has changed. Check its settings.")
        fresh.update(session.model_changes(fresh, model))
        if effort is not None:
            offered = session.model_efforts(fresh)
            require(offered and effort in offered, f"Unsupported reasoning effort for {model}.")
            fresh["reasoning_effort"] = effort
        if not allow_paid_fallback:
            fresh["openrouter_credits"] = False
            fresh["max_fallback_usd"] = 0
        path = agent.h / "config.json"
        disk = json.loads(path.read_text(encoding="utf-8"))
        keys = (*session.CONNECTION_SETTINGS, "accounts", "model_defaults", "connection_id",
                "reasoning_effort", "context_window", "openrouter_credits", "max_fallback_usd")
        if subscriptions.route(fresh) != "neon":
            agent.close_neon()
        if agent.provider.name != fresh["provider"]:
            agent.switch_api(model, fresh["provider"])
        for target in (disk, agent.cfg):
            for key in keys:
                target.pop(key, None)
                if key in fresh:
                    target[key] = fresh[key]
        if isinstance(agent.meta, dict) and agent.meta.get("quota_resume_at"):
            agent.meta.pop("quota_resume_at", None)
            agent.meta.pop("quota_plan", None)
            agent.meta.pop("quota_reason", None)
        session._atomic_write_json(path, disk)
        if persist_default:
            session.write_settings(data)
        return model_info(agent, data)


def choose_model(agent: Any, model: str) -> None:
    """Use the saved route in this session and as the default. Keep session-only settings such as credits."""
    with agent._session_lock(), session._settings_lock():
        agent.sync()
        data = materialize(session.read_settings())
        choice = model_menu(data).get(model)
        require(choice, "That model is no longer in the menu. Open the picker again.")
        activate(data, choice["connection"])
        data["model"] = model
        session.sync_connection(data)
        fresh = session.new_config(Path(agent.cfg["workdir"]), interactive=True, settings=data)
        if choice["subscription"]:
            require(subscriptions.route(fresh), "The subscription connection has changed. Check its settings.")
        path = agent.h / "config.json"
        disk = json.loads(path.read_text(encoding="utf-8"))
        keys = (*session.CONNECTION_SETTINGS, "accounts", "model_defaults", "connection_id")
        if subscriptions.route(fresh) != "neon":
            agent.close_neon()
        if agent.provider.name != fresh["provider"]:
            agent.switch_api(model, fresh["provider"])
        for target in (disk, agent.cfg):
            for key in keys:
                target.pop(key, None)
                if key in fresh:
                    target[key] = fresh[key]
        session._atomic_write_json(path, disk)
        session.write_settings(data)


def saved_models(cfg: dict) -> list[str] | None:
    """The model list saved for the connection a config names, when the profile still describes the same
    service: an old session whose profile's endpoint was edited keeps discovering, as does a config without
    a connection or with a gateway that changed."""
    profiles = session.load_settings().get("connections")
    profile = profiles.get(cfg.get("connection_id")) if isinstance(profiles, dict) else None
    models = profile.get("models") if isinstance(profile, dict) else None
    if not isinstance(models, list) or not models or not all(isinstance(m, str) and m for m in models):
        return None
    config = profile.get("config") if isinstance(profile, dict) else None
    if not isinstance(config, dict):
        return None
    if cfg.get("gateway") != config.get("gateway"):
        return None
    if not cfg.get("gateway") and identity(cfg) != identity(config):
        return None
    return list(models)


def mutate(request: dict) -> dict:
    operation = request.get("operation", "save")
    require(operation in ("save", "activate", "delete", "models"), "Unknown connection operation.")
    for flag in ("default", "remove_key", "confirm"):
        require(flag not in request or type(request[flag]) is bool, f"{flag} must be true or false.")
    cid = request.get("id")
    require(cid is None or isinstance(cid, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", cid),
            "Invalid connection ID.")
    config = validate(request.get("config")) if operation == "save" else None
    if operation == "save":
        name = request.get("name")
        require(isinstance(name, str) and 0 < len(name.strip()) <= 80, "Name the connection (1–80 characters).")
        key = request.get("key")
        require(key is None or isinstance(key, str) and 0 < len(key.strip()) <= 20000, "Invalid API key.")
        require(not (key or request.get("remove_key")) or config["provider"] != providers.COPILOT,
                "Use GitHub Copilot sign-in instead of saving an API key.")
        require(not (key and request.get("remove_key")), "Choose either replacing or removing the key.")
    models = clean_models(request.get("models")) if operation == "models" else None
    if operation == "models":
        require(cid is not None, "Choose a connection.")
    check_required = False
    with session._settings_lock():
        data = materialize(session.read_settings())
        profiles = data["connections"]
        if cid:
            require(cid in profiles, "Connection not found.", 404)
        if operation == "save":
            if cid == data["active_connection"] or request.get("default") is True:
                require(config.get("model") or session.DEFAULT_MODELS.get(config["provider"]),
                        "Choose a default model before using this connection for new conversations.")
            require(cid or len(profiles) < 100, "At most 100 connections may be saved.")
            cid = cid or uuid.uuid4().hex[:12]
            # Custom connections get isolated credentials unless the person explicitly shares a variable (and those
            # signed by a sign-in, Copilot's or Google's, take none).
            if (not config.get("api_key_env") and not config.get("gateway") and cid != "current"
                    and config["provider"] != providers.COPILOT and config.get("auth") != "google"):
                config["api_key_env"] = f"FREEHAND_CONNECTION_{cid.upper()}_API_KEY"
            previous = profiles.get(cid)
            check_required = (previous is None or identity(previous["config"]) != identity(config)
                              or bool(key) or request.get("remove_key", False))
            if key or request.get("remove_key"):
                env = (config.get("gateway") or {}).get("api_key_env")
                env = env or providers.key_env(config, providers.get(config["provider"]))
                # never under the provider's own name for another address: that would replace the provider's key
                require(env, "Name the environment variable that holds the key for this address.")
                auth.Store().set_api_key(env, key.strip() if key else None)
            if cid == data["active_connection"]:
                for setting in session.CONNECTION_SETTINGS:
                    data.pop(setting, None)
                data.update(deepcopy(config))
            profile = {"name": name.strip(), "config": config}
            # a rename or model save keeps a saved list; any other hand-edited value is dropped here
            if previous and isinstance(previous.get("models"), list) and previous["models"]:
                profile["models"] = list(previous["models"])
            profiles[cid] = profile
            if request.get("default") is True:
                activate(data, cid)
        elif operation == "activate":
            require(cid is not None, "Choose a connection.")
            config = profiles[cid]["config"]
            if request.get("model") is not None:
                # A pick from the grouped picker for a connection without a default model: only the model is
                # set on the stored profile, never a config snapshot from the client (edits made elsewhere survive).
                require(isinstance(request["model"], str) and 0 < len(request["model"].strip()) <= 200,
                        "Choose a model (1–200 characters).")
                if request.get("from_menu"):
                    choice = model_menu(data).get(request["model"])
                    require(choice and choice["connection"] == cid, "Model menu changed. Open the picker again.")
                config = deepcopy(config)
                config["model"] = request["model"].strip()
                profiles[cid]["config"] = config
            require(config.get("model") or session.DEFAULT_MODELS.get(config.get("provider") or providers.RESPONSES),
                    "Choose a default model before using this connection for new conversations.")
            activate(data, cid)
        elif operation == "models":
            # Saving none removes the key: with a list and without one are the only two states.
            if models:
                profiles[cid]["models"] = models
            else:
                profiles[cid].pop("models", None)
        else:
            require(cid is not None and cid != data["active_connection"],
                    "Choose another default connection before deleting this one.", 409)
            require(request.get("confirm") is True, "Confirm connection removal.")
            del profiles[cid]
        # Removing a connection never removes a shared key or changes existing sessions.
        try:
            session.write_settings(data)
        except OSError:
            require(False, "Could not save the connection. A submitted credential change may already be saved; "
                    "check disk permissions and try again.", 500)
    return {"id": cid, "ok": True, "check_required": check_required}


def picker_config(cid: str | None, cwd: Path) -> dict:
    """The config a new session would get were *cid* active: the models route answers what a saved connection's
    picker shows without activating it. The active connection's gateway and overrides must not leak into it."""
    data = materialize(session.read_settings())
    require(isinstance(cid, str) and cid in data["connections"], "Connection not found.", 404)
    config = data["connections"][cid]["config"]
    cfg = session.new_config(cwd, interactive=True, overrides={"provider": config.get("provider")
                                                              or providers.RESPONSES})
    # Do not let the active connection's gateway or model overrides leak into the selected connection.
    for key in (*session.CONNECTION_SETTINGS, "accounts", "model_defaults", "connection_id"):
        cfg.pop(key, None)
    prov = providers.get(config.get("provider") or providers.RESPONSES)
    cfg.update(provider=prov.name, api_base=prov.api_base, api_key_env=None, auth="auto", gateway=None)
    cfg.update(config)
    cfg["api_key_env"] = providers.key_env(cfg, prov)       # the provider's own key only at the provider's own address
    # A profile without an explicit model runs the provider's default (new_config sets it); current answers it.
    cfg.setdefault("model", session.DEFAULT_MODELS.get(prov.name))
    gw = config.get("gateway")
    if gw:
        cfg.update(session.gateway_route(str(config.get("model") or session.DEFAULT_MODEL), gw))
    cfg["connection_id"] = cid
    return cfg


def models(request: dict, cwd: Path) -> dict:
    from freehand import ui
    cfg = picker_config(request.get("id"), cwd)
    try:
        names = ui.list_models(cfg)
        cache = session.models_cache().get("models") or {}
        return {"models": names, "current": cfg.get("model"),
                "metadata": {name: session.model_metadata(name, cache=cache) for name in names}}
    except Exception as exc:
        code, message = discovery_error(exc)
        raise WorkbenchError(message, 502, code="discovery_" + code) from None


class DiscoveryGuidance(LookupError):
    """Freehand's own model-discovery advice, rather than an untrusted service error."""


def discovery_error(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, DiscoveryGuidance):
        return "credentials", str(exc)
    # Only known categories and numeric status codes leave the server: third-party text can contain credentials.
    status = exc.code if isinstance(exc, urllib.error.HTTPError) else getattr(exc, "status_code", None)
    if type(status) is int:
        if status == 401:
            return "unauthorized", "Authentication failed (HTTP 401). Check the API key or sign in again."
        if status == 403:
            return "forbidden", "Access denied (HTTP 403). Check this credential's permissions."
        if status in (404, 405):
            return "unsupported", (f"Model list endpoint not found or unsupported (HTTP {status}). "
                                   "Check the address; a model ID can still be entered manually.")
        if status in (408, 504):
            return "timeout", "Connection check timed out. Try again later."
        return "http", f"The service could not list models (HTTP {status}). Try again later."
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(reason, TimeoutError) or type(reason).__name__ == "APITimeoutError":
        return "timeout", "Connection check timed out. Try again later."
    if isinstance(exc, (auth.NeedLogin, LookupError)):
        return "credentials", "Credentials are unavailable. Check the key variable or sign in again."
    if isinstance(exc, auth.AuthError):
        return "signin", "Could not refresh the sign-in. Check the network or sign in again."
    if isinstance(exc, (urllib.error.URLError, ConnectionError, OSError)) or type(exc).__name__ == "APIConnectionError":
        return "network", "Could not reach the service. Check the address, network and TLS certificates."
    return "unknown", ("Could not load models. This service may not support model discovery; "
                       "a model ID can still be entered manually.")
