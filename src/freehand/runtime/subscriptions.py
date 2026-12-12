"""Opt-in subscription routes. A paid fallback lasts one user turn, not the session."""
from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Iterator

try:
    from . import compaction, cooldowns, neon_acp, progress, providers, shellenv
except ImportError:  # standalone runtime
    import compaction
    import cooldowns
    import neon_acp
    import progress
    import providers
    import shellenv

OPENROUTER = "https://openrouter.ai/api/v1"
KEY = "OPENROUTER_API_KEY"
ASTRA = "gpt-6.3-astra"
NEON = "google/gemini-4-neon"
VALID_AGY_MODES = ("auto", "accept-edits", "plan", "default")

# Cache verified useG1Credits=false checks keyed by (home, settings.json mtime_ns) when settings.json exists.
_credits_cache: dict[tuple[str, int], bool] = {}
_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def route(cfg: dict) -> str:
    """Only the exact, explicitly configured pair may cross a billing boundary."""
    if cfg.get("gateway") or cfg.get("accounts"):
        return ""
    base = str(cfg.get("api_base") or "").rstrip("/")
    if (cfg.get("subscription_route") == "astra" and cfg.get("model") == ASTRA
            and cfg.get("provider") == providers.RESPONSES and cfg.get("auth") == "chatgpt"
            and (not base or base == providers.Responses.api_base)):
        return "astra"
    if (cfg.get("subscription_route") == "neon" and cfg.get("model") == NEON
            and cfg.get("provider") == providers.CHAT and cfg.get("auth") == "api_key"
            and base == OPENROUTER and cfg.get("api_key_env") == KEY):
        return "neon"
    return ""


def astra_request(agent: Any, token: str) -> dict:
    """Keep the session in native Responses format, including on a mid-tool-loop handoff.

    Only the outbound view is converted. Neither encrypted reasoning nor plan-specific
    request parameters belong at OpenRouter. Share cancellation, tracing and the tool list.
    """
    view = compaction.SummaryRequest(agent)
    view.cfg.update(provider=providers.CHAT, api_base=OPENROUTER, api_key_env=KEY, auth="api_key",
                    model="openai/" + ASTRA, request_extra=None, service_tier=None)
    view.prompt, view.tools = agent.prompt, agent.tools
    view.items = providers.responses_to_chat(agent.items)
    reply = providers.Chat().send(view, token, "api_key")
    return {**reply, "output": providers.chat_to_responses([reply["output"]])}


class AntigravityError(Exception):
    """The agent could not safely finish. Never retry a partially executed task elsewhere."""


def gemini_quota_details(data: dict) -> dict[str, Any]:
    """Parse exact Gemini quota windows, remaining percentages, and reset timestamps."""
    error = AntigravityError("Cannot verify Gemini quota. Check `agy usage --json`. No paid request sent.")
    if not isinstance(data, dict) or data.get("status") != "SUCCESS":
        raise error
    remaining: dict[str, float | None] = {}
    resets: dict[str, Any] = {}
    windows: list[dict[str, Any]] = []
    if "command" in data:
        try:
            groups = data["command"]["data"]["groups"]
            for group in groups:
                if group["name"] != "Gemini Models":
                    continue
                for bucket in group["buckets"]:
                    window = bucket["window"]
                    if window not in ("weekly", "5h"):
                        continue
                    if bucket.get("disabled") is True:
                        remaining[window] = None
                        continue
                    value = bucket.get("remaining_fraction")
                    if type(value) in (int, float) and 0 <= value <= 1:
                        frac = float(value)
                        remaining[window] = frac
                        resets[window] = bucket.get("reset_time")
                        windows.append({
                            "id": window,
                            "minutes": 300 if window == "5h" else 10080,
                            "remaining_fraction": frac,
                            "used_percent": round(max(0.0, min(100.0, (1.0 - frac) * 100.0)), 1),
                            "resets_at": cooldowns.deadline(bucket.get("reset_time")),
                        })
        except (KeyError, TypeError, AttributeError):
            raise error from None
    elif isinstance(data.get("response"), str):
        # Older CLI versions return only a tab-separated table.
        for line in data["response"].splitlines():
            fields = line.split("\t")
            if len(fields) < 3 or fields[0].strip().lower() != "gemini models":
                continue
            limit = fields[1].strip().lower()
            if limit not in ("weekly limit remaining", "five hour limit remaining"):
                continue
            key = "5h" if "five" in limit else "weekly"
            value = fields[2].strip().lower()
            if value == "disabled":
                remaining[key] = None
            elif re.fullmatch(r"\d+(?:\.\d+)?%?", value) and float(value.rstrip("%")) <= 100:
                pct = float(value.rstrip("%"))
                frac = pct / 100.0
                remaining[key] = frac
                resets[key] = fields[3].strip() if len(fields) > 3 else None
                windows.append({
                    "id": key,
                    "minutes": 300 if key == "5h" else 10080,
                    "remaining_fraction": frac,
                    "used_percent": round(max(0.0, min(100.0, 100.0 - pct)), 1),
                    "resets_at": cooldowns.deadline(resets[key]),
                })
    windows.sort(key=lambda w: w["minutes"])
    if 0 in remaining.values():
        # All exhausted windows on this profile must reopen before it can serve a task.
        dates = [cooldowns.deadline(resets[k]) for k, value in remaining.items() if value == 0]
        return {"empty": True, "reset": max((d for d in dates if d), default=None), "windows": windows}
    if len(remaining) == 2 and any(remaining.values()):
        return {"empty": False, "reset": None, "windows": windows}
    raise error


def gemini_quota(data: dict) -> tuple[bool, float | None]:
    """Prefer exact balances. The displayed percentage can round a usable balance down to 0%."""
    info = gemini_quota_details(data)
    return info["empty"], info["reset"]


def profile_env(home: str, policy: dict | None = None) -> dict:
    """Use the same CLI profile for sign-in, quota checks and print-mode execution."""
    env = shellenv.filter_env(dict(os.environ), policy)
    env = shellenv.filter_env(env, {"ignore_default_excludes": False, "exclude": ["AGY_ADC_AUTH"]})
    if home:
        env["HOME"] = home
        for key in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME"):
            env.pop(key, None)
    return env


def acp_env(agent: Any) -> dict:
    """Environment for `agy acp --gemini-dir`: keep the user's real HOME intact for tools and expose FREEHAND_SESSION."""
    env = shellenv.filter_env(dict(os.environ), agent.cfg.get("shell_environment_policy"))
    env = shellenv.filter_env(env, {"ignore_default_excludes": False, "exclude": ["AGY_ADC_AUTH"]})
    env["FREEHAND_SESSION"] = str(agent.h)
    return env


def _run(agent: Any, args: list[str], message: str | None = None, *, home: str = "") -> dict:
    """Run the official CLI. No prompt in argv, no auth files or raw tool events in Freehand's logs."""
    env = profile_env(home, agent.cfg.get("shell_environment_policy"))
    agent._check_cancel()
    try:
        with subprocess.Popen(["agy", *args], cwd=agent.cfg["workdir"], env=env, start_new_session=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
            def stop() -> None:
                if proc.poll() is None:
                    try:
                        if os.name == "posix":
                            os.killpg(proc.pid, signal.SIGKILL)
                        else:
                            proc.kill()
                    except ProcessLookupError:
                        pass

            agent._set_abort(stop)
            try:
                agent._check_cancel()
                if message is None:
                    raw, _ = proc.communicate(timeout=25)
                    if not proc.returncode:
                        return json.loads(raw)
                else:
                    # One whole user task, with Antigravity's own tools, permissions and conversation.
                    # Discard intermediate events (including thoughts and tool output) as they arrive.
                    event = {"event": "user", "message": {"content": message}}
                    proc.stdin.write((json.dumps(event) + "\n").encode())
                    proc.stdin.close()
                    result = None
                    for raw in proc.stdout:
                        obj = json.loads(raw)
                        if isinstance(obj, dict) and obj.get("event") == "result":
                            result = obj.get("result")
                    if not proc.wait(timeout=10) and isinstance(result, dict) and result.get("status") == "SUCCESS":
                        return result
            finally:
                agent._set_abort(None)
                stop()
                agent._check_cancel()
    except FileNotFoundError:
        raise AntigravityError("Antigravity CLI (`agy`) was not found on PATH. Install `agy` and run `freehand agy-profiles --setup`.") from None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        agent._check_cancel()
    if message is None:
        raise AntigravityError("Could not check Gemini quota. Check `agy login --status` and `agy usage`.")
    raise AntigravityError("Antigravity did not finish. Inspect the workspace before continuing; "
                           "the task was not replayed on OpenRouter.")


def _fingerprint(agent: Any, home: str, items: list, *, session_dir: str | None = None) -> str:
    # A fork, rewind, transcript edit or intervening paid turn must not resume a stale external conversation.
    key = agent._profile_keys.get(home)
    raw = json.dumps([session_dir if session_dir is not None else str(agent.h), key.name if key else None, items],
                     sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


def _token_stamp(home: str) -> tuple[int, int] | None:
    """Stat-only metadata on the CLI's token file to detect sign-in changes without reading credentials."""
    path = (Path(home) if home else Path.home()) / ".gemini/antigravity-cli/antigravity-oauth-token"
    try:
        st = path.stat()
        return (st.st_ino, st.st_mtime_ns)
    except OSError:
        return None


def login_status(home: str) -> tuple[bool, Path | None]:
    """Bind a cached zero to the CLI sign-in. Never read or copy Antigravity's credential files."""
    try:
        status = subprocess.run(["agy", "login", "--status"], env=profile_env(home), timeout=5,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        match = re.search(rb"[^\s@]+@[^\s@]+", status.stdout or b"")
        if status.returncode == 0 and match:
            return True, cooldowns.account_key("neon", match[0].decode(errors="replace").casefold())
        return status.returncode == 0, None
    except (OSError, subprocess.TimeoutExpired):
        pass
    return False, None


def _profiles(agent: Any, homes: list[str]) -> Iterator[tuple[str, Path | None, float | None]]:
    """Try profiles without a cooldown first. Avoid extra CLI calls while one is usable."""
    current = agent.meta.get("antigravity", {}).get("home")
    stamps = getattr(agent, "_profile_stamps", None)
    if stamps is None:
        stamps = agent._profile_stamps = {}
    cached = []
    checked = set()
    # The CLI has shared sign-in state on some installations. Check one profile at a time.
    for home in sorted(dict.fromkeys(homes), key=lambda h: h != current):
        agent._check_cancel()
        stamp = _token_stamp(home)
        if home not in agent._profile_keys or (stamp is not None and stamps.get(home) != stamp):
            agent._profile_keys[home] = login_status(home)[1]
            stamps[home] = stamp
        key = agent._profile_keys[home]
        if key and key in checked:
            continue
        checked.add(key)
        until = cooldowns.read(key)
        if until:
            cached.append((home, key, until))
        else:
            yield home, key, None
    yield from cached


def select_profile(agent: Any) -> tuple[str | None, float | None]:
    """Choose an available profile, or the earliest reset across verified exhausted accounts."""
    homes = agent.cfg.get("agy_homes", [""])
    if "agy_homes" in agent.cfg and (
            not isinstance(homes, list) or not homes
            or not all(isinstance(h, str) and os.path.isabs(h) and os.path.isdir(h) for h in homes)):
        raise AntigravityError("agy_homes must list existing absolute profile directories.")
    resets = []
    unknown = None
    for home, key, cached in _profiles(agent, homes):
        # A plan can regain quota early. Don't pause or spend credits on the strength of an old zero.
        if cached and cooldowns.recent(key, 1800):
            agent.agy_balances[home] = ("exhausted", cached)
            resets.append(cached)
            continue
        try:
            details = gemini_quota_details(_run(agent, ["usage", "--json"], home=home))
        except AntigravityError as exc:
            agent.agy_balances[home] = ("unknown", None)
            unknown = exc
            continue
        empty, until = details["empty"], details["reset"]
        agent.agy_balances[home] = ("exhausted" if empty else "available", until)
        if hasattr(agent, "agy_windows"):
            agent.agy_windows[home] = details["windows"]
        if cached and not until:
            cooldowns.clear(key)
        if not empty:
            return home, None
        cooldowns.save(key, until)
        resets.append(until)
    if unknown:
        raise unknown
    # A missing reset on one account must not delay a known, earlier reset on another.
    return None, min((t or time.time() + 1800 for t in resets), default=None)


def _google_credits_disabled(agent: Any, home: str, settings_path: Path, stamp: int | None) -> bool:
    """Confirm Google AI overage credits are disabled for *home*, avoiding extra CLI boots when settings.json states it."""
    if stamp is not None:
        cached = _credits_cache.get((home, stamp))
        if cached is not None:
            return cached
        try:
            raw = json.loads(settings_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "useG1Credits" in raw and isinstance(raw["useG1Credits"], bool):
                disabled = raw["useG1Credits"] is False
                _credits_cache[(home, stamp)] = disabled
                return disabled
        except (OSError, ValueError):
            pass
    try:
        config = _run(agent, ["--output-format", "json", "-p", "/config"], home=home)
        disabled = config["command"]["data"]["config"]["useG1Credits"] is False
    except (AntigravityError, KeyError, TypeError):
        disabled = False
    if stamp is not None:
        _credits_cache[(home, stamp)] = disabled
    return disabled


def _expand_env(value: str) -> str:
    return _ENV_REF.sub(lambda m: os.environ.get(m.group(1), ""), value)


def _mcp_servers_for_acp() -> tuple[list[dict[str, Any]], str]:
    """Build ACP v1 mcpServers list from Freehand's global MCP config, plus a credential-free change key."""
    try:
        from freehand import mcp, session
        configured = mcp.servers(session.load_settings())
    except Exception:  # noqa: BLE001
        return [], ""
    if not configured:
        return [], ""
    servers: list[dict[str, Any]] = []
    key_parts: list[Any] = []
    for name, spec in sorted(configured.items()):
        if not isinstance(spec, dict):
            continue
        if isinstance(spec.get("url"), str) and spec["url"]:
            headers = [{"name": str(k), "value": _expand_env(str(v))}
                       for k, v in (spec.get("headers") or {}).items() if isinstance(k, str) and isinstance(v, str)]
            servers.append({"type": "http", "name": name, "url": spec["url"], "headers": headers})
            key_parts.append((name, "http", spec["url"], sorted(h["name"] for h in headers)))
        elif isinstance(spec.get("command"), str) and spec["command"]:
            args = [str(a) for a in (spec.get("args") or []) if isinstance(a, str)]
            env = [{"name": str(k), "value": _expand_env(str(v))}
                   for k, v in (spec.get("env") or {}).items() if isinstance(k, str) and isinstance(v, str)]
            servers.append({"name": name, "command": spec["command"], "args": args, "env": env})
            key_parts.append((name, "stdio", spec["command"], args, sorted(e["name"] for e in env)))
    digest = hashlib.sha256(json.dumps(key_parts, sort_keys=True).encode()).hexdigest()[:16] if key_parts else ""
    return servers, digest


def _system_append(agent: Any) -> str:
    """Freehand-specific instructions appended cleanly via ACP _meta.antigravity.systemPrompt.append."""
    parts: list[str] = []
    if agent.cfg.get("progress_updates") is True:
        parts.append(progress.PROMPT.strip())
    if "## Displaying images" in (getattr(agent, "prompt", "") or ""):
        parts.append(
            "## Displaying images\n\n"
            "In Freehand's web and desktop interfaces, show a local image in your reply with "
            "`![description](path/to/image.png)` (paths relative to the working directory or absolute)."
        )
    return "\n\n".join(parts)


def _item_text(item: dict) -> str:
    content = item.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype in ("text", "input_text", "output_text") and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif btype in ("image_url", "input_image", "image"):
                parts.append("[image]")
        return "\n".join(p for p in parts if p)
    return ""


def _acp_blocks(item: dict, prefix: str = "") -> list[dict[str, Any]]:
    """Convert Freehand's Chat-format user item (text + optional data-URI images) into ACP v1 prompt blocks."""
    content = item.get("content")
    texts: list[str] = []
    images: list[dict[str, Any]] = []
    if isinstance(content, str):
        texts.append(content)
    elif isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype in ("text", "input_text") and isinstance(block.get("text"), str):
                texts.append(block["text"])
            elif btype == "image_url":
                url = (block.get("image_url") or {}).get("url") if isinstance(block.get("image_url"), dict) else block.get("image_url")
                if isinstance(url, str) and url.startswith("data:") and ";base64," in url:
                    head, b64 = url.split(";base64,", 1)
                    mime = head[5:]
                    if mime.startswith("image/") and b64:
                        images.append({"type": "image", "mimeType": mime, "data": b64})
            elif btype == "input_image" and isinstance(block.get("image_url"), str):
                url = block["image_url"]
                if url.startswith("data:") and ";base64," in url:
                    head, b64 = url.split(";base64,", 1)
                    mime = head[5:]
                    if mime.startswith("image/") and b64:
                        images.append({"type": "image", "mimeType": mime, "data": b64})
    body = "\n".join(t for t in texts if t)
    if prefix:
        body = prefix + ("\n\n" + body if body else "")
    blocks: list[dict[str, Any]] = []
    if body:
        blocks.append({"type": "text", "text": body})
    blocks.extend(images)
    if not blocks:
        blocks.append({"type": "text", "text": ""})
    return blocks


def _handoff_prefix(history: list[dict]) -> str:
    visible = []
    for item in history:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
            continue
        text = _item_text(item)
        if text:
            visible.append({"role": item["role"], "text": text})
    if not visible:
        return ""
    return "Previous conversation (for context):\n" + json.dumps(visible) + "\n\nCurrent request:"


def _is_no_project_workspace(agent: Any) -> bool:
    """A 'No project' session uses Freehand's own clean workspace dir rather than an untrusted user folder."""
    try:
        info = json.loads((agent.h / "session.json").read_text(encoding="utf-8"))
        return isinstance(info, dict) and "project" in info and info["project"] is None
    except (OSError, ValueError):
        return False


def _format_protocol_error(exc: neon_acp.ProtocolError) -> str:
    text = str(exc).strip()
    if not text.lower().startswith("antigravity"):
        text = f"Antigravity: {text}"
    return f"{text} Check the workspace before retrying. No task was replayed."


def _acp(agent: Any, home: str, model: str, mode: str, resume: str | None, fork_from: str | None,
         blocks: list[dict[str, Any]], *, fallback_blocks: list[dict[str, Any]] | None = None) -> dict:
    # ACP has no per-prompt --settings override. Verify the effective setting before opening a worker.
    settings = (Path(home) if home else Path.home()) / ".gemini/antigravity-cli/settings.json"
    try:
        stamp = settings.stat().st_mtime_ns
    except FileNotFoundError:
        stamp = None
    except OSError:
        raise AntigravityError("Cannot verify Antigravity settings. No prompt sent.") from None
    sandbox = agent.cfg.get("agy_sandbox", True) is not False
    mcp_servers, mcp_key = _mcp_servers_for_acp()
    identity = neon_acp.WorkerKey(home, agent._profile_keys.get(home), agent.cfg["workdir"], stamp, sandbox, mcp_key)
    client = agent._neon_client
    same_worker = (client is not None and client.identity == identity and client.proc.poll() is None
                   and ((resume is not None and client.session == resume)
                        or (resume is None and fork_from is None and not client.session)))
    if not same_worker:
        neon_acp.close(agent)
        if not _google_credits_disabled(agent, home, settings, stamp):
            raise AntigravityError("ACP requires Google AI credits off in this profile. No prompt sent. "
                                   "Disable them in agy /config or set agy_transport to print.")
    env = acp_env(agent)
    sys_append = _system_append(agent)
    try:
        return neon_acp.run(agent, env, identity, resume, blocks, model=model, mode=mode, fork_from=fork_from,
                            mcp_servers=mcp_servers, system_append=sys_append)
    except neon_acp.SessionUnavailable:
        # Stale/purged external session ID or failed fork before any tool ran: start fresh with visible history.
        if fallback_blocks is None:
            raise AntigravityError("Antigravity could not resume the saved session. Check the workspace before retrying. "
                                   "No task was replayed.") from None
        neon_acp.close(agent)
        try:
            return neon_acp.run(agent, env, identity, None, fallback_blocks, model=model, mode=mode,
                                mcp_servers=mcp_servers, system_append=sys_append)
        except neon_acp.ProtocolError as exc:
            raise AntigravityError(_format_protocol_error(exc)) from None
    except neon_acp.ProtocolError as exc:
        raise AntigravityError(_format_protocol_error(exc)) from None


def neon(agent: Any) -> str | None:
    """Delegate a complete turn to Antigravity. Only a preflight zero selects OpenRouter."""
    if agent.cfg.get("project_instructions") is False and not _is_no_project_workspace(agent):
        raise AntigravityError("Use a trusted project to run Antigravity's own agent and tools.")
    if not agent.items or agent.items[-1].get("role") != "user":
        raise AntigravityError("Antigravity needs a new user message.")
    transport = agent.cfg.get("agy_transport", "acp")
    if transport not in ("acp", "print"):
        raise AntigravityError("Choose acp or print for agy_transport.")
    if transport == "acp":
        # Only invalidate profiles whose token metadata isn't trackable on disk (e.g. OS keychain).
        for home in list(agent._profile_keys):
            if _token_stamp(home) is None:
                agent._profile_keys.pop(home, None)
    else:
        neon_acp.close(agent)
    previous = agent.meta.get("antigravity", {})
    while True:
        agent.agy_checking = True
        agent.notify_route()
        home, reset = select_profile(agent)
        agent.agy_checking = False
        if home is not None:
            break
        neon_acp.close(agent)
        if agent.wait_or_fallback("Antigravity Gemini", reset):
            agent.meta.pop("antigravity", None)
            return None
        agent._profile_keys.clear()  # A sign-in could have changed during a multi-day wait.
        if hasattr(agent, "_profile_stamps"):
            agent._profile_stamps.clear()
    agent.agy_home = home
    agent.notify_route()
    effort = agent.cfg.get("reasoning_effort") or "high"
    if effort not in ("low", "medium", "high", "xhigh"):
        raise AntigravityError("Choose low, medium, high or xhigh for Antigravity Neon.")
    mode = str(agent.cfg.get("agy_mode") or "auto")
    if mode not in VALID_AGY_MODES:
        raise AntigravityError(f"Choose one of {', '.join(VALID_AGY_MODES)} for agy_mode.")
    model_id = "gemini-4-neon-" + effort
    last_item = agent.items[-1]
    history = agent.items[:-1]
    if transport == "print":
        message = last_item.get("content")
        if not isinstance(message, str) or any(isinstance(item.get("content"), list) for item in history):
            raise AntigravityError("Antigravity print mode accepts text only. Use ACP transport or OpenRouter for images.")
    resume: str | None = None
    fork_from: str | None = None
    extra_prefix = ""
    if previous.get("home") == home and previous.get("id"):
        saved_len = previous.get("len")
        if previous.get("prefix") == _fingerprint(agent, home, history):
            resume = previous["id"]
        elif (isinstance(saved_len, int) and 0 <= saved_len < len(history)
              and previous.get("prefix") == _fingerprint(agent, home, history[:saved_len])
              and all(isinstance(it, dict) and it.get("role") == "user" and isinstance(it.get("content"), str)
                      for it in history[saved_len:])):
            # Preserve the live ACP session across !command shared outputs and /undo [harness] notes.
            resume = previous["id"]
            extra_prefix = "\n\n".join(it["content"] for it in history[saved_len:])
    if (resume is None and transport == "acp" and previous.get("home") == home
            and previous.get("fork_from") and previous.get("fork_prefix")
            and previous.get("fork_prefix") == _fingerprint(agent, home, history,
                                                            session_dir=previous.get("fork_dir"))):
        fork_from = previous["fork_from"]

    handoff = _handoff_prefix(history)
    args = ["--input-format", "stream-json", "--output-format", "stream-json", "--disable-slash-commands",
            "--model", model_id, "--settings", '{"useG1Credits":false}']
    if resume:
        args.extend(["--conversation", resume])
    agent.meta["turn"] += 1
    agent.meta.pop("antigravity", None)
    agent.save_meta()  # an interrupted external turn may already have changed its conversation
    while agent.tools_gate is not None and not agent.tools_gate.wait(0.2):
        agent._check_cancel()
    start = time.monotonic()
    if transport == "acp":
        prefix = extra_prefix if (resume or fork_from) else handoff
        blocks = _acp_blocks(last_item, prefix=prefix)
        fallback_blocks = _acp_blocks(last_item, prefix=handoff) if (resume or fork_from) else None
        result = _acp(agent, home, model_id, mode, resume, fork_from, blocks, fallback_blocks=fallback_blocks)
    else:
        message = last_item.get("content")
        if resume:
            if extra_prefix:
                message = extra_prefix + "\n\n" + message
        elif handoff:
            message = handoff + "\n" + message
        result = _run(agent, args, message, home=home)
    # Keep streamed Antigravity thought summaries transient; never persist them into Freehand's transcript/journal.
    agent._summary = ""
    agent._pending_summaries.clear()
    reply = result.get("response")
    if not isinstance(reply, str) or not reply.strip():
        # Print mode can report SUCCESS with no text when a tool needs interactive approval.
        homes = agent.cfg.get("agy_homes") or [""]
        profile = f" profile {homes.index(home) + 1}" if home and home in homes else ""
        raise AntigravityError(f"Antigravity{profile} returned no reply. A tool may need interactive approval. "
                               "Check the workspace before retrying. No task was replayed on OpenRouter.")
    usage = result["usage"] if isinstance(result.get("usage"), dict) else {}
    raw_in = usage.get("input_tokens")
    cached = usage.get("cache_read_tokens") or 0
    # Antigravity turnUsage reports uncached inputTokens separately from cachedReadTokens; Freehand expects total input.
    total_in = (raw_in + cached) if isinstance(raw_in, int) else (cached or None)
    agent.account({"model": model_id, "status": "completed", "_latency_s": time.monotonic() - start,
                   "usage": {"input_tokens": total_in, "output_tokens": usage.get("output_tokens"),
                             "context_tokens": usage.get("context_used"),
                             "input_tokens_details": {"cached_tokens": cached if cached else None},
                             "output_tokens_details": {"reasoning_tokens": usage.get("thinking_tokens")},
                             "cost_usd": 0.0}})
    for tool in result.get("tools") or []:
        # Persist lightweight human-facing step metadata (never raw tool output) so reloads/exports retain turn work.
        agent.journal("agy_tool", title=tool.get("title", "Tool"), tool_kind=tool.get("tool_kind", "other"),
                      status=tool.get("status", "completed"), paths=tool.get("paths") or [],
                      **({"command": tool["command"]} if tool.get("command") else {}),
                      **({"diff": tool["diff"]} if tool.get("diff") else {}))
    agent.items.append({"role": "assistant", "content": reply})
    agent.journal("assistant", text=reply)
    agent.edited_pending = False
    cid = result.get("conversation_id")
    if isinstance(cid, str) and cid:
        agent.meta["antigravity"] = {
            "id": cid,
            "home": home,
            "prefix": _fingerprint(agent, home, agent.items),
            "len": len(agent.items),
        }
    agent.save_transcript()
    agent.save_meta()
    return reply
