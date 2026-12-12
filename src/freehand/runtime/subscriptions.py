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
    from . import compaction, cooldowns, neon_acp, providers, shellenv
except ImportError:  # standalone runtime
    import compaction
    import cooldowns
    import neon_acp
    import providers
    import shellenv

OPENROUTER = "https://openrouter.ai/api/v1"
KEY = "OPENROUTER_API_KEY"
ASTRA = "gpt-6.3-astra"
NEON = "google/gemini-4-neon"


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


def gemini_quota(data: dict) -> tuple[bool, float | None]:
    """Prefer exact balances. The displayed percentage can round a usable balance down to 0%."""
    error = AntigravityError("Cannot verify Gemini quota. Check `agy usage --json`. No paid request sent.")
    if not isinstance(data, dict) or data.get("status") != "SUCCESS":
        raise error
    remaining, resets = {}, {}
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
                        remaining[window] = value
                        resets[window] = bucket.get("reset_time")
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
            value = fields[2].strip().lower()
            if value == "disabled":
                remaining[limit] = None
            elif re.fullmatch(r"\d+(?:\.\d+)?%?", value) and float(value.rstrip("%")) <= 100:
                remaining[limit] = float(value.rstrip("%"))
                resets[limit] = fields[3].strip() if len(fields) > 3 else None
    if 0 in remaining.values():
        # All exhausted windows on this profile must reopen before it can serve a task.
        dates = [cooldowns.deadline(resets[k]) for k, value in remaining.items() if value == 0]
        return True, max((d for d in dates if d), default=None)
    if len(remaining) == 2 and any(remaining.values()):
        return False, None
    raise error


def profile_env(home: str, policy: dict | None = None) -> dict:
    """Use the same CLI profile for sign-in, quota checks and task execution."""
    env = shellenv.filter_env(dict(os.environ), policy)
    env = shellenv.filter_env(env, {"ignore_default_excludes": False, "exclude": ["AGY_ADC_AUTH"]})
    if home:
        env["HOME"] = home
        for key in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME"):
            env.pop(key, None)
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
    except (OSError, ValueError, subprocess.TimeoutExpired):
        agent._check_cancel()
    if message is None:
        raise AntigravityError("Could not check Gemini quota. Check `agy login --status` and `agy usage`.")
    raise AntigravityError("Antigravity did not finish. Inspect the workspace before continuing; "
                           "the task was not replayed on OpenRouter.")


def _fingerprint(agent: Any, home: str, items: list) -> str:
    # A fork, rewind, transcript edit or intervening paid turn must not resume a stale external conversation.
    key = agent._profile_keys.get(home)
    raw = json.dumps([str(agent.h), key.name if key else None, items], sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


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
    cached = []
    checked = set()
    # The CLI has shared sign-in state on some installations. Check one profile at a time.
    for home in sorted(dict.fromkeys(homes), key=lambda h: h != current):
        agent._check_cancel()
        if home not in agent._profile_keys:
            agent._profile_keys[home] = login_status(home)[1]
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
            empty, until = gemini_quota(_run(agent, ["usage", "--json"], home=home))
        except AntigravityError as exc:
            agent.agy_balances[home] = ("unknown", None)
            unknown = exc
            continue
        agent.agy_balances[home] = ("exhausted" if empty else "available", until)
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


def _acp(agent: Any, home: str, model: str, resume: str | None, message: str) -> dict:
    # ACP has no per-prompt --settings override. Verify the effective setting before opening a worker.
    settings = (Path(home) if home else Path.home()) / ".gemini/antigravity-cli/settings.json"
    try:
        stamp = settings.stat().st_mtime_ns
    except FileNotFoundError:
        stamp = None
    except OSError:
        raise AntigravityError("Cannot verify Antigravity settings. No prompt sent.") from None
    identity = neon_acp.WorkerKey(home, agent._profile_keys.get(home), model, agent.cfg["workdir"], stamp)
    client = agent._neon_client
    if not client or client.identity != identity or client.proc.poll() is not None or client.session != resume:
        neon_acp.close(agent)
        try:
            config = _run(agent, ["--output-format", "json", "-p", "/config"], home=home)
            disabled = config["command"]["data"]["config"]["useG1Credits"] is False
        except (AntigravityError, KeyError, TypeError):
            disabled = False
        if not disabled:
            raise AntigravityError("ACP requires Google AI credits off in this profile. No prompt sent. "
                                   "Disable them in agy /config or set agy_transport to print.")
    try:
        env = profile_env(home, agent.cfg.get("shell_environment_policy"))
        return neon_acp.run(agent, env, identity, resume, message)
    except neon_acp.ProtocolError as exc:
        raise AntigravityError(f"Antigravity {exc} Check the workspace before retrying. "
                               "No task was replayed.") from None


def neon(agent: Any) -> str | None:
    """Delegate a complete text turn to Antigravity. Only a preflight zero selects OpenRouter."""
    if agent.cfg.get("project_instructions") is False:
        raise AntigravityError("Use a trusted project to run Antigravity's own agent and tools.")
    if not agent.items or agent.items[-1].get("role") != "user":
        raise AntigravityError("Antigravity needs a new user message.")
    transport = agent.cfg.get("agy_transport", "acp")
    if transport not in ("acp", "print"):
        raise AntigravityError("Choose acp or print for agy_transport.")
    if transport == "acp":
        agent._profile_keys.clear()  # A reused worker must still belong to the same sign-in.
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
    agent.agy_home = home
    agent.notify_route()
    effort = agent.cfg.get("reasoning_effort") or "high"
    if effort not in ("low", "medium", "high", "xhigh"):
        raise AntigravityError("Choose low, medium, high or xhigh for Antigravity Neon.")
    args = ["--input-format", "stream-json", "--output-format", "stream-json", "--disable-slash-commands",
            "--model", "gemini-4-neon-" + effort, "--settings", '{"useG1Credits":false}']
    message = agent.items[-1].get("content")
    history = agent.items[:-1]
    if not isinstance(message, str) or any(isinstance(item.get("content"), list) for item in history):
        raise AntigravityError("Antigravity headless accepts text only. Select direct OpenRouter for images.")
    resume = None
    if (previous.get("home") == home and previous.get("id")
            and previous.get("prefix") == _fingerprint(agent, home, history)):
        resume = previous["id"]
        args.extend(["--conversation", resume])
    elif history:
        # Hand off visible conversation, not Freehand's system prompt, tools or a model request.
        visible = [{"role": i["role"], "text": i["content"]} for i in history
                   if i.get("role") in ("user", "assistant") and i.get("content")]
        message = "Previous conversation (for context):\n" + json.dumps(visible) + "\n\nCurrent request:\n" + message
    agent.meta["turn"] += 1
    agent.meta.pop("antigravity", None)
    agent.save_meta()  # an interrupted external turn may already have changed its conversation
    while agent.tools_gate is not None and not agent.tools_gate.wait(0.2):
        agent._check_cancel()
    start = time.monotonic()
    if transport == "acp":
        result = _acp(agent, home, "gemini-4-neon-" + effort, resume, message)
    else:
        result = _run(agent, args, message, home=home)
    reply = result.get("response")
    if not isinstance(reply, str) or not reply.strip():
        # Print mode can report SUCCESS with no text when a tool needs interactive approval.
        profile = f" profile {agent.cfg['agy_homes'].index(home) + 1}" if home else ""
        raise AntigravityError(f"Antigravity{profile} returned no reply. A tool may need interactive approval. "
                               "Check the workspace before retrying. No task was replayed on OpenRouter.")
    usage = result["usage"] if isinstance(result.get("usage"), dict) else {}
    agent.account({"model": "gemini-4-neon-" + effort, "status": "completed", "_latency_s": time.monotonic() - start,
                   "usage": {"input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
                             "input_tokens_details": {"cached_tokens": usage.get("cache_read_tokens")},
                             "output_tokens_details": {"reasoning_tokens": usage.get("thinking_tokens")},
                             "cost_usd": 0.0}})
    agent.items.append({"role": "assistant", "content": reply})
    agent.journal("assistant", text=reply)
    agent.edited_pending = False
    cid = result.get("conversation_id")
    if isinstance(cid, str) and cid:
        agent.meta["antigravity"] = {"id": cid, "home": home, "prefix": _fingerprint(agent, home, agent.items)}
    agent.save_transcript()
    agent.save_meta()
    return reply
