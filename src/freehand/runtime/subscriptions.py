"""Opt-in subscription routes. A paid fallback lasts one user turn, not the session."""
from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import time
from typing import Any

try:
    from . import compaction, providers, shellenv
except ImportError:  # standalone runtime
    import compaction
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


def exhausted(data: dict) -> bool:
    """Read the tab-separated rows in `agy usage --json`; missing is not zero."""
    if isinstance(data, dict) and data.get("status") == "SUCCESS" and isinstance(data.get("response"), str):
        remaining = {}
        for line in data["response"].splitlines():
            fields = line.split("\t")
            if len(fields) < 3 or fields[0].strip().lower() != "gemini models":
                continue
            limit = fields[1].strip().lower()
            if limit not in ("weekly limit remaining", "five hour limit remaining"):
                continue
            value = fields[2].strip()
            if re.fullmatch(r"\d+(?:\.\d+)?%?", value):
                remaining[limit] = float(value.rstrip("%"))
        if 0 in remaining.values():
            return True
        if len(remaining) == 2:
            return False
    raise AntigravityError("Cannot verify Gemini quota. Check `agy usage --json`; no paid request sent.")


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


def _fingerprint(agent: Any, items: list) -> str:
    # A fork, rewind, transcript edit or intervening paid turn must not resume a stale external conversation.
    raw = json.dumps([str(agent.h), items], sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


def neon(agent: Any) -> str | None:
    """Delegate a complete text turn to Antigravity. Only a preflight zero selects OpenRouter."""
    if agent.cfg.get("project_instructions") is False:
        raise AntigravityError("Use a trusted project to run Antigravity's own agent and tools.")
    if not agent.items or agent.items[-1].get("role") != "user":
        raise AntigravityError("Antigravity needs a new user message.")
    previous = agent.meta.get("antigravity", {})
    homes = agent.cfg.get("agy_homes", [""])
    if "agy_homes" in agent.cfg and (
            not isinstance(homes, list) or not homes
            or not all(isinstance(h, str) and os.path.isabs(h) and os.path.isdir(h) for h in homes)):
        raise AntigravityError("agy_homes must list existing absolute profile directories.")
    # Stay on the current profile until its quota runs out. Only confirmed zeros allow billing.
    unknown = None
    for home in sorted(homes, key=lambda h: h != previous.get("home")):
        try:
            if not exhausted(_run(agent, ["usage", "--json"], home=home)):
                break
        except AntigravityError as exc:
            unknown = exc
    else:
        if unknown:
            raise unknown
        return None
    effort = agent.cfg.get("reasoning_effort") or "high"
    if effort not in ("low", "medium", "high", "xhigh"):
        raise AntigravityError("Choose low, medium, high or xhigh for Antigravity Neon.")
    args = ["--input-format", "stream-json", "--output-format", "stream-json", "--disable-slash-commands",
            "--model", "gemini-4-neon-" + effort, "--settings", '{"useG1Credits":false}']
    message = agent.items[-1].get("content")
    history = agent.items[:-1]
    if not isinstance(message, str) or any(isinstance(item.get("content"), list) for item in history):
        raise AntigravityError("Antigravity headless accepts text only. Select direct OpenRouter for images.")
    if (previous.get("home") == home and previous.get("id")
            and previous.get("prefix") == _fingerprint(agent, history)):
        args.extend(["--conversation", previous["id"]])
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
    result = _run(agent, args, message, home=home)
    reply = result.get("response")
    if not isinstance(reply, str) or not reply.strip():
        raise AntigravityError("Antigravity returned no reply. The task was not replayed.")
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
        agent.meta["antigravity"] = {"id": cid, "home": home, "prefix": _fingerprint(agent, agent.items)}
    agent.save_transcript()
    agent.save_meta()
    return reply
