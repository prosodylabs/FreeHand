"""Antigravity as an ACP v1 server. One child per active Freehand agent, never a shared account pool."""
from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import threading
import time
import weakref
from pathlib import Path
from typing import Any, NamedTuple


class WorkerKey(NamedTuple):
    home: str
    account: Path | None
    model: str
    cwd: str
    settings_mtime: int | None


class ProtocolError(Exception):
    """Only local diagnostics, never the server's raw JSON or stderr."""


def _read(proc: subprocess.Popen, inbox: queue.Queue) -> None:
    try:
        while True:
            line = proc.stdout.readline(16 * 1024 * 1024)
            if not line.endswith(b"\n"):
                return
            msg = json.loads(line)
            if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
                return
            inbox.put(msg)
    except (ValueError, OSError, RecursionError):
        pass
    finally:
        inbox.put(None)


def _kill(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except OSError:
            pass


def _stop(proc: subprocess.Popen) -> None:
    try:
        proc.stdin.close()
        proc.wait(timeout=1)
    except (OSError, subprocess.TimeoutExpired):
        _kill(proc)
        proc.wait()
    proc.stdout.close()


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _tool(update: dict, prior: dict) -> dict:
    """Extract just the human-facing fields. Never forward raw inputs, hidden thoughts or metadata."""
    args = update["args"] if isinstance(update.get("args"), dict) else {}
    title = _text(args.get("toolSummary")) or _text(update.get("title")) or prior.get("title")
    title = title or _text(update.get("name")) or _text(update.get("kind")) or "Tool"
    status = update.get("status", prior.get("status", "in_progress"))
    if status not in ("in_progress", "pending", "completed", "failed", "cancelled"):
        status = "in_progress"
    paths = [_text(loc.get("path")) for loc in update.get("locations") or []]
    output = []
    for block in update.get("content") or []:
        if block.get("type") == "content" and block.get("content", {}).get("type") == "text":
            output.append(_text(block["content"].get("text")))
        elif block.get("type") == "diff":
            paths.append(_text(block.get("path")))
    paths = list(dict.fromkeys(p for p in paths if p))
    return {"title": " ".join(title.split())[:180], "status": status,
            "paths": [p[:500] for p in paths[:10]] or prior.get("paths", []),
            "output": "\n".join(output)[:8000] if output else prior.get("output", "")}


def _usage(data: dict) -> dict:
    agy = (data.get("_meta") or {}).get("antigravity") or {}
    source = agy.get("turnUsage") or data.get("usage") or agy.get("usage") or {}
    if not isinstance(source, dict):
        return {}
    fields = {"input_tokens": ("inputTokens", "input_tokens"), "output_tokens": ("outputTokens", "output_tokens"),
              "cache_read_tokens": ("cachedReadTokens", "cacheReadTokens", "cache_read_tokens"),
              "thinking_tokens": ("thoughtTokens", "thinkingTokens", "thinking_tokens")}
    return {name: source[k] for name, keys in fields.items() for k in keys
            if type(source.get(k)) is int and source[k] >= 0}


class Client:
    def __init__(self, env: dict, identity: WorkerKey) -> None:
        self.identity = identity
        self.session = ""
        self.sequence = 0
        self.inbox: queue.Queue = queue.Queue()
        self.proc = subprocess.Popen(["agy", "acp", "--sandbox"], cwd=identity.cwd, env=env,
                                     start_new_session=True,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.close = weakref.finalize(self, _stop, self.proc)
        threading.Thread(target=_read, args=(self.proc, self.inbox), daemon=True, name="neon-acp").start()

    def _send(self, **msg: Any) -> None:
        self.proc.stdin.write((json.dumps({"jsonrpc": "2.0", **msg}) + "\n").encode())
        self.proc.stdin.flush()

    def _call(self, agent: Any, method: str, params: dict, update: Any = None) -> dict:
        self.sequence += 1
        self._send(id=self.sequence, method=method, params=params)
        timeout = float(agent.cfg.get("stream_idle_timeout_ms") or 300000) / 1000 if update else 35
        deadline = time.monotonic() + timeout
        while True:
            agent._check_cancel()
            if time.monotonic() > deadline:
                raise ProtocolError(f"ACP timed out during {method}.")
            try:
                msg = self.inbox.get(timeout=0.15)
            except queue.Empty:
                continue
            if msg is None:
                raise ProtocolError(f"ACP disconnected during {method}.")
            if "method" in msg:
                body = msg.get("params") or {}
                if "id" in msg:
                    if msg["method"] == "session/request_permission":
                        # The sandbox's own review remains in force. Never grant a request on the user's behalf.
                        self._send(id=msg["id"], result={"outcome": {"outcome": "cancelled"}})
                        if update and body.get("sessionId") == self.session:
                            update({"sessionUpdate": "permission_required"})
                    else:
                        self._send(id=msg["id"], error={"code": -32601, "message": "Unsupported client method"})
                elif update and msg["method"] == "session/update" and body.get("sessionId") == self.session:
                    deadline = time.monotonic() + timeout
                    update(body["update"])
                continue
            if msg.get("id") != self.sequence or "error" in msg or not isinstance(msg.get("result"), dict):
                raise ProtocolError(f"ACP failed during {method}.")
            return msg["result"]

    def connect(self, agent: Any, resume: str | None) -> None:
        info = self._call(agent, "initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        if info.get("protocolVersion") != 1:
            raise ProtocolError("Antigravity does not support ACP v1.")
        options = {"cwd": agent.cfg["workdir"], "mcpServers": []}
        method = "session/new"
        if resume:
            caps = info.get("agentCapabilities") or {}
            method = "session/resume" if "resume" in (caps.get("sessionCapabilities") or {}) else "session/load"
            options["sessionId"] = resume
        # session/load may replay the whole history. Only a session/prompt can produce new output.
        result = self._call(agent, method, options)
        self.session = _text(result.get("sessionId", resume))
        if not self.session or (resume and self.session != resume):
            raise ProtocolError("Antigravity did not confirm the requested session.")
        self._call(agent, "session/set_model", {"sessionId": self.session, "modelId": self.identity.model})
        self._call(agent, "session/set_mode", {"sessionId": self.session, "modeId": "auto"})

    def prompt(self, agent: Any, message: str) -> dict:
        parts: list[str] = []
        tools: dict[str, dict] = {}
        usage: dict = {}
        blocked = False
        boundary = False

        def update(item: dict) -> None:
            nonlocal blocked, boundary
            kind = item["sessionUpdate"]
            if kind == "agent_message_chunk" and item["content"].get("type") == "text":
                chunk = _text(item["content"].get("text"))
                if chunk:
                    chunk = ("\n\n" if boundary and parts else "") + chunk
                    boundary = False
                    parts.append(chunk)
                    agent._on_stream("response.output_text.delta", {"delta": chunk})
            elif kind in ("tool_call", "tool_call_update"):
                key = _text(item["toolCallId"])
                if not key:
                    raise ProtocolError("ACP tool update has no identifier.")
                prior = tools.get(key, {})
                tool = _tool(item, prior)
                if tool != prior:
                    if not prior:
                        agent.meta["tool_calls"] += 1
                    tools[key] = tool
                    boundary = True
                    agent.observe("agy_tool", id=key, first=not prior, **tool)
            elif kind == "permission_required":
                blocked = True
                agent.observe("agy_permission", message="Antigravity needs interactive approval. Tool not approved.")
            elif kind == "usage_update":
                usage.update(_usage(item))

        try:
            result = self._call(agent, "session/prompt", {"sessionId": self.session,
                                "prompt": [{"type": "text", "text": message}]}, update)
        except BaseException:
            try:
                self._send(method="session/cancel", params={"sessionId": self.session})
            except (OSError, ValueError):
                pass
            raise
        if blocked:
            raise ProtocolError("A tool required interactive approval. Freehand did not grant it.")
        if result.get("stopReason") != "end_turn":
            raise ProtocolError("Antigravity stopped before completing the turn.")
        usage.update(_usage(result))
        return {"response": "".join(parts), "conversation_id": self.session, "usage": usage}


def close(agent: Any) -> None:
    client, agent._neon_client = agent._neon_client, None
    if client:
        client.close()


def run(agent: Any, env: dict, identity: WorkerKey, resume: str | None, message: str) -> dict:
    complete = False
    try:
        if not agent._neon_client:
            agent._neon_client = Client(env, identity)
        client = agent._neon_client
        # A full stdin pipe must not prevent cancellation. Allow a graceful session/cancel before killing the child.
        watchdog = threading.Timer(2, _kill, (client.proc,))
        watchdog.daemon = True
        agent._set_abort(watchdog.start)
        if not client.session:
            client.connect(agent, resume)
        agent._check_cancel()
        reply = client.prompt(agent, message)
        complete = bool(reply["response"].strip())
        return reply
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError) as exc:
        raise ProtocolError("Invalid or interrupted ACP exchange.") from exc
    finally:
        agent._set_abort(None)
        if not complete:
            close(agent)
        agent._check_cancel()
