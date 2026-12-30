"""Opt-in subscription routes. A paid fallback lasts one user turn, not the session."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import tempfile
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
CARBON = "google/gemini-4-carbon"
HELIUM = "google/gemini-helium"
AGY_EFFORTS = {
    NEON: ("low", "medium", "high", "xhigh"),
    CARBON: ("low", "medium", "high"),
    HELIUM: ("low", "medium", "high", "xhigh"),
}
ARGON_NORMAL = "google/gemini-4-argon"
ARGON = ARGON_NORMAL + ":batch"
ARGON_MODELS = (ARGON, ARGON_NORMAL)
ARGON_ERROR = f"Argon is available only via direct OpenRouter as {ARGON_NORMAL} or {ARGON}."
VALID_AGY_MODES = ("auto", "accept-edits", "plan", "default")

# Cache verified useG1Credits=false checks keyed by (home, settings.json mtime_ns) when settings.json exists.
_credits_cache: dict[tuple[str, int], bool] = {}
_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_SAFE_CID = re.compile(r"[A-Za-z0-9._-]{1,128}")
_QUOTA_BANNER_RE = re.compile(
    r"(?:^|\n)⚠\ufe0f? Individual quota reached\. Please upgrade your subscription to increase your limits\. "
    r"Resets in ((?:[0-9]+[dhms] *)+)\.\s*\Z"
)
_BANNER_UNIT_S = {"d": 86400, "h": 3600, "m": 60, "s": 1}
_UNSET = object()


def is_argon(model: Any) -> bool:
    return "argon" in str(model or "").strip().lower()


def argon_model(name: str) -> str | None:
    """Keep existing `argon` invocations on the cheaper batch endpoint."""
    name = name.casefold()
    if name in ARGON_MODELS:
        return name
    return {"argon": ARGON, "argon-batch": ARGON, "argon-normal": ARGON_NORMAL}.get(name)


def argon_route(cfg: dict) -> bool:
    """Both Argon variants require a direct OpenRouter connection."""
    if cfg.get("gateway") or cfg.get("accounts") or cfg.get("subscription_route"):
        return False
    base = str(cfg.get("api_base") or "").rstrip("/")
    return (cfg.get("model") in ARGON_MODELS and cfg.get("provider") == providers.CHAT
            and cfg.get("auth") in (None, "auto", "api_key") and base == OPENROUTER)


def credits_enabled(cfg: dict) -> bool:
    """Whether paid OpenRouter fallback is currently permitted for this session ('once' or True)."""
    return credits_mode(cfg) != "off"


def credits_mode(cfg: dict) -> str:
    """'once', 'on', or 'off'."""
    val = cfg.get("openrouter_credits")
    if val == "once":
        return "once"
    return "on" if val is True else "off"


def route(cfg: dict) -> str:
    """Only explicitly configured model and connection pairs may cross a billing boundary."""
    if cfg.get("gateway") or cfg.get("accounts"):
        return ""
    base = str(cfg.get("api_base") or "").rstrip("/")
    if (cfg.get("subscription_route") == "astra" and cfg.get("model") == ASTRA
            and cfg.get("provider") == providers.RESPONSES and cfg.get("auth") == "chatgpt"
            and (not base or base == providers.Responses.api_base)):
        return "astra"
    if (cfg.get("subscription_route") == "neon" and str(cfg.get("model")) in AGY_EFFORTS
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
    view.prompt, view.tools = providers.request_prompt(agent), agent.tools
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
    """Environment for `agy acp --gemini-dir`: keep real HOME intact for tools and expose FREEHAND_SESSION."""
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
        raise AntigravityError(
            "Antigravity CLI (`agy`) was not found on PATH. Install `agy` and run `freehand agy-profiles --setup`."
        ) from None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        agent._check_cancel()
    if message is None:
        raise AntigravityError("Could not check Gemini quota. Check `agy login --status` and `agy usage`.")
    raise AntigravityError("Antigravity did not finish. Inspect the workspace before continuing; "
                           "the task was not replayed on OpenRouter.")


def _fingerprint(agent: Any, home: str, items: list, *, session_dir: str | None = None,
                 account_name: Any = _UNSET) -> str:
    # A fork, rewind, transcript edit or intervening paid turn must not resume a stale external conversation.
    if account_name is _UNSET:
        key = agent._profile_keys.get(home)
        acct = key.name if key else None
    else:
        acct = account_name
    raw = json.dumps([session_dir if session_dir is not None else str(agent.h), acct, items],
                     sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


def _agy_data_dir(home: str) -> Path:
    return (Path(home) if home else Path.home()) / ".gemini" / "antigravity-cli"


def _copy_tree_safe(src: Path, dst: Path) -> None:
    """Copy regular files/dirs from *src* to *dst* via a sibling temp dir, skipping symlinks and special files."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{dst.name}.", dir=str(dst.parent)))
    try:
        for root, dirs, files in os.walk(src, followlinks=False):
            rel = Path(root).relative_to(src)
            # Never traverse symlinks so brain sync cannot escape the conversation directory.
            dirs[:] = [d for d in dirs if not (Path(root) / d).is_symlink()]
            target_dir = tmp / rel
            target_dir.mkdir(parents=True, exist_ok=True)
            for fname in files:
                src_file = Path(root) / fname
                if src_file.is_symlink() or not src_file.is_file():
                    continue
                shutil.copy2(src_file, target_dir / fname)
        if dst.exists():
            shutil.rmtree(dst)
        os.replace(tmp, dst)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _sync_agy_conversation(src_home: str, dst_home: str, cid: str) -> bool:
    """Sync a single agy conversation (.db + brain/<cid>) between profile dirs for native cross-profile resume.

    Never reads, copies, or touches credentials, settings, or any other conversation.
    Uses SQLite's online backup API so WAL journals are cleanly checkpointed into an atomic 0600 copy.
    """
    if not isinstance(cid, str) or cid in (".", "..") or not _SAFE_CID.fullmatch(cid):
        return False
    src_root = _agy_data_dir(src_home)
    dst_root = _agy_data_dir(dst_home)
    try:
        if src_root.resolve() == dst_root.resolve():
            return True
    except OSError:
        if src_root == dst_root:
            return True
    src_db = src_root / "conversations" / f"{cid}.db"
    if src_db.is_symlink() or not src_db.is_file():
        return False
    dst_conv = dst_root / "conversations"
    dst_db = dst_conv / f"{cid}.db"
    tmp_db = dst_conv / f".{cid}.{os.getpid()}.tmp"
    try:
        dst_conv.mkdir(parents=True, exist_ok=True)
        src_con = sqlite3.connect(str(src_db), timeout=5)
        dst_con = None
        try:
            dst_con = sqlite3.connect(str(tmp_db), timeout=5)
            src_con.backup(dst_con)
        finally:
            if dst_con is not None:
                dst_con.close()
            src_con.close()
        os.chmod(tmp_db, 0o600)
        for suf in ("-wal", "-shm"):
            stale = dst_conv / f"{cid}.db{suf}"
            if stale.exists():
                try:
                    stale.unlink()
                except OSError:
                    pass
        os.replace(tmp_db, dst_db)
    except (OSError, sqlite3.Error):
        try:
            if tmp_db.exists():
                tmp_db.unlink()
        except OSError:
            pass
        return False
    src_brain = src_root / "brain" / cid
    if src_brain.is_dir() and not src_brain.is_symlink():
        try:
            _copy_tree_safe(src_brain, dst_root / "brain" / cid)
        except OSError:
            pass  # Brain artifacts are best-effort; the SQLite trajectory DB is authoritative for session/resume.
    return True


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
        status = subprocess.run(["agy", "login", "--status"], env=profile_env(home), timeout=12,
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
            ok, detected = login_status(home)
            if ok:
                agent._profile_keys[home] = detected
                stamps[home] = stamp
                key = detected
            else:
                # Transient CLI timeout/error: retain any prior known key and retry on the next turn.
                key = agent._profile_keys.get(home)
        else:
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


def select_profile(agent: Any, *, skip_homes: set[str] | None = None) -> tuple[str | None, float | None]:
    """Choose an available profile, or the earliest reset across verified exhausted accounts."""
    homes = agent.cfg.get("agy_homes", [""])
    if "agy_homes" in agent.cfg and (
            not isinstance(homes, list) or not homes
            or not all(isinstance(h, str) and os.path.isabs(h) and os.path.isdir(h) for h in homes)):
        raise AntigravityError("agy_homes must list existing absolute profile directories.")
    skipped = skip_homes or set()
    resets = []
    unknown = None
    for home, key, cached in _profiles(agent, homes):
        if home in skipped:
            _, recorded = agent.agy_balances.get(home, ("exhausted", cached))
            resets.append(recorded or cached)
            continue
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
        if not empty:
            cooldowns.clear(key)
            return home, None
        cooldowns.save(key, until)
        resets.append(until)
    if unknown:
        raise unknown
    # A missing reset on one account must not delay a known, earlier reset on another.
    return None, min((t or time.time() + 1800 for t in resets), default=None)


def _google_credits_disabled(agent: Any, home: str, settings_path: Path, stamp: int | None) -> bool:
    """Confirm Google AI credits are disabled for *home*, avoiding extra CLI boots when settings.json states it."""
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
    # Compact Neon sessions omit the normal Freehand user instructions and skill list.
    if agent.cfg.get("project_instructions") is not False and shutil.which("freehand-worker"):
        parts.append(
            "## Delegated research\n"
            "When delegating substantial research, audits, implementation or long tests, use freehand-worker "
            "--interactive with an authorised backend, saved brief and separate worktree per worker. Verify and "
            "report each independent tmux session and Freehand session ID. Native define_subagent / invoke_subagent "
            "children can be cancelled with this coordinator; reserve them for short, disposable read-only checks. "
            "If the launcher fails, report it rather than substituting native children. Workers must not delegate "
            "further unless explicitly authorised."
        )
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
                raw_img = block.get("image_url")
                url = raw_img.get("url") if isinstance(raw_img, dict) else raw_img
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


MAX_HANDOFF_CHARS = 48_000


def _recent_agy_tools(session_dir: Path | None, limit: int = 30) -> list[dict[str, Any]]:
    """Read lightweight agy_tool step metadata since the last OpenRouter turn (never raw tool output)."""
    if session_dir is None:
        return []
    path = session_dir / "log" / "journal.jsonl"
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    tools: list[dict[str, Any]] = []
    for raw in lines:
        if not raw.strip():
            continue
        try:
            ev = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        kind = ev.get("kind")
        if kind == "model_call" and ev.get("billing") == "openrouter":
            tools.clear()
        elif kind == "agy_tool":
            tools.append(ev)
    return tools[-limit:]


def _format_agy_tools_summary(tools: list[dict[str, Any]], max_chars: int = 3200) -> str:
    if not tools:
        return ""
    lines: list[str] = []
    total = 0
    for ev in tools:
        tk = str(ev.get("tool_kind") or "other")
        title = " ".join(str(ev.get("title") or "Tool").split())[:140]
        paths = [str(p) for p in (ev.get("paths") or []) if p][:4]
        cmd = " ".join(str(ev.get("command") or "").split())[:160]
        status = str(ev.get("status") or "completed")
        parts = [f"- [{tk}] {neon_acp.tool_label(title, paths)}"]
        if cmd and cmd not in title:
            parts.append(f" · `$ {cmd}`")
        if status not in ("completed", "in_progress", "pending"):
            parts.append(f" ({status})")
        line = "".join(parts)
        if total + len(line) + 1 > max_chars:
            lines.append(f"- … ({len(tools) - len(lines)} more Antigravity tool step(s) omitted)")
            break
        lines.append(line)
        total += len(line) + 1
    return "\n".join(lines)


def _has_full_context(items: list[dict[str, Any]]) -> bool:
    for item in items[:3]:
        if isinstance(item, dict) and item.get("role") == "user":
            txt = _item_text(item)
            if "<user_instructions" in txt or "<skills>" in txt:
                return True
    return False


def openrouter_system_addon(agent: Any) -> str:
    """System-prompt supplement for OpenRouter fallback turns on Neon: restores user instructions/skills/MCP
    omitted by compact Turn-1 context and summarizes prior Antigravity work without mutating transcript.json."""
    if route(agent.cfg) != "neon":
        return ""
    cached = getattr(agent, "_or_addon", None)
    if cached is not None:
        return cached
    parts: list[str] = []
    if not _has_full_context(agent.items):
        try:
            from freehand import session as _session
            has_mcp_note = any(isinstance(it, dict) and it.get("role") == "user" and "freehand mcp" in _item_text(it)
                               for it in agent.items[:3])
            addon = _session.fallback_context_addon(
                Path(agent.cfg["workdir"]),
                project=agent.cfg.get("project_instructions", True) is not False,
                include_mcp=not has_mcp_note,
            )
            if addon:
                parts.append(addon)
        except Exception:  # noqa: BLE001
            pass
    tools = _recent_agy_tools(getattr(agent, "h", None))
    had_agy = bool(tools or agent.meta.get("antigravity_prev") or agent.meta.get("antigravity"))
    if had_agy:
        handoff = [
            "## Handoff from Antigravity",
            "Earlier turns in this session ran through Antigravity's native agent. This turn runs on OpenRouter "
            "with Freehand's single `bash` tool — use `bash` rather than Antigravity-specific tool names "
            "(`read_file`, `edit_file`, `run_command`).",
        ]
        summary = _format_agy_tools_summary(tools)
        if summary:
            handoff.append("Recent Antigravity tool actions:\n" + summary)
        parts.append("\n\n".join(handoff))
    result = "\n\n".join(parts)
    agent._or_addon = result
    return result


def _summarize_tool_call(tc: dict[str, Any], result_text: str) -> str:
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
    name = str(fn.get("name") or "tool")
    raw_args = fn.get("arguments")
    args: dict[str, Any] = {}
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                args = parsed
        except ValueError:
            pass
    elif isinstance(raw_args, dict):
        args = raw_args
    status = ""
    if result_text:
        tail = result_text.strip().splitlines()[-1] if result_text.strip() else ""
        if tail.startswith("[exit ") or tail.startswith("[killed"):
            status = " " + tail
        elif "error" in tail.lower() or "failed" in tail.lower():
            status = " (failed)"
        else:
            status = " (ok)"
    if name == "bash":
        desc = " ".join(str(args.get("description") or "").split())[:100]
        cmd = " ".join(str(args.get("command") or "").split())[:140]
        body = f'{desc}: `{cmd}`' if desc and cmd else (f'`{cmd}`' if cmd else desc or "command")
        return f"bash {body}{status}"
    if name == "apply_patch":
        patch = str(args.get("patch") or args.get("input") or "")
        files = re.findall(r"^\*\*\* (?:Update|Add|Delete) File: (.+)$", patch, re.M)
        if files:
            shown = ", ".join(f.strip() for f in files[:4])
            extra = f" +{len(files) - 4}" if len(files) > 4 else ""
            return f"apply_patch ({shown}{extra}){status}"
        return f"apply_patch{status}"
    return f"{name}{status}"


def _format_history_turns(history: list[dict], *, max_chars: int = MAX_HANDOFF_CHARS) -> str:
    """Format Chat-format conversation history cleanly as readable Markdown, including OpenRouter tool summaries."""
    tool_results: dict[str, str] = {}
    for item in history:
        if isinstance(item, dict) and item.get("role") == "tool" and item.get("tool_call_id"):
            tool_results[str(item["tool_call_id"])] = _item_text(item)
    entries: list[str] = []
    pending_tools: list[str] = []
    for item in history:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        if role == "user":
            if pending_tools:
                entries.append("### Assistant\n[Tools run: " + "; ".join(pending_tools[:12]) + "]")
                pending_tools.clear()
            text = _item_text(item).strip()
            if text:
                entries.append(f"### User\n{text}")
        elif role == "assistant":
            calls = item.get("tool_calls") or []
            for tc in calls:
                if isinstance(tc, dict):
                    cid = str(tc.get("id") or "")
                    pending_tools.append(_summarize_tool_call(tc, tool_results.get(cid, "")))
            text = _item_text(item).strip()
            if text:
                block = "### Assistant\n"
                if pending_tools:
                    shown = pending_tools[:12]
                    more = f" (+{len(pending_tools) - 12} more)" if len(pending_tools) > 12 else ""
                    block += "[Tools run: " + "; ".join(shown) + more + "]\n\n"
                    pending_tools.clear()
                block += text
                entries.append(block)
    if pending_tools:
        shown = pending_tools[:12]
        more = f" (+{len(pending_tools) - 12} more)" if len(pending_tools) > 12 else ""
        entries.append("### Assistant\n[Tools run: " + "; ".join(shown) + more + "]")
    if not entries:
        return ""
    joined = "\n\n".join(entries)
    if len(joined) <= max_chars or len(entries) <= 2:
        return joined[:max_chars]
    # Keep the original request and as many newest turns as fit within max_chars.
    head = entries[0][: max_chars // 4]
    tail: list[str] = []
    budget = max_chars - len(head) - 120
    used = 0
    for entry in reversed(entries[1:]):
        chunk = entry if len(entry) <= budget else entry[-budget:]
        if used + len(chunk) + 2 > budget and tail:
            break
        tail.append(chunk)
        used += len(chunk) + 2
        if used >= budget:
            break
    tail.reverse()
    omitted = len(entries) - 1 - len(tail)
    marker = f"\n\n[... {omitted} earlier turn(s) omitted for length ...]\n\n" if omitted > 0 else "\n\n"
    return head + marker + "\n\n".join(tail)


def _handoff_prefix(history: list[dict], *, session_dir: Path | None = None,
                    prev_home: str | None = None, new_home: str | None = None) -> str:
    body = _format_history_turns(history)
    if not body:
        return ""
    extra = ""
    if prev_home is not None and new_home is not None and prev_home != new_home:
        summary = _format_agy_tools_summary(_recent_agy_tools(session_dir), max_chars=2400)
        if summary:
            extra = "\n\nRecent workspace actions from the previous Antigravity profile:\n" + summary
    return f"Previous conversation (for context):\n\n{body}{extra}\n\nCurrent request:"


def _openrouter_delta_prefix(delta_items: list[dict]) -> str:
    body = _format_history_turns(delta_items, max_chars=24_000)
    if not body:
        return ""
    return (
        "[harness] Intervening turn(s) ran via OpenRouter while Antigravity quota was unavailable:\n\n"
        f"{body}\n\n"
        "Now continuing on Antigravity. Current request:"
    )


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
    if exc.quota_exhausted and exc.mutated:
        return (f"{text} Quota was hit after workspace actions had already started. "
                "Inspect the workspace before retrying; no task was replayed.")
    return f"{text} Check the workspace before retrying. No task was replayed."


def _pre_dispatch_setup_failure(exc: BaseException, agent: Any = None) -> bool:
    """Return whether an ACP failure proves that no prompt or workspace action was dispatched."""
    evidence = getattr(agent, "_acp_prompt_evidence", {}) if agent is not None else {}
    if not isinstance(evidence, dict):
        evidence = {}
    dispatched = bool(
        getattr(exc, "prompt_dispatched", False)
        or getattr(agent, "_acp_prompt_dispatched", False)
        or evidence.get("prompt_dispatched", False)
    )
    mutated = bool(getattr(exc, "mutated", False) or evidence.get("mutated", False))
    tools = getattr(exc, "tools", None) or evidence.get("tools")
    partial_text = getattr(exc, "partial_text", "") or evidence.get("partial_text", "")
    return (
        getattr(exc, "setup_rejected", False) is True
        and not dispatched
        and not mutated
        and not getattr(exc, "disconnected", False)
        and not getattr(exc, "timed_out", False)
        and not getattr(exc, "quota_exhausted", False)
        and not tools
        and not partial_text
        and not getattr(exc, "has_children", False)
        and not evidence.get("has_children", False)
        and not getattr(exc, "has_wakes", False)
        and not evidence.get("has_wakes", False)
        and not getattr(exc, "has_chats", False)
        and not evidence.get("has_chats", False)
    )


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
    sandbox = agent.cfg.get("agy_sandbox", False) is True
    yolo = agent.cfg.get("agy_yolo", True) is not False
    # Freehand keeps MCP behind `freehand mcp` in bash by default; opt in with agy_forward_mcp=true to forward via ACP.
    mcp_servers, mcp_key = _mcp_servers_for_acp() if agent.cfg.get("agy_forward_mcp") is True else ([], "")
    identity = neon_acp.WorkerKey(home, agent._profile_keys.get(home), agent.cfg["workdir"], stamp, sandbox, yolo,
                                  mcp_key)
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
    except neon_acp.SessionUnavailable as exc:
        # Only a failure proven before dispatch may start a fresh session. Exception subtype alone is not evidence.
        if fallback_blocks is None or not _pre_dispatch_setup_failure(exc, agent):
            if fallback_blocks is None:
                raise AntigravityError(
                    "Antigravity could not resume the saved session. Check the workspace before retrying. "
                    "No task was replayed."
                ) from exc
            raise AntigravityError(_format_protocol_error(exc)) from exc
        neon_acp.close(agent)
        return neon_acp.run(agent, env, identity, None, fallback_blocks, model=model, mode=mode,
                            mcp_servers=mcp_servers, system_append=sys_append)


def _has_agy_conversation_db(home: str, cid: Any) -> bool:
    if not isinstance(cid, str) or cid in (".", "..") or not _SAFE_CID.fullmatch(cid):
        return False
    db = _agy_data_dir(home) / "conversations" / f"{cid}.db"
    return not db.is_symlink() and db.is_file()


def _agy_db_stamp(home: str, cid: Any) -> tuple[int, int] | None:
    if not isinstance(cid, str) or cid in (".", "..") or not _SAFE_CID.fullmatch(cid):
        return None
    conv_dir = _agy_data_dir(home) / "conversations"
    db = conv_dir / f"{cid}.db"
    if conv_dir.is_symlink() or db.is_symlink() or not db.is_file():
        return None
    try:
        st = db.stat()
        wal = conv_dir / f"{cid}.db-wal"
        if not wal.is_symlink() and wal.is_file():
            wst = wal.stat()
            return (max(st.st_mtime_ns, wst.st_mtime_ns), st.st_size + wst.st_size)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _parse_banner_reset(match: re.Match[str] | None) -> float | None:
    if not match:
        return None
    total = 0
    for amount, unit in re.findall(r"(\d+)([dhms])", match.group(1)):
        total += int(amount) * _BANNER_UNIT_S[unit]
    return cooldowns.deadline(time.time() + total) if total > 0 else None


def _midturn_continue_blocks() -> list[dict[str, Any]]:
    return [{
        "type": "text",
        "text": (
            "Continue from where the previous Antigravity subscription profile reached its quota limit mid-turn. "
            "Your earlier steps and tool results are in the conversation above; do not repeat already-completed "
            "workspace changes."
        ),
    }]


def _midturn_resume_blocks(reason: str) -> list[dict[str, Any]]:
    return [{
        "type": "text",
        "text": (
            f"Continue from where the Antigravity ACP stream {reason} mid-turn. "
            "Your earlier steps, tool calls, and results are preserved in the conversation above; "
            "do not repeat already-completed workspace changes or external actions."
        ),
    }]


def _record_agy_tools(agent: Any, tools: list[dict[str, Any]] | None) -> None:
    for tool in tools or []:
        logical_id = tool.get("_acp_id") if isinstance(tool.get("_acp_id"), str) else None
        if not isinstance(logical_id, str) or not logical_id:
            # Legacy results have no stable ACP identity; each replay is a distinct journal record.
            agent.journal("agy_tool", title=tool.get("title", "Tool"),
                          tool_kind=tool.get("tool_kind", "other"), status=tool.get("status", "completed"),
                          paths=tool.get("paths") or [],
                          **({"command": tool["command"]} if tool.get("command") else {}),
                          **({"diff": tool["diff"]} if tool.get("diff") else {}))
            continue
        try:
            neon_acp._journal_tool(agent, logical_id, tool, logical_id=logical_id)
        except Exception:
            agent._acp_persistence_failed = True
            raise
        else:
            # A successful explicit replay clears only the marker for this logical call.
            failed = getattr(agent, "_acp_failed_tool_ids", None)
            if isinstance(failed, set):
                failed.discard(logical_id)
            if not failed:
                agent._acp_persistence_failed = False
                agent._acp_persistence_error = None


def _merge_wakes(dest: list[tuple[str, Path]], incoming: list[tuple[str, Path]] | None) -> None:
    seen = {receipt for _, receipt in dest}
    for item in incoming or ():
        if item[1] not in seen:
            dest.append(item)
            seen.add(item[1])


def _save_agy_conversation(agent: Any, home: str, cid: str) -> None:
    if not _has_agy_conversation_db(home, cid):
        return
    key = agent._profile_keys.get(home)
    agent.meta["antigravity"] = {
        "id": cid,
        "home": home,
        "account": key.name if key else None,
        "prefix": _fingerprint(agent, home, agent.items),
        "len": len(agent.items),
    }
    agent.save_meta()


def _record_midturn_exhaustion(agent: Any, home: str, *, reset_hint: float | None = None) -> bool:
    """Re-verify a profile after a quota error and record a cooldown so select_profile moves on."""
    key = agent._profile_keys.get(home)
    until: float | None = None
    confirmed = False
    try:
        details = gemini_quota_details(_run(agent, ["usage", "--json"], home=home))
        if hasattr(agent, "agy_windows"):
            agent.agy_windows[home] = details["windows"]
        if details["empty"]:
            confirmed = True
            until = details["reset"]
    except AntigravityError:
        pass
    if until is None:
        if confirmed and reset_hint:
            until = reset_hint
        elif reset_hint:
            # Cap unconfirmed banner hints so an API lag does not lock out a profile for days.
            until = min(reset_hint, time.time() + 1800)
        else:
            until = time.time() + 300
    agent.agy_balances[home] = ("exhausted", until)
    cooldowns.save(key, until)
    return confirmed


def neon(agent: Any) -> str | None:
    """Delegate a complete turn to Antigravity. Only a preflight or pre-mutation quota zero selects OpenRouter."""
    if agent.cfg.get("project_instructions") is False and not _is_no_project_workspace(agent):
        raise AntigravityError("Use a trusted project to run Antigravity's own agent and tools.")
    if not agent.items or agent.items[-1].get("role") != "user":
        raise AntigravityError("Antigravity needs a new user message.")
    transport = agent.cfg.get("agy_transport", "acp")
    if transport not in ("acp", "print"):
        raise AntigravityError("Choose acp or print for agy_transport.")
    effort = agent.cfg.get("reasoning_effort") or "high"
    model = agent.cfg["model"]
    efforts = AGY_EFFORTS[model]
    if effort not in efforts:
        raise AntigravityError(f"Choose {', '.join(efforts[:-1])} or {efforts[-1]} for Antigravity {model}.")
    model_id = model.removeprefix("google/") + "-" + effort
    raw_mode = agent.cfg.get("agy_mode")
    yolo = agent.cfg.get("agy_yolo", True) is not False
    if raw_mode:
        mode = str(raw_mode)
        if mode not in VALID_AGY_MODES:
            raise AntigravityError(f"Choose one of {', '.join(VALID_AGY_MODES)} for agy_mode.")
    else:
        # Never send session/set_mode("auto") when yolo is active; leave --dangerously-skip-permissions in effect.
        mode = "" if yolo else "auto"
    if transport == "acp":
        # Only invalidate profiles whose token metadata isn't trackable on disk (e.g. OS keychain).
        for home in list(agent._profile_keys):
            if _token_stamp(home) is None:
                agent._profile_keys.pop(home, None)
    else:
        neon_acp.close(agent)
    last_item = agent.items[-1]
    history = agent.items[:-1]
    if transport == "print":
        message = last_item.get("content")
        if not isinstance(message, str) or any(isinstance(item.get("content"), list) for item in history):
            raise AntigravityError("Antigravity print mode accepts text only. Use ACP transport or OpenRouter for "
                                   "images.")

    previous = agent.meta.get("antigravity", {})
    prev_saved = agent.meta.get("antigravity_prev", {})
    rolled_homes: set[str] = set()
    banner_unconfirmed_homes: set[str] = set()
    continue_from: tuple[str, str] | None = None
    continue_reason: str = "quota"
    transient_recoveries = 0
    pending_home: str | None = None
    prior_reply_parts: list[str] = []
    prior_wakes: list[tuple[str, Path]] = []
    prior_chats: list[tuple[str, list[tuple[str, bytes]], str]] = []
    turn_counted = False

    def _peek_profile() -> str | None:
        try:
            nxt, _ = select_profile(agent, skip_homes=rolled_homes)
            return nxt
        except AntigravityError:
            return None

    while True:
        if pending_home is not None:
            home, pending_home = pending_home, None
        else:
            while True:
                agent.agy_checking = True
                agent.notify_route()
                home, reset = select_profile(agent, skip_homes=rolled_homes)
                agent.agy_checking = False
                if home is not None:
                    break
                neon_acp.close(agent)
                if continue_from is not None:
                    if not credits_enabled(agent.cfg):
                        if not agent.wait_or_fallback("Antigravity Gemini", reset):
                            rolled_homes.clear()
                            banner_unconfirmed_homes.clear()
                            agent._profile_keys.clear()
                            if hasattr(agent, "_profile_stamps"):
                                agent._profile_stamps.clear()
                            continue
                    _save_agy_conversation(agent, continue_from[0], continue_from[1])
                    raise AntigravityError(
                        "All Antigravity profiles reached quota mid-turn after workspace actions had already "
                        "started. Check the workspace before continuing; no task was replayed on OpenRouter."
                    )
                if banner_unconfirmed_homes and credits_enabled(agent.cfg):
                    raise AntigravityError(
                        "Antigravity reported quota reached, but exhaustion could not be verified across all "
                        "profiles. Check `agy usage --json` before retrying; no paid request was sent."
                    )
                if agent.wait_or_fallback("Antigravity Gemini", reset):
                    if previous.get("id") and previous.get("home") is not None and not prev_saved:
                        agent.meta["antigravity_prev"] = dict(previous)
                    agent.meta.pop("antigravity", None)
                    agent.save_meta()
                    return None
                rolled_homes.clear()
                banner_unconfirmed_homes.clear()
                agent._profile_keys.clear()  # A sign-in could have changed during a multi-day wait.
                if hasattr(agent, "_profile_stamps"):
                    agent._profile_stamps.clear()

        agent.agy_home = home
        agent.notify_route()
        resume: str | None = None
        fork_from: str | None = None
        extra_prefix = ""
        cross_profile = False

        if continue_from is not None:
            src_home, cid = continue_from
            if src_home != home:
                neon_acp.close(agent)
                if not _sync_agy_conversation(src_home, home, cid):
                    _save_agy_conversation(agent, src_home, cid)
                    raise AntigravityError(
                        "Antigravity hit quota mid-turn and could not sync the conversation to another profile. "
                        "Check the workspace before retrying. No task was replayed."
                    )
                cross_profile = True
            resume = cid
            if cross_profile:
                agent.journal("agy_profile_switch", resumed=True, midturn=True)
        else:
            def _matches_record(rec: dict, slice_items: list, *, session_dir: str | None = None) -> bool:
                rec_home = rec.get("home")
                if rec_home == home:
                    return rec.get("prefix") == _fingerprint(agent, home, slice_items, session_dir=session_dir)
                acct = rec["account"] if "account" in rec else _UNSET
                return rec.get("prefix") == _fingerprint(agent, str(rec_home or ""), slice_items,
                                                         session_dir=session_dir, account_name=acct)

            def _adopt_state(rec: dict, cid: str) -> bool:
                nonlocal cross_profile
                rec_home = rec.get("home")
                if rec_home == home:
                    return True
                if transport != "acp" or rec_home is None:
                    return False
                # Flush the source profile's worker before snapshotting its conversation SQLite DB.
                neon_acp.close(agent)
                if _sync_agy_conversation(str(rec_home), home, cid):
                    cross_profile = True
                    return True
                return False

            if previous.get("id") and (previous.get("home") == home or transport == "acp"):
                saved_len = previous.get("len")
                if _matches_record(previous, history) and _adopt_state(previous, previous["id"]):
                    resume = previous["id"]
                elif (isinstance(saved_len, int) and 0 <= saved_len < len(history)
                      and _matches_record(previous, history[:saved_len])
                      and all(isinstance(it, dict) and it.get("role") == "user" and isinstance(it.get("content"), str)
                              for it in history[saved_len:])
                      and _adopt_state(previous, previous["id"])):
                    # Preserve the live ACP session across !command shared outputs and /undo [harness] notes.
                    resume = previous["id"]
                    extra_prefix = "\n\n".join(it["content"] for it in history[saved_len:])
            elif (transport == "acp" and prev_saved.get("id")
                  and isinstance(prev_saved.get("len"), int) and 0 <= prev_saved["len"] < len(history)
                  and _matches_record(prev_saved, history[:prev_saved["len"]])
                  and _adopt_state(prev_saved, prev_saved["id"])):
                # Warm return after one or more intervening OpenRouter turns (same or cycled agy profile).
                resume = prev_saved["id"]
                extra_prefix = _openrouter_delta_prefix(history[prev_saved["len"]:])
            if (resume is None and transport == "acp"
                    and previous.get("fork_from") and previous.get("fork_prefix")
                    and _matches_record({"home": previous.get("home"), "prefix": previous.get("fork_prefix"),
                                         **({"account": previous["account"]} if "account" in previous else {})},
                                        history, session_dir=previous.get("fork_dir"))
                    and _adopt_state(previous, previous["fork_from"])):
                fork_from = previous["fork_from"]

            if cross_profile:
                agent.journal("agy_profile_switch", resumed=bool(resume or fork_from))

        handoff = ("" if continue_from is not None else
                   _handoff_prefix(history, session_dir=getattr(agent, "h", None),
                                   prev_home=previous.get("home") or prev_saved.get("home"), new_home=home))
        args = ["--input-format", "stream-json", "--output-format", "stream-json", "--disable-slash-commands",
                "--model", model_id, "--settings", '{"useG1Credits":false}']
        if agent.cfg.get("agy_yolo", True) is not False:
            args.append("--dangerously-skip-permissions")
        if resume:
            args.extend(["--conversation", resume])
        if not turn_counted:
            agent.meta["turn"] += 1
            turn_counted = True
        agent.meta.pop("antigravity", None)
        agent.save_meta()  # an interrupted external turn may already have changed its conversation
        while agent.tools_gate is not None and not agent.tools_gate.wait(0.2):
            agent._check_cancel()
        start = time.monotonic()
        # Antigravity owns its entire tool loop; the native prompt is our only pre-yield boundary.
        check = getattr(agent, "mission_check", None)
        hint = check() if check and continue_from is None and transport != "acp" else ""
        if hint:
            handoff = (handoff + "\n\n" + hint).strip()
            extra_prefix = (extra_prefix + "\n\n" + hint).strip()
        if transport == "acp":
            if continue_from is not None:
                blocks = (_midturn_continue_blocks() if continue_reason == "quota"
                          else _midturn_resume_blocks(continue_reason))
                fallback_blocks = None  # Never fall back to session/new after workspace actions started.
            else:
                prefix = extra_prefix if (resume or fork_from) else handoff
                blocks = _acp_blocks(last_item, prefix=prefix)
                fallback_blocks = _acp_blocks(last_item, prefix=handoff) if (resume or fork_from) else None
            pre_db_stamp = _agy_db_stamp(home, resume) if resume else None
            try:
                result = _acp(agent, home, model_id, mode, resume, fork_from, blocks, fallback_blocks=fallback_blocks)
            except neon_acp.ProtocolError as exc:
                cid = exc.conversation_id or (continue_from[1] if continue_from else "")
                post_db_stamp = _agy_db_stamp(home, cid)
                db_updated = post_db_stamp is not None and (pre_db_stamp is None or post_db_stamp != pre_db_stamp)
                if exc.quota_exhausted and home not in rolled_homes:
                    neon_acp.close(agent)
                    rolled_homes.add(home)
                    confirmed = _record_midturn_exhaustion(agent, home)
                    # An RPC quota response is authoritative; other phrases need a fresh usage check after dispatch.
                    has_terminal_tool = bool(
                        getattr(exc, "has_terminal_tool", False) or any(
                            tool.get("status") in neon_acp.TERMINAL_STATUSES for tool in exc.tools or ()
                        )
                    )
                    quota_action_allowed = (
                        exc.code in (429, -32029)
                        or not exc.prompt_dispatched
                        or confirmed
                    )
                    if (not exc.mutated and not has_terminal_tool and not exc.has_children
                            and not exc.has_wakes and continue_from is None and quota_action_allowed):
                        agent.observe("transport_fallback",
                                      message="Antigravity profile hit quota before making workspace changes; "
                                              "checking remaining profiles.")
                        continue
                    # Native SQLite DB continuation never replays completed steps or steered wakes;
                    # when a wake was steered, require an observed DB write before resuming elsewhere.
                    can_continue_db = (
                        quota_action_allowed
                        and not exc.has_running_child
                        and not exc.has_chats
                        and _has_agy_conversation_db(home, cid)
                        and (not exc.has_wakes or db_updated)
                    )
                    if can_continue_db:
                        _record_agy_tools(agent, exc.tools)
                        nxt = _peek_profile()
                        if nxt is not None:
                            if exc.partial_text:
                                prior_reply_parts.append(exc.partial_text)
                            _merge_wakes(prior_wakes, exc.wakes)
                            prior_chats.extend(exc.chats)
                            continue_from = (home, cid)
                            continue_reason = "quota"
                            pending_home = nxt
                            agent.observe("transport_fallback",
                                          message="Antigravity profile hit quota mid-turn; switching to another "
                                                  "profile to continue.",
                                          preserve_output=True)
                            continue
                        if not credits_enabled(agent.cfg):
                            if exc.partial_text:
                                prior_reply_parts.append(exc.partial_text)
                            _merge_wakes(prior_wakes, exc.wakes)
                            prior_chats.extend(exc.chats)
                            continue_from = (home, cid)
                            continue_reason = "quota"
                            continue
                    if _has_agy_conversation_db(home, cid) and (db_updated or exc.mutated or continue_from is not None):
                        _save_agy_conversation(agent, home, cid)
                turn_persisted = (
                    post_db_stamp is not None
                    and (db_updated
                         or (not exc.has_wakes
                             and (exc.mutated or bool(exc.partial_text) or continue_from is not None)))
                )
                if ((exc.timed_out or exc.disconnected) and not exc.quota_exhausted
                        and turn_persisted and not exc.has_chats):
                    try:
                        _record_agy_tools(agent, exc.tools)
                    except Exception:
                        # Recovery persistence is best effort and must not replace the transport failure.
                        agent._acp_persistence_failed = True
                        raise AntigravityError(_format_protocol_error(exc)) from None
                    reason_label = "timed out" if exc.timed_out else "disconnected"
                    if transient_recoveries < 1 and not exc.has_running_child:
                        transient_recoveries += 1
                        neon_acp.close(agent)
                        if exc.partial_text:
                            prior_reply_parts.append(exc.partial_text)
                        _merge_wakes(prior_wakes, exc.wakes)
                        prior_chats.extend(exc.chats)
                        continue_from = (home, cid)
                        continue_reason = reason_label
                        pending_home = home
                        agent.journal("agy_acp_recover", reason=reason_label, conversation_id=cid)
                        agent.observe("transport_fallback",
                                      message=f"Antigravity ACP {reason_label} mid-turn; resuming saved "
                                              "conversation without replaying completed steps.",
                                      preserve_output=True)
                        continue
                    _save_agy_conversation(agent, home, cid)
                setup_rejected = (
                    _pre_dispatch_setup_failure(exc, agent)
                    and not agent._acp_persistence_failed
                    and not exc.disconnected and not exc.timed_out
                )
                if (cross_profile and setup_rejected and not exc.mutated and not exc.has_chats
                    and continue_from is None and fallback_blocks is not None):
                    # Cross-profile trajectory rejected before any workspace mutation: start fresh with handoff.
                    neon_acp.close(agent)
                    agent.observe("transport_fallback",
                                  message="Cross-profile resume was not accepted; starting a fresh session with "
                                          "conversation context.")
                    try:
                        result = _acp(agent, home, model_id, mode, None, None, fallback_blocks)
                    except neon_acp.ProtocolError as exc2:
                        raise AntigravityError(_format_protocol_error(exc2)) from None
                else:
                    raise AntigravityError(_format_protocol_error(exc)) from None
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
        # Antigravity turnUsage reports uncached inputTokens separately from cachedReadTokens; Freehand expects total.
        total_in = (raw_in + cached) if isinstance(raw_in, int) else (cached or None)
        # ACP sometimes sends a terminal quota banner followed by end_turn. It is not a successful reply;
        # record exhaustion and continue on another subscription profile when safe, never spending paid credits
        # without an authoritative zero from `agy usage --json`.
        quota_banner = _QUOTA_BANNER_RE.search(reply) if transport in ("acp", "print") else None
        agent.account({"model": model_id, "status": "incomplete" if quota_banner else "completed",
                       "_latency_s": time.monotonic() - start,
                       "usage": {"input_tokens": total_in, "output_tokens": usage.get("output_tokens"),
                                 "context_tokens": usage.get("context_used"),
                                 "input_tokens_details": {"cached_tokens": cached if cached else None},
                                 "output_tokens_details": {"reasoning_tokens": usage.get("thinking_tokens")},
                                 "cost_usd": 0.0}})
        _record_agy_tools(agent, result.get("tools"))
        if quota_banner:
            neon_acp.close(agent)
            banner_reset = _parse_banner_reset(quota_banner)
            pre_text = reply[:quota_banner.start()].strip()
            rolled_homes.add(home)
            confirmed = _record_midturn_exhaustion(agent, home, reset_hint=banner_reset)
            if not confirmed:
                banner_unconfirmed_homes.add(home)
            cid = result.get("conversation_id") or (continue_from[1] if continue_from else "")
            mutated = bool(result.get("mutated"))
            has_children = bool(result.get("has_children"))
            has_running_child = bool(result.get("has_running_child"))
            has_wakes = bool(result.get("has_wakes") or result.get("wakes"))
            has_chats = bool(result.get("has_chats") or result.get("chats"))
            has_terminal_tool = bool(
                result.get("has_terminal_tool") or any(
                    tool.get("status") in neon_acp.TERMINAL_STATUSES for tool in result.get("tools") or ()
                )
            )
            if (transport == "acp" and not mutated and not has_terminal_tool
                    and not has_children and not has_wakes and not has_chats and continue_from is None):
                nxt = _peek_profile()
                if nxt is not None:
                    pending_home = nxt
                    agent.observe("transport_fallback",
                                  message="Antigravity profile hit quota before making workspace changes; "
                                          "switching to another profile.")
                    continue
                if not banner_unconfirmed_homes or not credits_enabled(agent.cfg):
                    agent.observe("transport_fallback",
                                  message="Antigravity profile hit quota before making workspace changes; "
                                          "checking remaining profiles.")
                    continue
            elif transport == "acp" and not has_running_child and not has_chats and _has_agy_conversation_db(home, cid):
                # Native SQLite DB continuation preserves already-processed steered wakes and tool steps
                # inside <cid>.db without replaying anything.
                nxt = _peek_profile()
                if nxt is not None:
                    if pre_text:
                        prior_reply_parts.append(pre_text)
                    _merge_wakes(prior_wakes, result.get("wakes"))
                    prior_chats.extend(result.get("chats") or [])
                    continue_from = (home, cid)
                    continue_reason = "quota"
                    pending_home = nxt
                    agent.observe("transport_fallback",
                                  message="Antigravity profile hit quota mid-turn; switching to another "
                                          "profile to continue.",
                                  preserve_output=True)
                    continue
                if not credits_enabled(agent.cfg):
                    if pre_text:
                        prior_reply_parts.append(pre_text)
                    _merge_wakes(prior_wakes, result.get("wakes"))
                    prior_chats.extend(result.get("chats") or [])
                    continue_from = (home, cid)
                    continue_reason = "quota"
                    continue
                _save_agy_conversation(agent, home, cid)
            elif transport == "acp" and _has_agy_conversation_db(home, cid):
                _save_agy_conversation(agent, home, cid)
            raise AntigravityError(f"{quota_banner.group().strip()} Check the workspace before retrying. "
                                   "No task was replayed.")
        break
    if prior_reply_parts:
        reply = "\n\n".join([*prior_reply_parts, reply])
    wakes = list(prior_wakes)
    chats = list({chat[2]: chat for chat in [*prior_chats, *(result.get("chats") or [])]}.values())
    if transport == "acp":
        _merge_wakes(wakes, result.get("wakes"))
    ordered = list(agent.acp_prompt_order)
    for item in [*wakes, *chats]:
        if not any(existing is item for _, existing in ordered):
            ordered.append(("wake" if len(item) == 2 else "chat", item))
    for lane, item in ordered:
        if lane == "chat" and item[2] in agent.acp_chat_committed:
            continue
        if lane == "wake":
            if item not in wakes:
                continue
            text, _ = item
            agent.items.append({"role": "user", "content": text})
            agent.journal("user", text=text, queued=True, steered=True, receipt="wake")
        else:
            if item not in chats:
                continue
            text, images, request_id = item
            parts = [{"type": "input_text", "text": text}]
            for _, data in images:
                mime = providers.image_mime(data)
                if mime:
                    parts.append({"type": "input_image",
                                  "image_url": f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}",
                                  "detail": "auto"})
            agent.items.append(agent.provider.user(parts))
            agent.journal("user", text=text, images=len(images), requestId=request_id, queued=True, steered=True,
                          receipt="chat")
    agent.items.append({"role": "assistant", "content": reply})
    agent.journal("assistant", text=reply)
    agent.edited_pending = False
    agent.meta.pop("antigravity_prev", None)
    cid = result.get("conversation_id")
    if isinstance(cid, str) and cid:
        key = agent._profile_keys.get(home)
        agent.meta["antigravity"] = {
            "id": cid,
            "home": home,
            "account": key.name if key else None,
            "prefix": _fingerprint(agent, home, agent.items),
            "len": len(agent.items),
        }
    agent.save_transcript()
    agent.save_meta()
    for _, _, request_id in chats:
        agent.acp_chats.pop(request_id, None)
        agent.acp_chat_attempted.discard(request_id)
        agent.acp_chat_acknowledged.discard(request_id)
    agent.observe("agy_chats_confirmed", request_ids=[chat[2] for chat in chats])
    agent.acp_prompt_order.clear()
    for _, receipt in wakes:
        try:
            receipt.unlink()
        except OSError:
            continue  # run_turn reports the surviving receipt, including after interruption or disconnect
        agent.acp_receipts.discard(receipt)
    return reply
