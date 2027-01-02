#!/usr/bin/env python3
"""Freehand runtime: one ReAct loop; the model decides everything else, including what stays in its context.

A run lives in a session directory, $FREEHAND_SESSION (default /freehand). Only transcript edits are adopted at run
time:

  prompt.md         system prompt; loaded once at startup
  config.json       runtime settings; loaded once at startup (each key documented in the file)
  task.md           the task statement (first user message)
  transcript.json   the input items sent to the model, rewritten after every turn; an edited file replaces the in-memory
                    transcript before the next call (reverted, with the error shown, if the API rejects it)
  src/              this code when the runtime is copied into a container; edits are not reloaded
  log/              journal.jsonl (every call/tool/note), harness.log, outputs/ (full tool outputs), result.md

The call trace (every request as sent, every outcome, every context edit: calltrace.py) is kept outside this tree, in
calltrace.trace_dir(root), where the model does not look for the context it removed.
  .state/           meta.json (counters, hashes), transcript.last_good.json, last_error.txt

Standard library only, Python 3.9+: the runtime is copied into task containers that only have a system python3.
"""
from __future__ import annotations

import base64
import contextlib
import errno
import getpass
import hashlib
import http.client
import json
import os
import random
import re
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

try:                                   # imported as freehand.runtime.agent
    from . import auth as _auth
    from . import providers as _providers
    from . import compaction as _compaction
    from . import subscriptions as _subs
    from . import progress as _progress
    from . import shellenv as _shellenv
    from . import calltrace as _trace
    from . import live_turn as _live_turn
except ImportError:                    # run as a script (container mode): its own directory holds the siblings
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import auth as _auth  # noqa: E402
    import providers as _providers  # noqa: E402
    import compaction as _compaction  # noqa: E402
    import subscriptions as _subs  # noqa: E402
    import progress as _progress  # noqa: E402
    import shellenv as _shellenv  # noqa: E402
    import calltrace as _trace  # noqa: E402
    import live_turn as _live_turn  # noqa: E402
# Re-exported: the stream helpers live with the providers.
StreamFailure, StreamInterrupted = _providers.StreamFailure, _providers.StreamInterrupted
iter_sse, read_stream = _providers.iter_sse, _providers.read_stream
image_mime = _providers.image_mime

VERSION = "0.1.5"
H = Path(os.environ.get("FREEHAND_SESSION", "/freehand"))
RUNTIME_DIR = Path(__file__).resolve().parent
RETRY_DELAY_S = 0.2
CONNECTION_RETRY_DELAY_S = 5.0
NETWORK_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, OSError)
# Error codes that retrying cannot fix (Sign in with ChatGPT errors-and-recovery, plus API quota exhaustion).
NON_RETRYABLE_CODES = {
    "subscription_sharing_usage_limit_exceeded", "subscription_sharing_user_not_eligible",
    "subscription_sharing_unsupported_capability", "subscription_sharing_route_not_supported",
    "subscription_sharing_invalid_user", "chatpass_v2_scope_not_authorized",
    "chatpass_v2_invalid_authorization_context", "insufficient_quota",
    "quota_exceeded", "usage_limit_reached", "billing_hard_limit_reached", "invalid_api_key",
    "authentication_error", "permission_error", "invalid_request_error", "context_length_exceeded",
    "model_not_found", "content_policy_violation",
}
USAGE_LIMIT_CODE = "subscription_sharing_usage_limit_exceeded"

def _per_million(inp: float, cached: float, write: float, out: float) -> dict[str, float]:
    return {"input": inp / 1e6, "cached_input": cached / 1e6, "cache_write": write / 1e6, "output": out / 1e6}


# USD per token, the prices the model sees in its status line; unknown models show no cost rather than a wrong one.
# Official standard rates (developers.openai.com/api/docs/pricing, read 2026-10-11): input, cached input, cache write,
# output. A request with more than LONG_CONTEXT_ABOVE input tokens is billed entirely at its "long" rates.
# Benchmark runs pin flat gpt-6-astra rates instead (integrations/harbor.py). Prices change: pricing_per_token
# in a session's config.json overrides this table.
LONG_CONTEXT_ABOVE = 272_000
PRICING: dict[str, dict[str, Any]] = {
    "gpt-6.2-astra": {**_per_million(8, 0.40, 10, 40), "long": _per_million(16, 0.80, 20, 60)},
    "gpt-6.2-sol": {**_per_million(2, 0.10, 2.50, 10), "long": _per_million(4, 0.20, 5, 15)},
    "gpt-6.1-sol": {**_per_million(2, 0.10, 2.50, 10), "long": _per_million(4, 0.20, 5, 15)},
    "gpt-6.1-terra": {**_per_million(1, 0.05, 1.25, 5), "long": _per_million(2, 0.10, 2.50, 7.50)},
    "gpt-6-astra": {**_per_million(10, 1, 12.50, 50), "long": _per_million(20, 2, 25, 75)},
    "gpt-6-sol": {**_per_million(2, 0.20, 2.50, 10), "long": _per_million(4, 0.40, 5, 15)},
    "gpt-6-luna": {**_per_million(0.10, 0.01, 0.125, 0.50), "long": _per_million(0.20, 0.02, 0.25, 0.75)},
    "gpt-5.6-sol": {**_per_million(4, 0.40, 5, 20), "long": _per_million(8, 0.80, 10, 30)},   # promotional price
    "gpt-5.6-terra": {**_per_million(2, 0.20, 2.50, 12), "long": _per_million(4, 0.40, 5, 18)},
    "gpt-5.6-luna": {**_per_million(0.20, 0.02, 0.25, 1.20), "long": _per_million(0.40, 0.04, 0.50, 1.80)},
    # Anthropic list prices (read 2026-10-06): input, cache read, 5-minute cache write, output.
    "claude-fable-5-2": _per_million(8, 0.20, 10, 40),
    "claude-fable-5-1": _per_million(10, 0.25, 12.50, 50),
    "claude-fable-5": _per_million(10, 1, 12.50, 50),
    "claude-opus-5-5": _per_million(4, 0.20, 5, 20),
    "claude-opus-5": _per_million(5, 0.50, 6.25, 25),
    "claude-opus-4-8": _per_million(5, 0.50, 6.25, 25),
    "claude-opus-4-7": _per_million(5, 0.50, 6.25, 25),
    "claude-opus-4-6": _per_million(5, 0.50, 6.25, 25),
    "claude-sonnet-4-6": _per_million(3, 0.30, 3.75, 15),
    "claude-sonnet-5-5": _per_million(2, 0.20, 2.50, 10),
    "claude-sonnet-5": _per_million(2, 0.20, 2.50, 10),
    "claude-haiku-5-5": {**_per_million(0.10, 0.01, 0.125, 0.50), "long": _per_million(0.50, 0.05, 0.625, 2.50),
                         "long_above": 100_000},
    "claude-haiku-4-5": _per_million(1, 0.10, 1.25, 5),
    "claude-sonnet-4-5": _per_million(3, 0.30, 3.75, 15),
    "claude-opus-4-5": _per_million(5, 0.50, 6.25, 25),
    # Google Gemini, DeepSeek, Moonshot/Kimi, Z.ai/GLM, MiniMax, xAI: input, cache read, cache write, output.
    "gemini-4-neon": _per_million(3.00, 0.15, 3.00, 15.00),
    "gemini-4-hydrogen": _per_million(1.50, 0.075, 1.50, 7.50),
    "gemini-4-carbon": _per_million(2.00, 0.10, 2.00, 10.00),
    "gemini-4-argon": _per_million(2.00, 0.10, 2.00, 10.00),
    "gemini-2.5-pro": {**_per_million(1.25, 0.125, 1.25, 10), "long": _per_million(2.50, 0.25, 2.50, 15),
                       "long_above": 200_000},
    "gemini-2.5-flash": _per_million(0.30, 0.03, 0.30, 2.50),
    "gemini-2.5-flash-lite": _per_million(0.10, 0.01, 0.10, 0.40),
    "deepseek-v4-pro": _per_million(0.66, 0.022, 0.66, 1.98),
    "deepseek-v4.1-flash": _per_million(0.15, 0.003, 0.15, 0.60),
    "deepseek-v4-flash": _per_million(0.15, 0.003, 0.15, 0.60),
    "deepseek-chat": _per_million(0.28, 0.028, 0.28, 0.42),
    "deepseek-reasoner": _per_million(0.28, 0.028, 0.28, 0.42),
    "kimi-k3.1-pro": _per_million(2.00, 0.20, 2.00, 10.00),
    "kimi-k3": _per_million(2.00, 0.20, 3.00, 10.00),
    "kimi-k2.7-code": _per_million(0.60, 0.10, 0.60, 3.50),
    "kimi-k2.6": _per_million(0.60, 0.10, 0.60, 3.00),
    "qwen3.8-max": _per_million(2.00, 0.25, 2.50, 6.00),
    "qwen3.8-flash": _per_million(0.15, 0.016, 0.20, 0.47),
    "glm-5.3": _per_million(1.40, 0.26, 1.40, 4.40),
    "glm-5": _per_million(1.00, 0.20, 1.00, 3.20),
    "glm-4.7": _per_million(0.60, 0.11, 0.60, 2.20),
    "minimax-m3": {**_per_million(0.30, 0.06, 0.30, 1.20), "long": _per_million(0.60, 0.12, 0.60, 2.40),
                   "long_above": 512_000},
    "minimax-m3.1-flash": _per_million(0.15, 0.015, 0.15, 0.60),
    "mistral-large-4": _per_million(0.70, 0.07, 0.70, 2.10),
    "gpt-oss-120b": _per_million(0.15, 0.075, 0.15, 0.60),
    "grok-4.7": {**_per_million(2.00, 0.50, 2.00, 6.00), "long": _per_million(4.00, 1.00, 4.00, 12.00),
                 "long_above": 200_000},
    "grok-4": _per_million(3.00, 0.75, 3.00, 15.00),
}


def cached_pricing(model: str) -> dict[str, Any] | None:
    """Per-token pricing from models.json (populated by `freehand models --sync`), when not in PRICING."""
    try:
        data = json.loads((_auth.home() / "models.json").read_text(encoding="utf-8"))
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, dict):
            return None
        bm = base_model(model)
        for key in (model, bm, bm.lower()):
            entry = models.get(key)
            if isinstance(entry, dict) and isinstance(entry.get("pricing"), dict):
                return entry["pricing"]
    except (OSError, ValueError):
        pass
    return None


def base_model(model: Any) -> str:
    """The model's own name without a gateway or provider prefix, for the built-in tables: gw-gpt-6-astra ->
    gpt-6-astra, deepseek/deepseek-reasoner -> deepseek-reasoner, my-gateway-claude-opus-5-5 -> claude-opus-5-5."""
    name = str(model or "").split("@", 1)[0]
    slug = name.rsplit("/", 1)[-1].split(":", 1)[0]
    low = slug.lower()
    if low in PRICING:
        return low
    for fam in ("claude-", "gemini-", "deepseek-", "kimi-", "qwen", "glm-", "minimax-", "grok-"):
        i = low.find(fam)
        if i >= 0:
            return low[i:]
    return max((k for k in PRICING if low.endswith("-" + k)), key=len, default=slug)

DEFAULT_CONFIG: dict[str, Any] = {
    "model": "gpt-6-astra",
    "api_base": "https://api.openai.com/v1",
    "provider": "openai-responses",
    "api_key_env": "OPENAI_API_KEY",
    "auth": "auto",
    "stream": True,
    "prompt_cache_key": True,
    "reasoning_effort": "high",
    "reasoning_summary": None,
    "service_tier": None,
    "progress_updates": False,
    "max_output_tokens": None,
    "parallel_tool_calls": True,
    "keep_reasoning_items": True,
    "compaction": dict(_compaction.DEFAULTS),
    "workdir": "/app",
    "bash_timeout_s": 120,
    "tool_output_max_chars": 40000,
    "image_max_bytes": 4000000,
    "status_line": True,
    "max_turns": 1000,
    "max_cost_usd": None,
    "max_fallback_usd": None,
    "pricing_per_token": None,
    "context_window": None,
    "shell_environment_policy": None,
    "send_reasoning": "auto",
    "request_extra": None,
    "accounts": None,
    "retry_budget_s": None,
    "request_max_retries": 4,
    "stream_max_retries": 5,
    "unbounded_connection_retries": True,
    "stream_idle_timeout_ms": 300000,
    "_doc": {
        "model": "logical model name sent to the API (the proxy at api_base maps it to deployments)",
        "api_base": "OpenAI-compatible Responses API base URL including the version; POST {api_base}/responses",
        "provider": "openai-responses | anthropic | openai-chat: the API, and the native format of transcript.json",
        "api_key_env": "environment variable holding the API key; unset = no key (e.g. behind a proxy)",
        "auth": "auto | chatgpt | api_key | google | none: auto uses the ChatGPT sign-in (`freehand login`) when there "
                "is one, otherwise the API key from api_key_env, otherwise no Authorization header; google sends an "
                "access token from the Google Cloud sign-in (Vertex AI)",
        "stream": "stream responses as server-sent events; always on with a ChatGPT sign-in, which requires it",
        "prompt_cache_key": "send the session ID as prompt_cache_key and as the session_id header, so the provider routes "
                            "every turn of the session to the same prompt cache",
        "reasoning_effort": "low | medium | high: reasoning effort of every model call",
        "reasoning_summary": "auto | concise | detailed: ask for reasoning summaries to show the person; null = none",
        "service_tier": "openai-responses: processing tier sent unchanged, e.g. priority; null = omit the field",
        "progress_updates": "progress instructions and bounded silence reminders; interactive sessions default to true",
        "max_output_tokens": "cap on output tokens per model call; null = no cap",
        "parallel_tool_calls": "whether the model may emit several tool calls in one turn (they run in order)",
        "keep_reasoning_items": "keep encrypted reasoning items in the transcript (continuity of reasoning across turns)",
        "workdir": "cwd of bash and the base for relative paths",
        "bash_timeout_s": "default seconds before a bash command is killed (bash may pass timeout_s per call)",
        "tool_output_max_chars": "a tool result longer than this is truncated in the middle in the transcript; "
                                 "the full text is saved under log/outputs/",
        "image_max_bytes": "largest image file attached from the person's message (pasted, dropped or named)",
        "status_line": "append a one-line status (turn, context size, tokens, cost, elapsed) after every turn",
        "max_turns": "maximum loop iterations per run or user message; null = unlimited",
        "max_cost_usd": "the loop stops when the accumulated cost exceeds this; null = unlimited",
        "max_fallback_usd": "optional cap on paid OpenRouter fallback spend for this session; null = unlimited",
        "pricing_per_token": "USD per token used for the cost shown to you: input, cached_input, output and optionally "
                             "cache_write (default: the input rate); null = the built-in price of the model (a gateway "
                             "prefix such as gw- is ignored), or no cost shown when the model is unknown",
        "context_window": "the model's context window in tokens, shown to you in the status line; null = not shown",
        "shell_environment_policy": "Subprocess env filter: inherit (all|core|none), "
                                    "ignore_default_excludes, exclude, include_only, set",
        "send_reasoning": "openai-chat: auto | true | false: send earlier reasoning back where the model expects it",
        "request_extra": "openai-chat: extra request fields for the service, e.g. {\"reasoning\": {\"effort\": \"high\"}}",
        "retry_budget_s": "optional cap on accumulated retry waits per model call, excluding request time; "
                          "null = use retry counts and keep waiting for a lost network",
        "request_max_retries": "HTTP request retries (0-100, default 4)",
        "stream_max_retries": "stream reconnection retries per transport (0-100, default 5)",
        "unbounded_connection_retries": "keep waiting for failed remote connections until cancelled",
        "stream_idle_timeout_ms": "milliseconds without response data before reconnecting (default 300000)",
        "accounts": "gateway prefix -> one account behind it, e.g. {\"gw-\": \"team-a\"}: gw-gpt-6-astra is "
                    "requested as gw/gpt-6-astra@team-a (LiteLLM deployment names); null = the gateway picks",
    },
}

def tool_specs(user: str = "root") -> list[dict[str, Any]]:
    """The one tool, bash. Its description names the account commands run as (root in most task containers)."""
    specs = _tool_specs(user)
    params = specs[0]["parameters"]
    params["properties"]["description"] = {
        "type": "string",
        "description": (
            "Required: a clear, concise description of what this command does, in active voice and in the "
            "person's language. Never use words like 'complex' or 'risk'; just describe what it does. "
            "Use plain words, not internal reasoning. Do not echo the command's text, flags or file paths: "
            "the person often reads this description without seeing the command. "
            "For simple commands (git, npm, standard CLI tools), keep it brief (about 5–10 English words, "
            "or similarly concise in the person's language): "
            "ls → 'List files in current directory'; git status → 'Show working tree status'; "
            "npm install → 'Install package dependencies'. "
            "For commands harder to parse at a glance (pipes, obscure flags, etc.), add enough context to "
            "clarify what they do: find . -name '*.tmp' -delete → 'Find and delete temporary files recursively'; "
            "git reset --hard origin/main → 'Discard all local changes and match remote main'; "
            "curl -s url | jq '.data[]' → 'Fetch JSON from URL and extract data array elements'."
        ),
    }
    params["required"].append("description")
    return specs


def _tool_specs(user: str) -> list[dict[str, Any]]:
    return [
    {
        "type": "function",
        "name": "bash",
        "description": (
            f"Run a bash command (bash -lc) as {user} in the workdir from config.json. Returns combined stdout+stderr and the "
            "exit code; the process group is killed after timeout_s seconds (default from config.json). For a job that "
            "should keep running, start it detached and log to a file: nohup CMD > LOG 2>&1 &  then read LOG later."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout_s": {"type": "integer", "description": "seconds before the command is killed"},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    },
    ]


TOOLS: list[dict[str, Any]] = tool_specs("root")


# ----------------------------------------------------------------------------------------------------------------- #
def now() -> float:
    return time.time()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def write_json(path: Path, data: Any) -> bytes:
    raw = (json.dumps(data, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)
    return raw


def src_hash(src: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(src.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            h.update(str(p.relative_to(src)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def image_part(data: bytes) -> dict[str, Any] | None:
    """An input_image part for *data*, or None when it is not a png/jpeg/gif/webp image."""
    mime = image_mime(data)
    if not mime:
        return None
    return {"type": "input_image", "image_url": f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}",
            "detail": "auto"}


REQUIRED_ARGS = {"bash": ("command",)}
NO_RESULT = "[harness] this tool call has no result: the agent process stopped before it returned"
# The APIs' answers to a tool call without a result (Messages, Responses, Chat Completions).
UNPAIRED = re.compile(r"`tool_use` ids were found without `tool_result` blocks|No tool output found for function call|"
                      r"must be followed by tool messages responding to each|number of function response parts|"
                      r"not the same number of function calls and responses", re.I)


def invalid_arguments(name: str | None, args: Any) -> str | None:
    """Why a tool call cannot run as given, or None. Streamed tool inputs can arrive truncated or mistyped."""
    if not isinstance(args, dict):
        return f"{name}: arguments must be a JSON object; nothing was run"
    missing = [k for k in REQUIRED_ARGS.get(str(name), ()) if not isinstance(args.get(k), str)]
    if missing:
        return f"{name}: missing or invalid argument(s) {', '.join(missing)}; nothing was run. Received: {json.dumps(args)[:500]}"
    t = args.get("timeout_s") if name == "bash" else None
    if t is not None and not (isinstance(t, (int, float)) or (isinstance(t, str) and t.strip().isdigit())):
        return "bash: timeout_s must be a number of seconds; nothing was run"
    return None


IMAGE_TOKENS_EST = 1500                # a rough per-image figure for the display's estimate (not billed, not sent)


def text_size(value: Any) -> tuple[int, int]:
    """(JSON characters without image data, number of images) of transcript items. An image is hundreds of KB of
    base64 but only a thousand or two tokens, so a context estimate scaled by bytes must leave images out."""
    images = 0

    def strip(v: Any) -> Any:
        nonlocal images
        if isinstance(v, dict):
            if v.get("type") in ("input_image", "image", "image_url"):
                images += 1
                return {"type": v.get("type")}
            return {k: strip(x) for k, x in v.items()}
        if isinstance(v, list):
            return [strip(x) for x in v]
        return v

    return len(json.dumps(strip(value), ensure_ascii=False)), images


def estimate_tokens(t0: int, before: list[Any], after: list[Any]) -> tuple[int | None, int, int]:
    """The context after an edit, from the context before it (*t0* tokens): text scaled by its size, images counted.
    Returns (estimate, images before, images after)."""
    (b, bi), (a, ai) = text_size(before), text_size(after)
    if not t0 or not b:
        return None, bi, ai
    text = max(t0 - bi * IMAGE_TOKENS_EST, 0)
    return round(text * a / b + ai * IMAGE_TOKENS_EST), bi, ai


IMAGE_TYPES = ("input_image", "image", "image_url")     # Responses, Messages, Chat Completions
TEXT_TYPES = (None, "text", "input_text", "output_text")
VIEW_LABEL_CHARS = 400                 # text a model may add beside the images it views ("[screenshot of ...]")


def _schema_error(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _require_string(value: Any, where: str, *, allow_none: bool = False, nonempty: bool = False) -> None:
    if allow_none and value is None:
        return
    _schema_error(isinstance(value, str), f"{where} must be a string")
    if nonempty:
        _schema_error(bool(value), f"{where} must be a non-empty string")


def _validate_arguments(value: Any, where: str) -> None:
    _require_string(value, where, allow_none=True)
    if not value:
        return
    try:
        arguments = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where} is not valid JSON: {exc}") from exc
    _schema_error(isinstance(arguments, dict), f"{where} must contain a JSON object")


def _validate_content_blocks(blocks: Any, where: str, *, tool_kind: str | None = None) -> tuple[list[str], list[str]]:
    """Validate native content blocks and return tool IDs in their original order."""
    _schema_error(isinstance(blocks, list), f"{where} must be a list of content blocks")
    calls: list[str] = []
    results: list[str] = []
    for index, block in enumerate(blocks):
        block_where = f"{where}[{index}]"
        _schema_error(isinstance(block, dict), f"{block_where} must be an object")
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        _schema_error(isinstance(kind, str) and bool(kind), f"{block_where}.type must be a non-empty string")
        if kind in ("text", "input_text", "output_text", "summary_text"):
            _require_string(block.get("text"), f"{block_where}.text")
        if kind == "tool_use":
            _schema_error(tool_kind == "tool_use", f"{block_where} has tool_use in a non-tool message")
            _require_string(block.get("id"), f"{block_where}.id", nonempty=True)
            _require_string(block.get("name"), f"{block_where}.name", nonempty=True)
            _schema_error(isinstance(block.get("input"), dict), f"{block_where}.input must be an object")
            calls.append(block["id"])
        elif kind == "tool_result":
            _schema_error(tool_kind == "tool_result", f"{block_where} has tool_result in a non-tool message")
            _require_string(block.get("tool_use_id"), f"{block_where}.tool_use_id", nonempty=True)
            _schema_error("content" in block, f"{block_where} is missing content")
            content = block["content"]
            _schema_error(isinstance(content, (str, list)),
                          f"{block_where}.content must be a string or a list of content blocks")
            if isinstance(content, list):
                _validate_content_blocks(content, f"{block_where}.content")
            results.append(block["tool_use_id"])
    return calls, results


def _validate_tool_pairs(calls: list[tuple[int, str]], results: list[tuple[int, str]]) -> None:
    call_ids: set[str] = set()
    result_ids: set[str] = set()
    for _, call_id in calls:
        _schema_error(call_id not in call_ids, f"duplicate tool call ID {call_id!r}")
        call_ids.add(call_id)
    for _, call_id in results:
        _schema_error(call_id not in result_ids, f"duplicate tool result ID {call_id!r}")
        result_ids.add(call_id)
    for _, call_id in calls:
        _schema_error(call_id in result_ids, f"tool call {call_id!r} has no result")
    for position, call_id in results:
        _schema_error(call_id in call_ids, f"orphan tool result {call_id!r}")
        call_position = next(position for position, candidate in calls if candidate == call_id)
        _schema_error(position > call_position, f"tool result {call_id!r} appears before its call")


def _validate_message(item: dict[str, Any], where: str, roles: tuple[str, ...], *, nullable: bool = False) -> Any:
    _require_string(item.get("role"), f"{where}.role", nonempty=True)
    _schema_error(item["role"] in roles, f"{where} has invalid role {item['role']!r}")
    _schema_error("content" in item, f"{where} is missing content")
    content = item["content"]
    _schema_error(isinstance(content, (str, list)) or (nullable and content is None),
                  f"{where}.content must be a string or a list of content blocks")
    if isinstance(content, list):
        _validate_content_blocks(content, f"{where}.content")
    return content


def _validate_responses_items(items: list[dict[str, Any]]) -> None:
    calls: list[tuple[int, str]] = []
    results: list[tuple[int, str]] = []
    position = 0
    for index, item in enumerate(items):
        where = f"items[{index}]"
        kind = item.get("type")
        if kind is None:
            kind = "message"
        _schema_error(isinstance(kind, str) and bool(kind), f"{where}.type must be a non-empty string")
        if kind == "message":
            _schema_error("tool_calls" not in item, f"{where} has tool_calls in a Responses message")
            content = _validate_message(item, where, ("user", "assistant", "developer", "system"))
            if isinstance(content, list):
                for block in content:
                    _schema_error(block.get("type") not in ("tool_use", "tool_result"),
                                  f"{where}.content contains a tool block")
        elif kind in ("reasoning", "function_call", "function_call_output"):
            if kind == "reasoning":
                if "summary" in item:
                    _validate_content_blocks(item["summary"], f"{where}.summary")
                if "content" in item:
                    _schema_error(isinstance(item["content"], list), f"{where}.content must be a list")
                    _validate_content_blocks(item["content"], f"{where}.content")
            elif kind == "function_call":
                _require_string(item.get("call_id"), f"{where}.call_id", nonempty=True)
                _require_string(item.get("name"), f"{where}.name", nonempty=True)
                _validate_arguments(item.get("arguments"), f"{where}.arguments")
                calls.append((position, item["call_id"]))
                position += 1
            else:
                _require_string(item.get("call_id"), f"{where}.call_id", nonempty=True)
                _schema_error("output" in item, f"{where} is missing output")
                output = item["output"]
                _schema_error(isinstance(output, (str, list)),
                              f"{where}.output must be a string or a list of content blocks")
                if isinstance(output, list):
                    _validate_content_blocks(output, f"{where}.output")
                results.append((position, item["call_id"]))
                position += 1
        # Other Responses output items are provider-native and retained by the existing digest path.
    _validate_tool_pairs(calls, results)


def _validate_chat_items(items: list[dict[str, Any]]) -> None:
    calls: list[tuple[int, str]] = []
    results: list[tuple[int, str]] = []
    position = 0
    for index, item in enumerate(items):
        where = f"items[{index}]"
        _schema_error(item.get("type") in (None, "message"), f"{where} has an invalid native item type")
        _validate_message(item, where, ("system", "developer", "user", "assistant", "tool"),
                          nullable=item.get("role") == "assistant")
        tool_calls = item.get("tool_calls", [])
        _schema_error(isinstance(tool_calls, list), f"{where}.tool_calls must be a list")
        if item["role"] == "assistant":
            for call_index, call in enumerate(tool_calls):
                call_where = f"{where}.tool_calls[{call_index}]"
                _schema_error(isinstance(call, dict), f"{call_where} must be an object")
                if not isinstance(call, dict):
                    continue
                _require_string(call.get("id"), f"{call_where}.id", nonempty=True)
                _schema_error(call.get("type", "function") == "function", f"{call_where}.type must be function")
                function = call.get("function")
                _schema_error(isinstance(function, dict), f"{call_where}.function must be an object")
                if isinstance(function, dict):
                    _require_string(function.get("name"), f"{call_where}.function.name", nonempty=True)
                    _validate_arguments(function.get("arguments"), f"{call_where}.function.arguments")
                calls.append((position, call["id"]))
                position += 1
        else:
            _schema_error(not tool_calls, f"{where} has tool_calls on a non-assistant message")
        if item["role"] == "tool":
            _require_string(item.get("tool_call_id"), f"{where}.tool_call_id", nonempty=True)
            results.append((position, item["tool_call_id"]))
            position += 1
    _validate_tool_pairs(calls, results)


def _validate_anthropic_items(items: list[dict[str, Any]]) -> None:
    calls: list[tuple[int, str]] = []
    results: list[tuple[int, str]] = []
    position = 0
    for index, item in enumerate(items):
        where = f"items[{index}]"
        _schema_error(item.get("type") in (None, "message"), f"{where} has an invalid native item type")
        role = item.get("role")
        _require_string(role, f"{where}.role", nonempty=True)
        _schema_error(role in ("system", "user", "assistant"), f"{where} has invalid role {role!r}")
        _schema_error("content" in item, f"{where} is missing content")
        content = item["content"]
        _schema_error(isinstance(content, (str, list)),
                      f"{where}.content must be a string or a list of content blocks")
        block_calls: list[str] = []
        block_results: list[str] = []
        if isinstance(content, list):
            tool_kind = "tool_use" if role == "assistant" else "tool_result" if role == "user" else None
            block_calls, block_results = _validate_content_blocks(content, f"{where}.content", tool_kind=tool_kind)
        for call_id in block_calls:
            calls.append((position, call_id))
            position += 1
        for call_id in block_results:
            results.append((position, call_id))
            position += 1
    _validate_tool_pairs(calls, results)


def validate_transcript_items(items: list[Any], provider: str) -> None:
    """Reject malformed provider-native messages instead of adopting or silently repairing an edit."""
    _schema_error(isinstance(items, list), "expected a list of transcript items")
    for index, item in enumerate(items):
        _schema_error(isinstance(item, dict), f"items[{index}] must be an object")
    if provider == _providers.ANTHROPIC:
        _validate_anthropic_items(items)
    elif provider in (_providers.CHAT, _providers.COPILOT):
        _validate_chat_items(items)
    elif provider == _providers.RESPONSES:
        _validate_responses_items(items)
    else:
        raise ValueError(f"unknown transcript provider {provider!r}")


def image_payload(part: dict[str, Any]) -> str:
    """An image part's data (a data: URL, base64, or a URL), whichever of the three formats it is in."""
    if part.get("type") == "image":
        src = part.get("source") or {}
        return str(src.get("data") or src.get("url") or "")
    url = part.get("image_url")
    return str((url.get("url") if isinstance(url, dict) else url) or "")


def image_size(payload: str) -> dict[str, int]:
    """{"kb": size, "w": width, "h": height} of a base64 image (width and height when the header gives them)."""
    b64 = payload.split("base64,", 1)[1] if payload.startswith("data:") else payload
    out = {"kb": len(b64) * 3 // 4 // 1024}
    try:
        head = base64.b64decode(b64[:87_384] + "=" * (-len(b64[:87_384]) % 4))
    except ValueError:
        return out
    if head[:8] == b"\x89PNG\r\n\x1a\n" and len(head) >= 24:
        out["w"], out["h"] = int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
    elif head[:6] in (b"GIF87a", b"GIF89a"):
        out["w"], out["h"] = int.from_bytes(head[6:8], "little"), int.from_bytes(head[8:10], "little")
    elif head[:3] == b"\xff\xd8\xff":
        i = 2
        while i + 9 < len(head) and head[i] == 0xFF:
            marker, length = head[i + 1], int.from_bytes(head[i + 2:i + 4], "big")
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                out["h"], out["w"] = int.from_bytes(head[i + 5:i + 7], "big"), int.from_bytes(head[i + 7:i + 9], "big")
                break
            i += 2 + length
    return out


def _edit_tokens(value: Any, out: list[tuple[str, str]]) -> None:
    """A transcript flattened for comparing two versions of it: ("t", text), ("i", image data), ("u", a user
    message's own fields) and ("o", anything else's own fields). A string content and a list of one text block are
    the same text, so turning one into the other is not a change."""
    if isinstance(value, str):
        out.append(("t", value))
    elif isinstance(value, list):
        for v in value:
            _edit_tokens(v, out)
    elif isinstance(value, dict):
        if value.get("type") in IMAGE_TYPES:
            out.append(("i", image_payload(value)))
        elif value.get("type") in TEXT_TYPES and isinstance(value.get("text"), str) and "content" not in value:
            out.append(("t", value["text"]))
        else:
            own = {k: v for k, v in value.items() if k != "content"}
            out.append(("u" if own.get("role") == "user" and own.get("type") in (None, "message") else "o",
                        json.dumps(own, sort_keys=True, ensure_ascii=False)))
            _edit_tokens(value.get("content"), out)
    elif value is not None:
        out.append(("o", json.dumps(value)))


def viewed_images(before: list[Any], after: list[Any]) -> list[dict[str, int]] | None:
    """When an edit only puts images into the transcript, the way the prompt tells the model to view one, the new
    images' sizes; None when it changed anything else. Short labels beside the images, a user message holding them,
    and images taken out at the same time (swapping a screenshot for a newer one) still count as viewing."""
    a: list[tuple[str, str]] = []
    b: list[tuple[str, str]] = []
    _edit_tokens(before, a)
    _edit_tokens(after, b)
    had = {d for k, d in a if k == "i"}
    added = [d for k, d in b if k == "i" and d not in had]
    if not added:
        return None
    a, b = [t for t in a if t[0] != "i"], [t for t in b if t[0] != "i"]
    i, label = 0, 0
    for t in b:
        if i < len(a) and t == a[i]:
            i += 1
        elif t[0] == "t":
            label += len(t[1])
        elif t[0] != "u":
            return None
    if i < len(a) or label > VIEW_LABEL_CHARS:
        return None
    return [image_size(d) for d in added]


def strip_image_parts(items: list[dict[str, Any]]) -> int:
    """Replace every input_image part in *items* with a short text stand-in. Returns how many were removed."""
    removed = 0
    for it in items:
        content = it.get("content")
        if not isinstance(content, list):
            continue
        kept: list[dict[str, Any]] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "input_image":
                removed += 1
                kept.append({"type": "input_text", "text": "[harness] an attached image was removed because the API "
                                                           "rejected it as invalid image data]"})
            else:
                kept.append(part)
        it["content"] = kept
    return removed


def strip_reasoning_items(items: list[dict[str, Any]]) -> int:
    """Remove every reasoning item from *items* in place. Returns how many were removed."""
    kept = [it for it in items if it.get("type") != "reasoning"]
    removed = len(items) - len(kept)
    items[:] = kept
    return removed


def dev_message(text: str) -> dict[str, Any]:
    return {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": text}]}


def user_message(parts: list[dict[str, Any]]) -> dict[str, Any]:
    return {"type": "message", "role": "user", "content": parts}


def truncate_middle(text: str, limit: int, full_path: str | None) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    removed = len(text) - head - tail
    where = f"; full output: {full_path}" if full_path else ""
    return text[:head] + f"\n…[{removed} chars truncated{where}]…\n" + text[-tail:]


class ModelError(Exception):
    """An API call that failed for good. *status* 0: no answer at all (the connection, not the service)."""

    def __init__(self, status: int, body: str, retry_after: float | None = None):
        super().__init__(f"HTTP {status}: {body[:2000]}" if status else body[:2000])
        self.status = status
        self.body = body
        self.retry_after = retry_after
        self.code = _auth.error_code(body)
        self.retried_s = 0.0

    def rejects_transcript_edit(self) -> bool:
        if self.status == 400:
            return True
        if self.status == 422:
            # Only content-schema diagnostics identify the edited history, not tool definitions or model settings.
            message = error_detail(self.body)
            return bool(re.search(r"\b(?:messages|input)(?:\[\d+\]|\.\d+)(?:\.content)?(?=\s|:|$)", message, re.I)
                        and re.search(r"\b(?:missing field|invalid type|unknown variant|unknown field)\b",
                                      message, re.I))
        # A gateway can accept the HTTP request and reject its tool history inside the stream.
        if self.status != 200 or self.code not in ("validation_error", "invalid_request_error"):
            return False
        message = error_detail(self.body)
        return ("no tool call found for function call output" in message.lower()
                or bool(UNPAIRED.search(message)))


class FallbackCapReached(Exception):
    """Paid OpenRouter fallback reached max_fallback_usd for this session."""


def image_input_error(body: str) -> bool:
    """Some gateways report image validation as an HTTP 200 stream with an unknown error code."""
    return bool(re.search(r"input_image image_url normalization error|\binvalid_image(?:_[a-z]+)?\b|"
                          r"\binvalid image\b|\bimage data\b.*\b(?:invalid|valid image|decode)\b", body, re.I))


def _connection_problem(exc: BaseException | None) -> str:
    """What went wrong with a connection, in words rather than an exception's repr."""
    if isinstance(exc, StreamInterrupted):
        return "the connection was cut before the reply was finished"
    if isinstance(exc, _providers.StreamStalled):
        return f"the service did not answer in time ({exc})"
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "the service did not answer in time"
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, ConnectionRefusedError):
            return "the connection was refused (is the service running at that address?)"
        if isinstance(reason, socket.gaierror):
            return "the service's address could not be found (DNS); check the network or api_base"
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return "the service did not answer in time"
        return f"could not reach the service: {reason}"
    if isinstance(exc, (ConnectionError, http.client.HTTPException)):
        return f"the connection failed ({type(exc).__name__}: {exc})" if str(exc) else "the connection failed"
    return str(exc) if exc else "no answer"


LOCAL_REFUSED_TRIES = 3          # attempts at an address on this machine that refuses, before the turn says so


def refused_here(exc: BaseException, api_base: Any) -> bool:
    """A connection refused by an address on this machine (localhost, 127.x, ::1): nothing listens there."""
    from urllib.parse import urlparse
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    refused = isinstance(reason, ConnectionRefusedError) or "connection refused" in str(exc).lower() \
        or "errno 61" in str(exc).lower() or "errno 111" in str(exc).lower()
    host = (urlparse(str(api_base or "")).hostname or "").lower()
    return refused and (host in ("localhost", "::1", "0.0.0.0") or host.startswith("127."))


def error_detail(body: str) -> str:
    """The message inside a service's error body: {"error": {"message"}} (OpenAI, Anthropic, most gateways), a list
    of those (Google), {"message"} or {"detail"}; an HTML page by its title; anything else as it came, cut short."""
    text = (body or "").strip()
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, list) and data:
        data = data[0]
    if isinstance(data, dict):
        inner = data.get("error", data)
        if isinstance(inner, str):
            return _innermost(inner)
        if isinstance(inner, dict):
            for key in ("message", "detail", "error_description"):
                if isinstance(inner.get(key), str) and inner[key].strip():
                    return _innermost(inner[key])
        if isinstance(data.get("detail"), str):
            return _innermost(data["detail"])
    title = re.search(r"<title>(.*?)</title>", text, re.I | re.S)
    if title:
        return title.group(1).strip()[:200]
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()
    return text[:400] or "no details"


def _innermost(message: str) -> str:
    """A gateway (LiteLLM, say) puts the service's whole error body inside its own message: "litellm.APIError: …
    {"error": {"message": "You have exceeded your monthly quota"}} … model group failed". The service's message is
    the one that says what is wrong."""
    start = message.find("{")
    if start >= 0:
        try:
            inner, _ = json.JSONDecoder().raw_decode(message[start:])
        except ValueError:
            inner = None
        if isinstance(inner, (dict, list)):
            deeper = error_detail(json.dumps(inner))
            if deeper != "no details" and not deeper.startswith("{"):
                return deeper
    return re.sub(r"\s+", " ", message).strip()[:400]


def retry_delay(attempt: int) -> float:
    return RETRY_DELAY_S * 2 ** min(attempt, 32) * random.uniform(0.9, 1.1)


def connection_failure(exc: BaseException) -> bool:
    cause = getattr(exc, "reason", exc)
    return isinstance(cause, (ConnectionError, socket.gaierror)) or getattr(cause, "errno", None) in (
        errno.ENETDOWN, errno.ENETUNREACH, errno.EHOSTUNREACH)


def network_error(exc: BaseException) -> bool:
    return connection_failure(exc) or isinstance(exc, (
        urllib.error.URLError, TimeoutError, http.client.HTTPException, ssl.SSLError))


class Cancelled(Exception):
    """The person stopped the turn (Agent.cancel from another thread)."""


class SessionBusy(RuntimeError):
    """Another Freehand process is currently running a turn in this session directory."""


# ----------------------------------------------------------------------------------------------------------------- #
def plan_signs(cfg: dict[str, Any]) -> bool:
    """Whether the ChatGPT sign-in signs this config's calls. Only OpenAI's own address gets it, and not when the
    config names a key of its own (`--api-key-env`): a gateway or a local server set as api_base must never be sent
    the person's ChatGPT token. auth "chatgpt" asks for it outright."""
    if str(cfg.get("provider") or _providers.RESPONSES) != _providers.RESPONSES:
        return False
    mode = str(cfg.get("auth") or "auto")
    if mode != "auto":
        return mode == "chatgpt"
    default = _providers.get(_providers.RESPONSES)
    if str(cfg.get("api_base") or default.api_base).rstrip("/") != default.api_base.rstrip("/"):
        return False
    env = cfg.get("api_key_env")
    if env and env != default.api_key_env and _providers.api_key(str(env)):
        return False
    return _auth.Store().has_login()


class Agent:
    # Session metadata can retain an older version after an upgrade.
    user_agent = f"freehand/{VERSION}"

    def __init__(self, root: Path = H) -> None:
        self.h = root
        self.log_dir = root / "log"
        self.state_dir = root / ".state"
        self.out_dir = self.log_dir / "outputs"
        for d in (self.log_dir, self.state_dir, self.out_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.cfg: dict[str, Any] = dict(DEFAULT_CONFIG)
        self.prompt: str = ""
        self.items: list[dict[str, Any]] = []
        self.transcript_sha: str = ""
        self._transcript_raw: bytes = b""   # exact bytes of the last saved/adopted transcript
        self.saved_len: int = 0             # number of items in the transcript.json we last wrote
        self.saved_bytes: int = 0           # its size
        self.edited_pending: bool = False   # an edited transcript has not yet been accepted by the API
        self.context_est: int | None = None # the estimated context after an edit, until a request reports usage
        self.notes: list[str] = []          # harness notes queued for the next turn
        self.state_loaded = False           # start() has read the session's transcript and metadata
        self.meta: dict[str, Any] = {
            "turn": 0, "t0": now(), "status": "running", "finish_summary": None, "model_calls": 0,
            "input_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
            "cost_usd": 0.0,
            "last_context_tokens": 0, "model_latency_s": 0.0, "throttle_waits": 0, "throttle_wait_s": 0.0,
            "tool_calls": 0, "bash_calls": 0, "patches": 0, "images": 0,
            "restarts": 0, "crashes": 0, "transcript_edits": 0, "config_reloads": 0, "prompt_reloads": 0,
            "src_hash": "", "transcript_sha": "", "version": VERSION, "cost_known": True,
            "session_id": uuid.uuid4().hex, "auth": None,
        }
        self.stream_listener: Callable[[str, dict[str, Any]], Any] | None = None   # sees every streamed event
        self._pending_summaries: list[str] = []
        self._cancel = threading.Event()     # set by cancel() from another thread; checked at every step
        self._cancel_lock = threading.Lock() # synchronizes cancel() with _proc / _abort registration
        self._proc: subprocess.Popen | None = None    # the running bash command, so cancel() can kill it
        self._resp: Any = None                         # the open model response, so cancel() can cut it
        self._abort: Callable[[], None] | None = None  # cuts the active network socket even before headers arrive
        self._steer: Any = None                        # while a steerable call runs: sends a message into it
        self.tools_gate: Any = None                    # an Event set once the files' snapshot is taken (see ui)
        self.steerable = False                         # set by an interface someone types into (see Responses)
        self._ws_off = False                           # the service refused WebSocket mode: HTTP for the session
        self._inbox: list[tuple[str, list[dict[str, Any]]]] = []  # keep each message paired with its images
        self._inbox_lock = threading.Lock()
        self._submit_chat_ids: list[str] = []
        self.take_pending_gate: Callable[[], bool] | None = None
        self.trace = _trace.Trace(_trace.trace_dir(root))   # what each call sent and got back; out of the model's view
        self._req: int | None = None                    # the request being sent in this attempt (trace number)
        self._summary = ""                              # the reasoning summary part being streamed
        self.quota_wake = threading.Event()
        self._profile_keys: dict[str, Path | None] = {}
        self._neon_client = None
        self.coordinator_context: Callable[[list[dict[str, Any]]], tuple[str, str]] | None = None
        self.mission_check: Callable[[], str] | None = None
        self.take_acp_wake: Callable[[], tuple[str, Path] | None] | None = None
        self.take_acp_chat: Callable[[], tuple[str, list[tuple[str, bytes]], str] | None] | None = None
        self.acp_chats: dict[str, tuple[str, list[tuple[str, bytes]], str]] = {}
        self.acp_chat_attempted: set[str] = set()
        self.acp_chat_acknowledged: set[str] = set()
        self.acp_prompt_order: list[tuple[str, Any]] = []
        self.acp_chat_output: dict[str, str] = {}
        self.acp_chat_committed: set[str] = set()
        self.acp_receipts: set[Path] = set()  # claimed by this turn until a successful transcript commit
        self.agy_checking = False
        self.agy_home: str | None = None
        self.agy_balances: dict[str, tuple[str, float | None]] = {}
        self.agy_windows: dict[str, list[dict[str, Any]]] = {}
        self.agy_plan: list[dict[str, str]] = []
        self.permission_handler: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None
        self.paid_turn_usd: float | None = None
        self._openrouter = False  # paid fallback for the remainder of one user turn
        self._or_addon: str | None = None
        self._fallback_effort: str | None = None
        self.quiet_status: Any = None  # Installed by local hooks, not benchmark or repository config.
        self._compacting = False
        self._summary_request: Any = None
        self._kv_budget: dict[str, Any] | None = None
        self._last_kv_share: int | None = None
        self.request_ends: list[int] = []               # message counts of the last requests (Claude cache points)
        self.observer: Callable[[str, dict[str, Any]], Any] | None = None   # a display: model calls, tools, edits, logs
        self.live_turn = _live_turn.LiveTurn(root)
        self.turn_activity = _live_turn.TurnActivity(root)
        self._activity_candidate: dict[str, Any] | None = None
        self._activity_final_candidate: dict[str, Any] | None = None
        self._activity_final_candidate_offset = 0
        self._activity_final_candidate_raw = b""
        self._live_text = ""
        self._live_request_id: str | None = None
        self._live_turn_active = False
        self._live_native_seq = 0
        self._live_native_calls: dict[str, list[str]] = {}
        self._turn_outcome = "final"
        # Live output is isolated by logical request while a turn can have several ACP responses.
        self._live_text_by_request: dict[str, str] = {}
        self._live_stream_request_id: str | None = None
        # Stable logical IDs, not references to mutable tool dictionaries.
        self._acp_journaled_tools: set[str] = set()
        self._acp_legacy_journaled_tools: set[int] = set()
        self._acp_prompt_serial = 0
        self._acp_prompt_dispatched = False
        self._acp_prompt_rejected = False
        self._acp_persistence_failed = False
        self._acp_persistence_error: Exception | None = None
        self._acp_failed_tool_ids: set[str] = set()
        self.pre_bash_hook: Callable[[str], str | None] | None = None
        self.post_bash_hook: Callable[[str, int, float], Any] | None = None
        self.log_to_stderr = True
        self.login_hint = "`freehand login`"          # how the person signs in again where they are (ui: /login)
        try:
            self.user = getpass.getuser()
        except Exception:  # noqa: BLE001
            self.user = "the current user"
        self.provider: Any = _providers.get(None)

    @property
    def tools(self) -> list[dict[str, Any]]:
        return tool_specs(self.user)

    # ---- files -------------------------------------------------------------------------------------------------- #
    def log(self, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        with open(self.log_dir / "harness.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
        if self.log_to_stderr:
            print(line, file=sys.stderr, flush=True)
        self.observe("log", message=msg)

    def observe(self, kind: str, **data: Any) -> None:
        try:
            self._observe_live(kind, data)
        except Exception:  # noqa: BLE001  (live metadata is advisory)
            pass
        if self.observer:
            try:
                self.observer(kind, data)
            except Exception:  # noqa: BLE001  (a display problem must never stop the agent)
                pass

    def _observe_live(self, kind: str, data: dict[str, Any]) -> None:
        """Publish only compact, redacted activity; display observers still receive the original event."""
        if kind == "model_call":
            if not self._live_turn_active:
                self._live_text = ""
                self._live_native_seq = 0
                self._live_native_calls = {}
                try:
                    self.turn_activity.start()
                except Exception as exc:  # noqa: BLE001  (activity is advisory)
                    self.turn_activity.last_error = exc
                    self.turn_activity._disable_locked()
                self._acp_journaled_tools = set()
                self._acp_legacy_journaled_tools = set()
                self.live_turn.start(self._live_request_id)
                self._live_turn_active = True
            self._reset_live_output()
        elif kind == "stream":
            event = data.get("event")
            payload = data.get("data") or {}
            if event == "response.output_text.delta":
                # Agent output ends the current thought part; never join later thoughts to it.
                self.live_turn.progress_part_end()
                self._live_text_delta(payload.get("request_id") or data.get("request_id"),
                                      payload.get("delta") or "")
            elif event == "response.reasoning_summary_text.delta":
                self.live_turn.progress(payload.get("delta"))
            elif event in ("response.reasoning_summary_part.added", "response.reasoning_summary_part.done"):
                self.live_turn.progress_part_end()
        elif kind == "agy_stream_handoff":
            self._switch_live_request(data.get("request_id"))
        elif kind == "steer_continued":
            request_id = data.get("request_id")
            if request_id is None:
                request_id = next((item.request_id for item in reversed(data.get("messages") or [])
                                   if hasattr(item, "request_id")), None)
            self._switch_live_request(request_id)
        elif kind in ("tool_start", "tool_end"):
            name = str(data.get("name") or "tool")
            if kind == "tool_start":
                self._live_native_seq += 1
                key = uuid.uuid4().hex
                self._live_native_calls.setdefault(name, []).append(key)
                command = data.get("args", {}).get("command") if name == "bash" and isinstance(data.get("args"), dict) else None
                self._activity_operation(key, name, command)
                preview_status = "in_progress"
            else:
                calls = self._live_native_calls.get(name) or []
                if not calls:
                    return
                key = calls.pop(0)
                activity_status = data.get("status", "completed")
                if activity_status == "interrupted":
                    activity_status = "cancelled"
                elif activity_status not in ("completed", "failed", "cancelled"):
                    activity_status = "unknown"
                self._activity_update(key, activity_status, data.get("result_code"))
                preview_status = "failed" if activity_status == "unknown" else activity_status
            tool_kind = "execute" if name == "bash" else _live_turn._kind(name)
            self.live_turn.tool(key, {"tool_kind": tool_kind, "status": preview_status})
        elif kind in ("retry", "compaction_start", "transport_fallback"):
            if not data.get("preserve_output"):
                self._reset_live_output()
            self.live_turn.progress(data.get("message") or data.get("reason"), complete=True)

    def _reset_live_output(self) -> None:
        self._live_text = ""
        self._live_text_by_request = {}
        self._live_stream_request_id = None
        self.live_turn.text("")

    def _live_text_delta(self, request_id: Any, delta: Any) -> None:
        text = str(delta or "")
        if request_id is not None and request_id != self._live_stream_request_id:
            # A merely queued response must not appear under the primary request's label.
            key = str(request_id)
            combined = self._live_text_by_request.get(key, "") + text
            self._live_text_by_request[key] = _live_turn._utf16_trim(combined, _live_turn.MAX_TEXT)
            return
        if request_id is not None:
            self._live_text = self._live_text_by_request.get(str(request_id), "")
        self._live_text = _live_turn._utf16_trim(self._live_text + text, _live_turn.MAX_TEXT)
        if request_id is not None:
            self._live_text_by_request[str(request_id)] = self._live_text
        self.live_turn.text(self._live_text)

    def _switch_live_request(self, request_id: Any) -> None:
        """Switch only on a confirmed continuation, never when a response is merely queued."""
        self._live_stream_request_id = request_id if isinstance(request_id, str) else None
        self._live_text = self._live_text_by_request.get(request_id, "") if request_id else ""
        if self._live_turn_active:
            self.live_turn.switch_request(self._live_stream_request_id, self._live_text)

    def finish_live_turn(self) -> None:
        """Clear the preview after final journal and transcript records have been flushed."""
        try:
            if self._live_turn_active:
                self.live_turn.finish()
        except Exception:  # noqa: BLE001  (preview cleanup is advisory and must not mask a turn result)
            pass
        finally:
            try:
                activity_summary = self.turn_activity.finish(self._turn_outcome)
                if self._turn_outcome == "final" and self._activity_final_candidate is not None:
                    self.turn_activity.bind_assistant_row(
                        self._activity_final_candidate, self._activity_final_candidate_offset,
                        self._activity_final_candidate_raw, turn_id=activity_summary.get("turn_id"),
                        revision=activity_summary.get("revision"))
                self._activity_candidate = None
                self._activity_final_candidate = None
            except Exception:  # noqa: BLE001  (private activity cannot mask a turn result)
                pass
            self._live_turn_active = False
            self._live_text = ""
            self._live_text_by_request = {}
            self._live_stream_request_id = None
            self._live_request_id = None
            self._live_native_calls = {}
            self._live_native_seq = 0
            if self._neon_client is not None:
                self._neon_client.reset_turn_matching()
            self._activity_candidate = None
            self._activity_final_candidate = None

    # ---- control from another thread (interactive UI) ------------------------------------------------------------ #
    def notify_route(self) -> None:
        homes = self.cfg.get("agy_homes") or [""]
        profile = homes.index(self.agy_home) + 1 if isinstance(homes, list) and self.agy_home in homes else None
        service = "Antigravity" if _subs.route(self.cfg) == "neon" else "ChatGPT"
        self.observe("route", service="OpenRouter" if self._openrouter else service, profile=profile,
                     paid=self._openrouter, cost_usd=self.paid_turn_usd if self._openrouter else None)

    def close_neon(self) -> None:
        _subs.neon_acp.close(self)

    def reset_cancel(self) -> None:
        with self._cancel_lock:
            self._cancel.clear()

    def _set_abort(self, fn: Callable[[], None] | None) -> None:
        with self._cancel_lock:
            self._abort = fn
            cancelled = self._cancel.is_set()
        if fn is not None and cancelled:
            try:
                fn()
            except Exception:  # noqa: BLE001
                pass

    def cancel(self) -> None:
        """Stop the running turn: cut the model response, kill the running command; submit() raises Cancelled."""
        with self._cancel_lock:
            self._cancel.set()
            proc, resp, abort = self._proc, self._resp, self._abort
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        if abort is not None:
            try:
                abort()
            except Exception:  # noqa: BLE001
                pass
        elif resp is not None:
            try:
                resp.fp.raw._sock.shutdown(socket.SHUT_RDWR)   # unblocks a read that is waiting on the network
            except Exception:  # noqa: BLE001
                try:
                    resp.close()
                except Exception:  # noqa: BLE001
                    pass

    def _check_cancel(self) -> None:
        if self._cancel.is_set():
            raise Cancelled()

    def _sleep(self, seconds: float) -> None:
        if self._cancel.wait(seconds):
            raise Cancelled()

    def queue_message(self, text: str, images: list[dict[str, Any]] | None = None) -> None:
        """Keep a whole message for the next call. Only text-only messages use the live steering transport."""
        with self._inbox_lock:
            self._inbox.append((text, list(images or [])))
            # Do not let a later text steer overtake an image waiting for the next call.
            steer = self._steer if not any(parts for _, parts in self._inbox) else None
        if steer is not None:
            steer(text)

    def steered(self, texts: list[str]) -> None:
        """Messages the running response took in mid-turn: out of the inbox, into the journal where they went in."""
        with self._inbox_lock:
            for text in texts:
                is_phone = hasattr(text, "request_id")
                for index, (queued, images) in enumerate(self._inbox):
                    if queued is text or (not is_phone and not hasattr(queued, "request_id") and queued == text and not images):
                        del self._inbox[index]
                        break
        for text in texts:
            identity = {"requestId": text.request_id} if hasattr(text, "request_id") else {}
            self.journal("user", text=text, queued=True, steered=True, **identity)
            self.observe("delivered", text=text, message=text, steered=True)

    def unqueue(self, text: str, *, force: bool = False) -> bool:
        """Take back the latest matching message, unless the live transport may already have it."""
        with self._inbox_lock:
            is_phone = hasattr(text, "request_id")
            for i in range(len(self._inbox) - 1, -1, -1):
                queued, images = self._inbox[i]
                matched = queued is text
                if is_phone and hasattr(queued, "request_id"):
                    matched = matched or queued.request_id == text.request_id
                elif not is_phone and not hasattr(queued, "request_id"):
                    matched = matched or queued == text
                if matched:
                    if self._steer is not None and not images and not force:
                        return False
                    del self._inbox[i]
                    return True
            return False

    def take_pending(self, limit: int | None = None) -> list[tuple[str, list[dict[str, Any]]]]:
        """Take queued messages with their image parts, in delivery order."""
        with self._inbox_lock:
            taken = self._inbox[:limit]
            del self._inbox[:limit]
            return taken

    def take_inbox(self) -> list[str]:
        """The terminal interface's text-only inbox."""
        return [text for text, _ in self.take_pending()]

    def _on_stream(self, kind: str, data: dict[str, Any]) -> None:
        self._check_cancel()
        if self._compacting:
            return
        if kind == "response.reasoning_summary_text.delta":
            self._summary += str(data.get("delta") or "")
        elif kind == "response.reasoning_summary_part.done" and self._summary:
            try:
                self.trace.note(self._req, "summary", text=self._summary)
            except Exception:  # noqa: BLE001  (diagnostic trace writes are advisory)
                pass
            # A failed attempt's thoughts must not reappear after reloading the conversation.
            self._pending_summaries.append(self._summary[:20000])
            self._summary = ""
        if self.stream_listener:
            try:
                self.stream_listener(kind, data)
            except Exception:  # noqa: BLE001  (a display listener cannot abort transport)
                pass
        self.observe("stream", event=kind, data=data)

    def journal(self, kind: str, **fields: Any) -> None:
        rec = {"ts": round(now(), 3), "turn": self.meta["turn"], "kind": kind, **fields}
        line = (json.dumps(rec, ensure_ascii=False).encode("utf-8", errors="replace").decode("utf-8") + "\n").encode(
            "utf-8", errors="replace")
        journal_fd = _live_turn._open_session_regular(
            self.h.resolve(), ("log", "journal.jsonl"), os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
        with _live_turn._fdopen_checked(journal_fd, "a+b") as f:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                f.write(line)
                f.flush()
                # Serialize offset capture with other Freehand writers; O_APPEND alone cannot do so.
                offset = os.lseek(f.fileno(), 0, os.SEEK_CUR) - len(line)
            finally:
                if fcntl is not None:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        if kind == "assistant":
            self._activity_candidate = rec
            self._activity_candidate_offset = offset
            self._activity_candidate_raw = line

    def _mark_activity_final_reply(self) -> None:
        self._activity_final_candidate = self._activity_candidate
        self._activity_final_candidate_offset = self._activity_candidate_offset
        self._activity_final_candidate_raw = self._activity_candidate_raw

    def load_config(self) -> None:
        p = self.h / "config.json"
        try:
            raw = p.read_bytes()
        except FileNotFoundError:
            raw = write_json(p, DEFAULT_CONFIG)
        try:
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("config.json must be a JSON object")
            _compaction.validate(data.get("compaction"))
            if "progress_updates" in data and type(data["progress_updates"]) is not bool:
                raise ValueError("progress_updates must be true or false")
        except Exception as exc:  # noqa: BLE001
            self.notes.append(f"[harness] config.json is not valid JSON ({exc}); the previous settings stay in effect.")
            return
        cfg = dict(DEFAULT_CONFIG)
        cfg.update(data)
        if not data.get("api_key_env"):
            # Not DEFAULT_CONFIG's OPENAI_API_KEY for a config that names none: key_env() decides, by the address.
            cfg["api_key_env"] = None
        self.cfg = cfg

    def load_prompt(self) -> None:
        p = self.h / "prompt.md"
        try:
            raw = p.read_bytes()
        except FileNotFoundError:
            raw = b"You are a coding agent.\n"
            p.write_bytes(raw)
        # The prompt names the transcript by its real path, wherever this session lives, and an image in the words of
        # the API whose format transcript.json is in.
        self.prompt = (raw.decode("utf-8").replace("{transcript_path}", str(self.h / "transcript.json"))
                       .replace("{image_part}", self.provider.image_part))
        if self.cfg.get("progress_updates") is True:
            self.prompt += _progress.PROMPT

    def switch_api(self, model: str, provider: str, **settings: Any) -> None:
        """Interactive, between turns: move the session to another API (a /model pick of a model that another API
        serves, e.g. Claude after GPT through one gateway). transcript.json is converted to that API's format, earlier
        reasoning is left out (it only verifies for the model that wrote it), and the model is told."""
        self.load_transcript_if_edited(when="between turns")
        old = self.provider.name
        items = _providers.convert(self.items, old, provider)
        if items is None:
            raise ValueError(f"a session cannot move from {old} to {provider}; start a new one with /new")
        before, previous = len(self.items), self.cfg.get("model")
        self.items = items
        self.cfg.update(model=model, provider=provider, **settings)
        if hasattr(self.provider, "close"):
            self.provider.close()
        self.provider = _providers.get(provider)
        self.load_prompt()                               # the image note names the new format
        self.request_ends = []
        self.edited_pending = False
        if before:
            self.notes.append(f"[harness] the person switched the model from {previous} to {model}. "
                              f"{self.h / 'transcript.json'} was converted to the "
                              f"{_providers.FORMAT_NAMES.get(provider, provider)} API format; earlier reasoning could "
                              f"not be carried over.")
            self.journal("api_switch", model=model, before=old, after=provider, items_before=before,
                         items_after=len(items))
            self.save_transcript()
            self.save_meta()

    def append_note(self, text: str) -> None:
        """A harness note to the model: a developer message, on Claude a mid-conversation system message where the
        model takes one (else user text), on Chat Completions user text."""
        self.provider.add_note(self, text)

    def flush_notes(self) -> None:
        if self.notes:
            self.append_note("\n".join(self.notes))
            self.notes = []

    def repair_tool_pairs(self) -> int:
        """Give tool calls left without a result (a crash mid-turn) an error result, so the next request is valid."""
        added = self.provider.pair_calls(self.items, NO_RESULT)
        if added:
            self.notes.append(f"[harness] {added} tool call(s) had no result because the agent process stopped "
                              "before they returned; each got an error result. Re-run them if still needed.")
            self.journal("tool_result_repair", added=added)
            self.save_transcript()
            self.save_meta()
        return added

    # ---- classifier refusals ------------------------------------------------------------------------------------- #
    def handle_refusal(self, resp: dict[str, Any]) -> str | None:
        """A response that a safety classifier stopped ends the turn: none of it is
        kept in the transcript or run, and the request is not retried or sent to another model. Returns what the
        person is told, or None when the response is not a refusal."""
        details = resp.get("refusal")
        output = resp.get("output")
        if details is None and isinstance(output, list):
            for item in output:
                if item.get("type") == "message" and any(
                        part.get("type") == "refusal" for part in item.get("content") or []):
                    details = {"type": "refusal"}
                    break
        if details is None:
            return None
        category = details.get("category") if isinstance(details, dict) else None
        self.journal("refusal", details=details, discarded_blocks=len(resp.get("output") or []))
        self.trace.note(self._req, "refusal", category=category, discarded_blocks=len(resp.get("output") or []))
        self.log(f"classifier refusal [{category or 'unknown'}] on {self.cfg['model']}: stopped")
        return ("the model's safety classifier declined this turn" + (f" ({category})" if category else "")
                + "; nothing from that response was kept or run")

    def save_transcript(self, good: bool = True) -> None:
        self.meta["transcript_edit_pending"] = self.edited_pending
        raw = write_json(self.h / "transcript.json", {"items": self.items})
        self._transcript_raw = raw
        self.saved_bytes = len(raw)
        self.transcript_sha = sha(raw)
        self.saved_len = len(self.items)
        self.meta["transcript_sha"] = self.transcript_sha
        # An edited transcript becomes "last good" only once the API has accepted it; a crashed turn never does.
        if good and not self.edited_pending:
            shutil.copyfile(self.h / "transcript.json", self.state_dir / "transcript.last_good.json")

    def load_transcript_if_edited(self, when: str = "before the call") -> None:
        """Adopt an edited transcript.json. Items appended since the file was written (this turn's model output and tool
        results, when the edit happened mid-turn through bash) are kept after the edited items."""
        p = self.h / "transcript.json"
        try:
            raw = p.read_bytes()
        except FileNotFoundError:
            return
        if sha(raw) == self.transcript_sha:
            return
        tail = self.items[self.saved_len:]
        try:
            data = json.loads(raw.decode("utf-8"))
            _schema_error(isinstance(data, (dict, list)), "expected a transcript object or item list")
            if isinstance(data, dict):
                _schema_error("items" in data, "transcript object is missing items")
                items = data["items"]
            else:
                items = data
            validate_transcript_items(items, self.provider.name)
        except Exception as exc:  # noqa: BLE001
            self.notes.append(f"[harness] transcript.json was edited but could not be loaded ({exc}); "
                              "the previous transcript is used.")
            previous = self._transcript_raw
            if not previous:
                good = self.state_dir / "transcript.last_good.json"
                if good.is_file():
                    previous = good.read_bytes()
            if previous:
                try:
                    if p.read_bytes() == raw:
                        temporary = p.with_suffix(p.suffix + ".tmp")
                        temporary.write_bytes(previous)
                        os.replace(temporary, p)
                    self.transcript_sha = sha(previous)
                    self.saved_bytes = len(previous)
                except OSError:
                    self.transcript_sha = sha(raw)
            else:
                self.transcript_sha = sha(raw)
            return
        before = self.saved_len
        old = self.items[:before]
        self.trace.edit(self.meta["turn"], when, old, items)
        merged = items + tail
        # Preserve live unaccepted inputs (e.g. batched wakes) across a second editor save/reload.
        for inp in getattr(self, "_turn_inputs", ()):
            if not any(existing == inp for existing in merged):
                merged.append(inp)
        self.items = merged
        self._transcript_raw = raw
        self.transcript_sha = sha(raw)
        self.edited_pending = True
        self.meta["transcript_edits"] += 1
        kept = f"; the {len(tail)} items of the current turn were appended after them" if tail else ""
        self.notes.append(f"[harness] loaded your edited transcript.json ({before} -> {len(items)} items{kept}).")
        # tokens: the context before the edit (the last request's real input, or the previous edit's estimate when
        # two edits come before the next request), and an estimate of the edited context until the next request
        t0 = self.context_est or int(self.meta.get("last_context_tokens") or 0)
        t1, i0, i1 = estimate_tokens(t0, old, items)
        self.context_est = t1
        # the model viewing images (adding them, as the prompt says to) rather than editing what it has seen
        viewed = viewed_images(old, items) if when != "between turns" else None
        self.journal("transcript_edit", when=when, items_before=before, items_after=len(items), tail=len(tail),
                     bytes_before=self.saved_bytes, bytes_after=len(raw), tokens_before=t0 or None, tokens_after_est=t1,
                     images_before=i0, images_after=i1, viewed=viewed)
        self.observe("transcript_edit", when=when, before=before, after=len(items), bytes_before=self.saved_bytes,
                     bytes_after=len(raw), tokens_before=t0 or None, tokens_after_est=t1, images_before=i0,
                     images_after=i1, viewed=viewed)

    def sync(self) -> bool:
        """Between turns: take up what another Freehand process did with this session since this one last saved it
        (the terminal and the browser both open on it). That process saved its transcript and, with it, its hash in
        meta.json; a person's edit of transcript.json leaves meta.json as it was, and is taken up as an edit."""
        disk = read_json(self.state_dir / "meta.json", None)
        theirs = disk.get("transcript_sha") if isinstance(disk, dict) else None
        if not theirs or theirs == self.transcript_sha:
            return False
        try:
            if sha((self.h / "transcript.json").read_bytes()) != theirs:
                return False
        except FileNotFoundError:
            return False
        self.load_state()
        self.context_est = None
        return True

    def save_meta(self) -> None:
        self.meta["elapsed_s"] = round(now() - self.meta["t0"], 1)
        write_json(self.state_dir / "meta.json", self.meta)

    def load_state(self) -> bool:
        """Resume after a restart. Returns True when a previous state existed."""
        meta = read_json(self.state_dir / "meta.json", None)
        if not meta:
            return False
        self.meta.update(meta)
        self.edited_pending = bool(self.meta.get("transcript_edit_pending"))
        p = self.h / "transcript.json"
        if p.exists():
            raw = p.read_bytes()
            try:
                self.items = json.loads(raw.decode("utf-8"))["items"]
                self._transcript_raw = raw
                self.transcript_sha = sha(raw)
            except Exception:  # noqa: BLE001
                good = self.state_dir / "transcript.last_good.json"
                self.items = json.loads(good.read_text(encoding="utf-8"))["items"]
                self._transcript_raw = good.read_bytes()
                self.transcript_sha = ""
            self.saved_len = len(self.items)
        return True

    # ---- model ------------------------------------------------------------------------------------------------------ #
    def credentials(self, force_refresh: bool = False) -> tuple[str | None, str]:
        """The secret for the next call and which credential it is: "chatgpt", "google", "api_key" or "none"."""
        if self._openrouter:
            if not _subs.credits_enabled(self.cfg):
                raise _auth.NeedLogin("OpenRouter credits disabled. No further paid request sent.")
            key = _providers.api_key(_subs.KEY)
            if not key:
                raise _auth.NeedLogin("Plan quota exhausted; OpenRouter fallback needs OPENROUTER_API_KEY.")
            return key, "api_key"
        if self.provider.name == _providers.COPILOT:
            return None, "copilot"
        mode = str(self.cfg.get("auth") or "auto")
        if mode == "google":
            return _auth.google_token(force_refresh), "google"
        if plan_signs(self.cfg):
            return _auth.Store().access_token(force_refresh), "chatgpt"
        if mode in ("auto", "api_key"):
            key = _providers.api_key(_providers.key_env(self.cfg, self.provider))
            if key:
                return key, "api_key"
        return None, "none"

    def _retry_limit(self, key: str) -> int:
        value = self.cfg.get(key)
        default = DEFAULT_CONFIG[key]
        return min(100, max(0, int(default if value is None else value)))

    def _backoff(self, wait: float, reason: str, attempt: int, status: int | None = None, detail: str = "",
                 *, layer: str = "stream", max_retries: int | None = None) -> bool:
        # An explicitly configured legacy budget remains an additional cap on waits, not a request deadline.
        budget = self.cfg.get("retry_budget_s")
        if budget is not None and self._retry_waited + wait > float(budget):
            return False
        self.log(f"model call failed ({reason}); retrying in {wait:g}s ({layer} retry {attempt + 1})")
        self.observe("retry", reason=reason, status=status, wait_s=wait, attempt=attempt + 1,
                     detail=detail[:2000], layer=layer, max_retries=max_retries,
                     retry_at=time.time() + wait, waiting_for_network=layer == "connection")
        self._sleep(wait)
        self._retry_waited += wait
        if status == 429 or (status is not None and status >= 500):
            self.meta["throttle_waits"] += 1
            self.meta["throttle_wait_s"] += wait
        return True

    def fallback_http(self, detail: str) -> None:
        self._ws_off = True
        self._reset_live_output()
        message = "Falling back from WebSockets to HTTPS transport."
        self.log(f"{message} {detail}")
        self.observe("transport_fallback", message=message, detail=detail[:2000])

    def _send_once(self, token: str | None, kind: str) -> dict[str, Any]:
        t1 = now()
        self._req, self._summary = None, ""
        self._pending_summaries = []
        self._response_started = False
        self._last_transport = "http"
        try:
            request = self._summary_request or self
            if self._openrouter and self.provider.name == _providers.RESPONSES:
                out = _subs.astra_request(request, token)
            else:
                out = self.provider.send(request, token, kind)
        except BaseException as exc:
            self._outcome(False, latency_s=round(now() - t1, 3), error_type=type(exc).__name__,
                          status=getattr(exc, "status", None), code=getattr(exc, "code", None),
                          error=str(getattr(exc, "body", None) or exc))
            raise
        out["_latency_s"] = now() - t1
        self._outcome(True, latency_s=round(out["_latency_s"], 3), status=out.get("status"),
                      output=out.get("output"), usage=out.get("usage"),
                      **{k: out[k] for k in ("incomplete_details", "refusal", "stop_reason") if out.get(k)})
        for summary in self._pending_summaries:
            self.journal("reasoning", text=summary)
        self._pending_summaries = []
        return out

    def _send_request(self, token: str | None, kind: str) -> dict[str, Any]:
        limit = self._retry_limit("request_max_retries")
        for attempt in range(limit + 1):
            self._check_cancel()
            try:
                return self._send_once(token, kind)
            except _providers.HTTPStatusError as exc:
                err = ModelError(exc.status, exc.body)
                # Some servers (Apple's `fm serve`) report an overflow as a 5xx; resending cannot make it fit.
                if exc.status < 500 or err.code in NON_RETRYABLE_CODES or _compaction.overflow(err) or attempt == limit:
                    raise
                wait = exc.retry_after if exc.retry_after is not None else retry_delay(attempt)
                if not self._backoff(wait, f"HTTP {exc.status}", attempt, exc.status, error_detail(exc.body),
                                     layer="request", max_retries=limit):
                    raise self._gave_up(err) from None
            except NETWORK_ERRORS as exc:
                self._check_cancel()
                if not network_error(exc):
                    raise
                cause = getattr(exc, "reason", exc)
                if isinstance(cause, ssl.SSLCertVerificationError):
                    raise ModelError(0, _connection_problem(exc)) from None
                if self._response_started:
                    raise StreamInterrupted(_connection_problem(exc)) from None
                local = refused_here(exc, self.cfg.get("api_base"))
                if local and attempt >= LOCAL_REFUSED_TRIES - 1:
                    raise self._gave_up(exc, local=True) from None
                if attempt == limit:
                    raise
                if not self._backoff(retry_delay(attempt), _connection_problem(exc), attempt,
                                     layer="request", max_retries=min(limit, 2) if local else limit):
                    raise self._gave_up(exc) from None
        raise AssertionError("request retry loop exhausted")

    def _gave_up(self, last: Exception | None, local: bool = False) -> ModelError:
        waited = f"after retrying for {self._retry_waited:.0f}s"
        if isinstance(last, ModelError):
            err = ModelError(last.status, last.body)
        elif local:
            from urllib.parse import urlparse
            where = urlparse(str(self.cfg.get("api_base") or ""))
            err = ModelError(0, f"nothing is listening at {where.netloc or where.path} (the connection was refused). "
                                "That address is on this machine: start the server there (a gateway such as LiteLLM, "
                                "or Ollama), or point api_base at the right port. Not retried for longer, because "
                                "waiting does not start a server")
        else:
            err = ModelError(0, _connection_problem(last))
        err.retried_s = self._retry_waited
        self.log(f"model call failed {waited}: {err}")
        return err

    def failure_text(self, exc: ModelError) -> str:
        """A failed model call in words the person can act on: who answered, what it means, the service's own
        message, and what to do; the raw body stays in the call trace."""
        from urllib.parse import urlparse
        base = _subs.OPENROUTER if self._openrouter else self.cfg.get("api_base")
        host = urlparse(str(base or "")).hostname or "the service"
        detail = error_detail(exc.body) if exc.status else exc.body
        # a sentence ends with a full stop, unless it ends with a link, which the stop would break when clicked
        detail = detail if detail.endswith((".", "!", "?")) or re.search(r"https?://\S+$", detail) else detail + "."
        chatgpt = self.meta.get("auth") == "chatgpt"
        env = _subs.KEY if self._openrouter else _providers.key_env(self.cfg, self.provider)
        retried = f", still after retrying for {exc.retried_s:.0f}s" if exc.retried_s else ""
        status = exc.status
        if status == 0:
            return f"No answer from {host}{retried}: {detail}"
        if status == 401 and self.provider.name == _providers.COPILOT:
            return "GitHub Copilot sign-in was not accepted. Run `freehand login copilot` to sign in again."
        if status == 401:
            if not chatgpt and not env:
                # nothing was sent to refuse: the provider's own key stays with the provider's own address
                return (f"{host} asked for an API key and none was sent (HTTP 401): {detail} Name the variable that "
                        'holds the key for this address with --api-key-env (or "api_key_env" in config.json).')
            fix = (f"Run {self.login_hint} to sign in again." if chatgpt else
                   f"Check the key in ${env}, or save a new one with {self.login_hint}.")
            return f"{host} did not accept the {'ChatGPT sign-in' if chatgpt else 'API key'} (HTTP 401): {detail} {fix}"
        if host == "openrouter.ai" and status == 402:
            # A reservation can exceed a key's cap even when the workspace has funds.
            budget = re.search(r"requested up to ([\d,]+) tokens, but can only afford ([\d,]+)", detail, re.I)
            if budget:
                requested, available = budget.groups()
                return (f"{host} refused the output reservation (HTTP 402): requested {requested} tokens, "
                        f"currently affordable: {available}. Check the API key's spending limit and workspace balance "
                        "or lower max_output_tokens.")
            return f"{host} refused the request (HTTP 402). Check the API key limit and workspace balance: {detail}"
        if status == 402 or exc.code == "insufficient_quota":
            return f"{host} says the account has no credit or quota left (HTTP {status}): {detail}"
        if status == 403:
            return f"{host} refused the request (HTTP 403): {detail}"
        if status == 404:
            return (f"{host} does not know the model {self.cfg.get('model')!s} or the address (HTTP 404): {detail} "
                    "Pick another model with /model, or check api_base.")
        if status == 413:
            return f"The request is too large for {host} (HTTP 413): {detail}"
        if status == 429:
            return f"{host} is limiting requests from this account (HTTP 429){retried}: {detail}"
        if status >= 500:
            return f"{host} is failing (HTTP {status}){retried}: {detail}"
        if status == 200:
            return f"{host} sent a reply that could not be read{retried}: {detail}"
        return f"{host} answered HTTP {status}: {detail}"

    def _fallback_cap_reason(self) -> str | None:
        cap = self.cfg.get("max_fallback_usd")
        if cap is None:
            return None
        try:
            limit = float(cap)
        except (TypeError, ValueError):
            return None
        spent = float(self.meta.get("fallback_usd") or 0.0)
        if limit >= 0 and spent >= limit:
            return f"max_fallback_usd=${limit:.2f} reached (OpenRouter fallback spend: ${spent:.2f})"
        return None

    def _consume_once_credits(self) -> None:
        if self.cfg.get("openrouter_credits") != "once":
            return
        self.cfg["openrouter_credits"] = False
        try:
            path = self.h / "config.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data["openrouter_credits"] = False
                write_json(path, data)
        except (OSError, ValueError):
            pass

    def wait_or_fallback(self, plan: str, reset: float | None) -> bool:
        """Keep the current request and tool results in place. Only the user can enable paid routing."""
        self.quota_wake.clear()
        self._check_cancel()
        if reset is not None and reset <= now():
            return False
        if not _subs.credits_enabled(self.cfg):
            # A provider with no usable timestamp gets a sparse retry, never a tight loop.
            when = reset or now() + 1800
            label = time.strftime("%d %b %H:%M:%S %Z", time.localtime(when))
            reason = f"{plan} quota exhausted. Paused until {label}."
            self.meta["quota_resume_at"] = when
            self.meta["quota_plan"] = plan
            self.meta["quota_reason"] = reason
            self.notify_route()
            self.journal("subscription_wait", plan=plan, retry_at=when)
            self.save_transcript()
            self.save_meta()
            self._set_abort(self.quota_wake.set)
            try:
                self.observe("retry", layer="subscription", reason=reason, retry_at=when, wait_s=max(0, when - now()),
                             attempt=1, detail="Use /credits once or /credits on for paid OpenRouter fallback.")
                self.quota_wake.wait(max(0, when - now()))
            finally:
                self._set_abort(None)
                self.meta.pop("quota_resume_at", None)
                self.meta.pop("quota_plan", None)
                self.meta.pop("quota_reason", None)
                self.notify_route()
                self.save_meta()
            self._check_cancel()
            if now() >= when or not _subs.credits_enabled(self.cfg):
                self.observe("model_call", turn=self.meta["turn"])
                return False
        cap_reason = self._fallback_cap_reason()
        if cap_reason:
            raise FallbackCapReached(cap_reason)
        self._openrouter = True
        self.paid_turn_usd = 0.0
        self.notify_route()
        message = f"{plan} quota exhausted. Using paid OpenRouter for this turn."
        self.journal("subscription_fallback", plan=plan, model=self.cfg["model"], reset=reset)
        self.observe("transport_fallback", message=message)
        return True

    def call_model(self) -> dict[str, Any]:
        if self._openrouter or _subs.route(self.cfg) != "astra":
            return self._call_model()
        while True:
            key = _subs.cooldowns.chatgpt_key()
            reset = _subs.cooldowns.read(key)
            if reset is None:
                try:
                    return self._call_model()
                except ModelError as exc:
                    if (exc.code != USAGE_LIMIT_CODE or exc.status != 429 or self.meta.get("auth") != "chatgpt"):
                        raise
                    reset = _subs.cooldowns.chatgpt_reset(exc.body, exc.retry_after)
                    _subs.cooldowns.save(key, reset)
            if self.wait_or_fallback("ChatGPT", reset):
                return self._call_model()

    def _call_model(self) -> dict[str, Any]:
        force_refresh = refreshed = False
        unreadable = retries = connection_retries = 0
        limit = self._retry_limit("stream_max_retries")
        self._retry_waited = 0.0
        last: Exception | None = None
        while True:
            self._check_cancel()
            # Every attempt streams a complete replacement response, never a concatenation of abandoned text.
            self._reset_live_output()
            retry_after, status, detail = None, None, ""
            try:
                token, kind = self.credentials(force_refresh)
            except _auth.NeedLogin:
                raise
            except _auth.AuthError as exc:
                self._check_cancel()
                if retries >= limit or not self._backoff(retry_delay(retries), f"sign-in refresh: {exc}", retries,
                                                         max_retries=limit):
                    raise self._gave_up(exc) from None
                retries += 1
                continue
            force_refresh = False
            self.meta["auth"] = kind
            try:
                return self._send_request(token, kind)
            except json.JSONDecodeError as exc:
                self._check_cancel()
                unreadable += 1
                last = ModelError(200, f"the API returned a response that could not be parsed ({exc})")
                if unreadable > 1:
                    raise last from None
                reason, status = "the response could not be read", 200
            except _providers.HTTPStatusError as exc:
                self._check_cancel()
                last = ModelError(exc.status, exc.body, exc.retry_after)
                if exc.status == 401 and kind in ("chatgpt", "google") and not refreshed:
                    refreshed = force_refresh = True
                    continue
                if last.code in NON_RETRYABLE_CODES:
                    raise last from None
                # HTTP 5xx has already used its request retries. Only server advice permits another batch.
                rate_limit = last.code in ("rate_limit_exceeded", "rate_limit_error")
                if not (exc.status in (408, 409) or (exc.status == 429 and rate_limit)
                        or (exc.status == 429 or exc.status >= 500) and exc.retry_after is not None):
                    raise self._gave_up(last) from None
                retry_after, status = exc.retry_after, exc.status
                reason, detail = f"HTTP {status}", error_detail(exc.body)
            except StreamFailure as exc:
                self._check_cancel()
                last = ModelError(429 if exc.code == USAGE_LIMIT_CODE else 200, exc.body, exc.retry_after)
                if (exc.code in NON_RETRYABLE_CODES or image_input_error(exc.body) or _compaction.overflow(last)
                        or (self.edited_pending and last.rejects_transcript_edit())):
                    raise last from None
                retry_after = exc.retry_after
                if exc.code in ("server_overloaded", "policy_capacity_unavailable") and retry_after is None:
                    raise last from None
                status, reason, detail = last.status, f"the stream failed ({exc.code})", error_detail(exc.body)
            except StreamInterrupted as exc:
                self._check_cancel()
                last, reason = exc, _connection_problem(exc)
                detail = str(exc)
            except Cancelled:
                raise
            except NETWORK_ERRORS as exc:
                self._check_cancel()
                last, reason = exc, _connection_problem(exc)
                if refused_here(exc, self.cfg.get("api_base")):
                    raise self._gave_up(exc, local=True) from None
                if not network_error(exc):
                    raise
                # Timeouts have a bounded stream budget; a lost network can recover without a new user turn.
                if connection_failure(exc) and self.cfg.get("unbounded_connection_retries", True):
                    wait = min(CONNECTION_RETRY_DELAY_S * 2 ** min(connection_retries, 4), 60.0)
                    if not self._backoff(wait, reason, connection_retries, detail=reason, layer="connection"):
                        break
                    connection_retries += 1
                    continue
            except Exception:
                self._check_cancel()
                raise
            self._check_cancel()
            if retries >= limit:
                if getattr(self, "_last_transport", None) == "websocket" and not getattr(self, "_ws_off", False):
                    if retry_after is not None:
                        if not self._backoff(retry_after, reason, retries, status, detail, max_retries=limit):
                            break
                    self.fallback_http(detail or reason)
                    retries = 0
                    continue
                break
            wait = retry_after if retry_after is not None else retry_delay(retries)
            if not self._backoff(wait, reason, retries, status, detail, max_retries=limit):
                break
            retries += 1
        raise self._gave_up(last)

    def sending(self, body: dict[str, Any], key: str, cache_points: list[int] | None = None) -> None:
        """Called by the provider with the request exactly as it is about to go out; `key` names its item list, and
        `cache_points` the items sent with a prompt-cache breakpoint on their last block (Claude)."""
        self._req = self.trace.request(body, key, self.meta["turn"], cache_points)

    def _outcome(self, ok: bool, **fields: Any) -> None:
        if self._req is not None:
            self.trace.response(self._req, ok, **fields)

    def account(self, resp: dict[str, Any]) -> None:
        u = resp.get("usage") or {}
        inp = int(u.get("input_tokens") or 0)
        cached = int(((u.get("input_tokens_details") or {}).get("cached_tokens")) or 0)
        written = int(((u.get("input_tokens_details") or {}).get("cache_write_tokens")) or 0)
        out = int(u.get("output_tokens") or 0)
        reasoning = int(((u.get("output_tokens_details") or {}).get("reasoning_tokens")) or 0)
        priced = str(self.cfg.get("model"))
        if self._openrouter and self.provider.name == _providers.RESPONSES:
            priced = "openai/" + priced
        pr = self.cfg.get("pricing_per_token") or PRICING.get(base_model(priced)) or cached_pricing(priced)
        m = self.meta
        reported_cost = u.get("cost_usd")
        openrouter_host = "openrouter.ai" in str(self.cfg.get("api_base") or "").lower()
        if ((self._openrouter or m.get("auth") == "antigravity"
             or (openrouter_host and not self.cfg.get("pricing_per_token")))
                and isinstance(reported_cost, (int, float))):
            cost = float(reported_cost)
            has_cost = True
        elif pr:
            rate = pr["long"] if pr.get("long") and inp > int(pr.get("long_above") or LONG_CONTEXT_ABOVE) else pr
            plain = max(inp - cached - written, 0)          # input tokens neither read from nor written to the cache
            cost = (plain * float(rate.get("input", 0)) + cached * float(rate.get("cached_input", 0))
                    + written * float(rate.get("cache_write", rate.get("input", 0))) + out * float(rate.get("output", 0)))
            has_cost = True
        elif isinstance(reported_cost, (int, float)):
            cost = float(reported_cost)
            has_cost = True
        else:
            cost = 0.0
            has_cost = False
            m["cost_known"] = False
        if self._openrouter:
            m["fallback_usd"] = round(m.get("fallback_usd", 0.0) + cost, 6)
            if not has_cost:
                m["fallback_unknown"] = True
                self.paid_turn_usd = None
            elif self.paid_turn_usd is not None:
                self.paid_turn_usd += cost
        m["model_calls"] += 1
        m["input_tokens"] += inp
        m["cached_tokens"] += cached
        m["cache_write_tokens"] = m.get("cache_write_tokens", 0) + written
        m["output_tokens"] += out
        m["reasoning_tokens"] += reasoning
        m["cost_usd"] = round(m["cost_usd"] + cost, 6)
        ctx_tokens = u.get("context_tokens")
        m["last_context_tokens"] = int(ctx_tokens) if isinstance(ctx_tokens, int) and ctx_tokens >= 0 else inp
        self.context_est = None
        m["model_latency_s"] = round(m["model_latency_s"] + float(resp.get("_latency_s") or 0), 1)
        if self._openrouter:
            self.notify_route()
        self.journal("model_call", request=self._req, model=resp.get("model"), request_model=priced,
                     billing="openrouter" if self._openrouter else m.get("auth"),
                     **({"purpose": "compaction"} if self._compacting else {}),
                     status=resp.get("status"), input_tokens=inp, cached_tokens=cached,
                     cache_write_tokens=written,
                     output_tokens=out, reasoning_tokens=reasoning, cost_usd=round(cost, 6) if has_cost else None,
                     latency_s=round(float(resp.get("_latency_s") or 0), 1), incomplete=resp.get("incomplete_details"))

    def compaction_event(self, kind: str, **fields: Any) -> None:
        self.journal(kind, **fields)
        self.observe(kind, **fields)

    def compact_context(self, *, force: bool = False) -> bool:
        opts = _compaction.settings(self.cfg)
        before = _compaction.context_tokens(self)
        # Off, compaction is still a last resort at the window's edge: a turn that overflows is lost anyway, and a
        # model that keeps its own context short never gets there. The person's start point is for opting in.
        limit = _compaction.threshold(self.cfg, opts if opts["enabled"] else {**opts, "threshold_tokens": None})
        window = self.cfg.get("context_window")
        if self.quiet_status is not None and type(window) is int and window > 0 and limit is not None:
            # The native guard uses >, so include exactly 95%. Never delay a stricter reserve or explicit limit.
            limit = min(limit, (95 * window - 1) // 100)
        if not force and (limit is None or before <= limit):
            return False
        prepared = _compaction.prepare(self.items, opts["keep_recent_tokens"])
        if prepared is None and force and opts["keep_recent_tokens"] > 0:
            prepared = _compaction.prepare(self.items, 0)
        if prepared is None:
            return False
        self._check_cancel()
        original, original_cfg = self.items, self.cfg
        last_context, context_est = self.meta["last_context_tokens"], self.context_est
        original_sha = self.transcript_sha
        reason = "overflow" if force else "threshold" if opts["enabled"] else "fallback"
        self.observe("compaction_start", tokens_before=before, reason=reason)
        summary = ""
        trimmed_for_summary = 0
        local_trim_fallback = False
        try:
            self._compacting = True
            request = self._summary_request = _compaction.SummaryRequest(self)
            parts = []
            tasks = [(prepared["history"], prepared["previous"], False)]
            if prepared["prefix"]:
                tasks.append((prepared["prefix"], "", True))
            for messages, previous, split in tasks:
                if not messages and not previous:
                    continue
                window = original_cfg.get("context_window")
                max_out = int(original_cfg.get("max_output_tokens") or 16384)
                if window:
                    # Leave headroom for system prompt, safety buffer, and at least 256 (prefer 1024) output tokens.
                    prompt_est = _compaction.estimate(request.prompt)
                    preferred_out = min(max_out, 1024)
                    budget = int(window) - prompt_est - 1024 - preferred_out
                    if budget < 256:
                        budget = int(window) - prompt_est - 1024 - 256
                    content, omitted = _compaction.fit_prompt(messages, self.provider, previous, split, budget)
                    trimmed_for_summary += omitted
                    if content is None:
                        raise ValueError("not enough context space to generate a summary")
                else:
                    content = _compaction.prompt(messages, self.provider, previous, split)
                request.items = [self.provider.user([{"type": "input_text", "text": content}])]
                cap = max_out
                if window:
                    cap = min(cap, int(window) - _compaction.estimate(request.items)
                              - _compaction.estimate(request.prompt) - 1024)
                if cap < 256:
                    raise ValueError("not enough context space to generate a summary")
                extra = dict(original_cfg.get("request_extra") or {})
                for key in ("tools", "tool_choice", "parallel_tool_calls", "messages", "input", "system",
                            "instructions", "max_tokens", "max_completion_tokens", "max_output_tokens",
                            "response_format", "text"):
                    extra.pop(key, None)
                request.cfg = {**original_cfg, "max_output_tokens": cap, "mid_turn_steering": "off",
                               "parallel_tool_calls": True, "request_extra": extra}
                resp = self.call_model()
                self.account(resp)
                self.meta["last_context_tokens"], self.context_est = last_context, context_est
                _, calls, reply = self.provider.digest(resp, False)
                if (resp.get("status") != "completed" or calls or not reply.strip()
                        or resp.get("refusal") or resp.get("stop_reason") == "refusal"
                        or any(p.get("type") == "refusal" for item in resp.get("output") or []
                               if isinstance(item, dict) for p in item.get("content") or []
                               if isinstance(p, dict))):
                    raise ValueError("the summary was empty, incomplete, refused, or contained tool calls")
                parts.append(("## Current Task (Early Messages)\n" if split else "") + reply.strip())
            summary = "\n\n".join(parts)
        except Cancelled:
            raise
        except (ModelError, _auth.NeedLogin, ValueError, OSError) as exc:
            error = self.failure_text(exc) if isinstance(exc, ModelError) else str(exc)
            if force and prepared["kept"]:
                # On actual overflow, drop the oldest messages locally rather than deadlocking at the ceiling.
                dropped_count = len(original) - len(prepared["kept"])
                note = (f"Context overflow recovery: {dropped_count} earlier message(s) were trimmed locally "
                        f"because automatic summarization failed ({error[:200]}). "
                        f"Inspect the compaction archive if earlier context is needed.")
                prev = (prepared.get("previous") or "").strip()
                if prev:
                    max_prev_chars = max(512, (int(original_cfg.get("context_window") or 32768) // 8) * 4)
                    if len(prev) > max_prev_chars:
                        prev = prev[-max_prev_chars:]
                    summary = f"{prev}\n\n{note}"
                else:
                    summary = note
                local_trim_fallback = True
            else:
                # Keep the error out of model context; the person's original history remains authoritative.
                self.compaction_event("compaction_failed", error=error)
                return False
        finally:
            self._compacting = False
            self._summary_request = None
            self.meta["last_context_tokens"], self.context_est = last_context, context_est
            self.save_meta()
        self._check_cancel()
        replacement = [self.provider.user([{"type": "input_text", "text":
                                           _compaction.PREFIX + summary + _compaction.SUFFIX}]), *prepared["kept"]]
        if not summary or _compaction.estimate(replacement) >= _compaction.estimate(original):
            self.compaction_event("compaction_failed", error="the summary would not reduce the context")
            return False
        # A concurrent transcript edit must win over the summary of the old version.
        self.load_transcript_if_edited()
        if self.transcript_sha != original_sha:
            self.compaction_event("compaction_failed", error="the transcript changed while summarizing; kept the edit")
            return False
        archive = self.out_dir / f"compaction-{self.meta['turn']:04d}-{uuid.uuid4().hex[:8]}.json"
        write_json(archive, {"items": original})
        self.trace.edit(self.meta["turn"], "compaction", original, replacement)
        self.items = replacement
        self.request_ends = []
        self.meta.pop("compaction_usage", None)
        self.context_est = _compaction.context_tokens(self)
        self.edited_pending = True
        self.save_transcript()
        self.save_meta()
        extra_fields: dict[str, Any] = {}
        if trimmed_for_summary:
            extra_fields["trimmed_summary_items"] = trimmed_for_summary
        if local_trim_fallback:
            extra_fields["local_trim_fallback"] = True
        self.compaction_event("compaction", tokens_before=before, estimated_tokens_after=self.context_est,
                              old_items=len(original), new_items=len(replacement), archive=str(archive),
                              reason=reason, fallback=not opts["enabled"], **extra_fields)
        return True

    # ---- tools ------------------------------------------------------------------------------------------------------ #
    def out_path(self, k: int) -> Path:
        return self.out_dir / f"t{self.meta['turn']:03d}_c{k}.txt"

    def _activity_operation(self, occurrence: str, name: str, command: Any) -> None:
        try:
            self.turn_activity.operation(occurrence, "execute" if name == "bash" else name, command=command)
        except Exception:  # noqa: BLE001  (activity must never stop execution)
            pass

    def _activity_update(self, occurrence: str, status: str, result_code: Any = None) -> None:
        try:
            self.turn_activity.update(occurrence, status=status, result_code=result_code)
        except Exception:  # noqa: BLE001
            pass

    def tool_bash(self, args: dict[str, Any], k: int) -> str:
        self._last_bash_rc = None
        gate = self.tools_gate
        while gate is not None and not gate.wait(0.2):   # no command before the snapshot it could be undone to
            self._check_cancel()
        cmd = str(args.get("command") or "")
        raw_timeout = args.get("timeout_s") if args.get("timeout_s") is not None else (
            self.cfg.get("bash_timeout_s") or 120)
        try:
            timeout = int(float(raw_timeout))
        except (TypeError, ValueError):
            return f"bash: timeout_s must be a number of seconds, got {json.dumps(raw_timeout)[:200]}; the command was not run"
        if timeout < 1 or timeout > 86400:
            return f"bash: timeout_s must be between 1 and 86400 seconds, got {timeout}; the command was not run"
        cwd = self.cfg.get("workdir") or "/app"
        Path(cwd).mkdir(parents=True, exist_ok=True)
        outfile = self.out_path(k)
        env = _shellenv.filter_env(dict(os.environ), self.cfg.get("shell_environment_policy"))
        env["FREEHAND_SESSION"] = str(self.h)
        if self.pre_bash_hook:
            blocked = self.pre_bash_hook(cmd)
            if blocked:
                return f"bash: blocked by hook: {blocked}"
        t1 = now()
        shell = shutil.which("bash") or shutil.which("sh") or "bash"
        with open(outfile, "wb") as f:
            f.write(f"$ {cmd}\n".encode())
            f.flush()
            argv = [shell, "-lc", cmd]
            p = subprocess.Popen(argv, cwd=cwd, stdout=f, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True, env=env)
            with self._cancel_lock:
                self._proc = p
                cancelled = self._cancel.is_set()
            if cancelled:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
            killed = False
            try:
                rc = p.wait(timeout=timeout)
            except KeyboardInterrupt:          # the person interrupted: the command's own session never sees Ctrl-C
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
                raise
            except subprocess.TimeoutExpired:
                killed = True
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                rc = p.wait()
            finally:
                with self._cancel_lock:
                    self._proc = None
        dur = now() - t1
        self._last_bash_rc = rc if type(rc) is int else None
        self._check_cancel()                   # cancel() killed it: the turn ends, the output is not shown to the model
        if self.post_bash_hook:
            try:
                self.post_bash_hook(cmd, rc, dur)
            except Exception:  # noqa: BLE001
                pass
        size = outfile.stat().st_size
        with open(outfile, "rb") as f:
            if size <= 4_000_000:
                raw = f.read()
            else:
                raw = f.read(2_000_000) + f"\n…[{size - 4_000_000} bytes omitted here; full output: {outfile}]…\n".encode()
                f.seek(size - 2_000_000)
                raw += f.read()
        text = raw.decode("utf-8", errors="replace")
        prefix = f"$ {cmd}\n"
        text = text[len(prefix):] if text.startswith(prefix) else text
        self.meta["bash_calls"] += 1
        self.journal("tool_result", tool="bash", exit_code=rc, killed=killed, duration_s=round(dur, 1), chars=len(text), output=str(outfile))
        shown = truncate_middle(text, int(self.cfg.get("tool_output_max_chars") or 40000), str(outfile))
        tail = f"[killed after {timeout}s timeout]" if killed else f"[exit {rc}, {dur:.1f}s]"
        return (shown.rstrip("\n") + "\n" if shown.strip() else "") + tail

    @contextlib.contextmanager
    def _session_lock(self) -> Iterator[None]:
        """Advisory lock per session directory so two processes (e.g. CLI and Web) cannot corrupt one session."""
        if fcntl is None:
            yield
            return
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with open(self.state_dir / "session.lock", "a+") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SessionBusy(f"session {self.h.name} is already running in another Freehand process") from None
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def live_kv_budget(self) -> dict[str, Any] | None:
        """Latest shared-KV budget for the active model (from gateway headers or hook state file)."""
        model = str(self.cfg.get("model") or "")
        if not model:
            return None
        candidates: list[dict[str, Any]] = []
        if isinstance(self._kv_budget, dict):
            candidates.append(self._kv_budget)
        disk = read_json(self.state_dir / "kv-budget.json", None)
        if isinstance(disk, dict):
            candidates.append(disk)
        cutoff = now() - 600.0
        best: dict[str, Any] | None = None
        best_ts = -1.0
        for item in candidates:
            if item.get("model") and str(item["model"]) != model:
                continue
            pool = item.get("pool_tokens")
            share = item.get("equal_share_tokens")
            if not isinstance(pool, int) or pool <= 0 or not isinstance(share, int) or share <= 0:
                continue
            ts = float(item.get("updated_at") or 0.0)
            if ts and ts < cutoff:
                continue
            if ts >= best_ts:
                best, best_ts = item, ts
        return best

    def kv_budget_alert(self) -> str | None:
        """Live adaptive KV alert (warn/trim/critical) or share-expansion notice for the model."""
        budget = self.live_kv_budget()
        if not budget:
            self._last_kv_share = None
            return None
        pool = int(budget["pool_tokens"])
        sessions = max(1, int(budget.get("active_sessions") or 1))
        share = max(1, int(budget["equal_share_tokens"]))
        reserve = max(0, int(budget.get("reserve_per_session") or 0))
        usable = max(1, int(budget.get("usable_pool_tokens") or max(1, pool - reserve)))
        hard = max(1, int(budget.get("hard_session_ceiling") or max(1, pool - reserve)))
        used = int(self.context_est or self.meta.get("last_context_tokens") or 0)
        global_used = max(used, int(budget.get("global_used_tokens") or 0))

        parts: list[str] = []
        prev_share = self._last_kv_share
        self._last_kv_share = share
        if prev_share is not None and share > prev_share:
            parts.append(
                f"[harness] KV share expanded: {sessions} active session(s) on {pool:,} KV; "
                f"your equal share increased {prev_share:,} -> {share:,} tokens (+{reserve:,} reserve)."
            )

        trim_needed = max(0, used - share)
        pct = 100.0 * used / share if share else 0.0
        tpath = self.h / "transcript.json"
        if used >= hard or (sessions > 1 and used >= share + reserve) or global_used >= usable:
            level = "critical"
            parts.append(
                f"[harness] KV alert (critical): {sessions} session(s) share {pool:,} KV "
                f"(global {global_used:,}/{usable:,}; equal share {share:,} + {reserve:,} reserve). "
                f"You are at {used:,} tokens ({trim_needed:,} over share). "
                f"Edit {tpath} now to trim old output so your {reserve:,}-token management reserve stays intact."
            )
        elif used >= share:
            level = "trim"
            parts.append(
                f"[harness] KV alert (trim): {sessions} session(s) share {pool:,} KV "
                f"(equal share {share:,} + {reserve:,} reserve). You are at {used:,}/{share:,} "
                f"({trim_needed:,} over equal share). Trim {tpath} to free ~{trim_needed:,}+ tokens."
            )
        elif used >= int(0.80 * share) or global_used >= int(0.85 * usable):
            level = "warn"
            parts.append(
                f"[harness] KV alert (warn): {sessions} session(s) share {pool:,} KV "
                f"(equal share {share:,} + {reserve:,} reserve; global {global_used:,}/{usable:,}). "
                f"You are at {used:,}/{share:,} ({pct:.0f}% of equal share); plan to trim {tpath} soon."
            )
        else:
            level = "ok"

        if not parts:
            return None
        self.journal("kv_budget_alert", level=level, active_sessions=sessions, pool_tokens=pool,
                     equal_share_tokens=share, reserve_per_session=reserve, session_tokens=used,
                     global_used_tokens=global_used, expanded=bool(prev_share is not None and share > prev_share))
        return "\n".join(parts)

    # ---- loop ----------------------------------------------------------------------------------------------------------- #
    def status_line(self) -> str:
        m = self.meta
        cost = f" | ${m['cost_usd']:.2f}" if m.get("cost_known", True) else ""
        budget = self.live_kv_budget()
        if budget:
            share = int(budget["equal_share_tokens"])
            sessions = max(1, int(budget.get("active_sessions") or 1))
            pool = int(budget["pool_tokens"])
            reserve = max(0, int(budget.get("reserve_per_session") or 0))
            window = f" / {share:,}"
            shared = f" ({sessions} session{'s' if sessions != 1 else ''} on {pool:,} KV, +{reserve:,} reserve)"
        else:
            window = f" / {int(self.cfg['context_window']):,}" if self.cfg.get("context_window") else ""
            shared = ""
        return (f"[harness] turn {m['turn']} | context {m['last_context_tokens']:,}{window} tokens{shared} | "
                f"total in {m['input_tokens']:,} (cached {m['cached_tokens']:,}) out {m['output_tokens']:,}{cost} | "
                f"{(now() - m['t0']) / 60:.1f} min elapsed")

    def finish(self, status: str, summary: str) -> None:
        self.meta["status"] = status
        self.meta["finish_summary"] = summary
        (self.log_dir / "result.md").write_text(f"# {status}\n\n{summary}\n", encoding="utf-8")
        self.journal("finish", status=status, summary=summary[:2000])
        self.save_transcript()
        self.save_meta()
        cost = f"${self.meta['cost_usd']:.2f}" if self.meta.get("cost_known", True) else "cost unknown"
        self.log(f"finished: {status} after {self.meta['turn']} turns, {cost}")

    def start(self) -> bool:
        """Load state, config and prompt. Returns whether an earlier run of this session was resumed."""
        resumed = self.load_state()
        self.state_loaded = True
        self.load_config()
        previous = getattr(self, "provider", None)
        if hasattr(previous, "close"):
            previous.close()
        self.provider = _providers.get(self.cfg.get("provider"))
        self.load_prompt()
        self.meta["src_hash"] = src_hash(RUNTIME_DIR)   # the code running now is what is on disk
        if resumed:
            self.repair_tool_pairs()
        return resumed

    def run(self) -> int:
        """Headless: work on task.md until the model replies without a tool call or a stop condition is reached."""
        with self._session_lock():
            self._turn_outcome = "interrupted"
            resumed = self.start()
            if not resumed:
                tf = self.h / "task.md"
                task = tf.read_text(encoding="utf-8") if tf.exists() else "No task given."
                self.items = [self.provider.user([{"type": "input_text", "text": task}])]
                self.save_transcript()
                self.log(f"start: model={self.cfg['model']} effort={self.cfg['reasoning_effort']} "
                         f"api={self.cfg['api_base']}")
            else:
                self.log(f"resumed at turn {self.meta['turn']} ({len(self.items)} items)")
            try:
                try:
                    status, summary = self.run_turn(interactive=False)
                    self._turn_outcome = "final" if status in ("replied", "done") else "failed"
                except KeyboardInterrupt:
                    self._turn_outcome = "interrupted"
                    raise
                except Cancelled:
                    self._turn_outcome = "cancelled"
                    raise
                except BaseException:
                    self._turn_outcome = "failed"
                    raise
                try:
                    self.finish(status, summary)
                except BaseException:
                    self._turn_outcome = "failed"
                    raise
                return 1 if status in ("error", "stopped_usage_limit") else 0
            finally:
                self.finish_live_turn()

    def add_user_context(self, text: str) -> None:
        """Interactive, between turns: something the person shares without asking for a turn (e.g. `!command`).
        Raises SessionBusy while another Freehand process runs a turn of this session."""
        # Unlocked, this save could land inside another process's turn and replace what that turn had written.
        with self._session_lock():
            self.sync()
            self.load_transcript_if_edited(when="between turns")
            self.items.append(self.provider.user([{"type": "input_text", "text": text}]))
            self.journal("user", text=text, context_only=True)
            self.save_transcript()

    def _consume_submitted(self, text: str, images: list[dict[str, Any]], request_id: str | None) -> None:
        """Remove the queued copy of a message being submitted as the primary turn."""
        with self._inbox_lock:
            for index, (queued, queued_images) in enumerate(self._inbox):
                if queued is text:
                    matched = True
                elif request_id is not None and hasattr(queued, "request_id"):
                    matched = queued.request_id == request_id
                else:
                    matched = (not hasattr(queued, "request_id") and queued == text
                               and not queued_images and not images)
                if matched:
                    del self._inbox[index]
                    return

    def submit(self, text: str, images: list[dict[str, Any]] | None = None, clear_cancel: bool = True,
               on_cancel: Callable[[], None] | None = None, *, request_id: str | None = None) -> tuple[str, str]:
        """Interactive: add the person's message (and any images) and run one turn."""
        with self._session_lock():
            self._submit_chat_ids = []
            self._live_request_id = request_id
            self._turn_outcome = "interrupted"
            try:
                try:
                    self.sync()
                    if clear_cancel:
                        self.reset_cancel()
                    self._check_cancel()
                    self.load_transcript_if_edited(when="between turns")
                    self.flush_notes()
                    self._consume_submitted(text, images or [], request_id)
                    self.items.append(self.provider.user([{"type": "input_text", "text": text}, *(images or [])]))
                    self._turn_inputs = [self.items[-1]]
                    self.journal("user", text=text, images=len(images or []),
                                 **({"requestId": request_id} if request_id else {}))
                    self.meta["status"] = "running"
                    self.save_transcript()
                    status, summary = self.run_turn(interactive=True)
                except (Cancelled, KeyboardInterrupt):
                    self._turn_outcome = "interrupted" if isinstance(sys.exc_info()[1], KeyboardInterrupt) else "cancelled"
                    # Saved while the session lock is held: a later process must not be overwritten by this cleanup.
                    (on_cancel or self.interrupted)()
                    raise
                except BaseException:
                    self._turn_outcome = "failed"
                    raise
                self._turn_outcome = "final" if status in ("replied", "done") else "failed"
                self.meta["status"] = "idle" if status in ("replied", "done") else status
                self.meta["finish_summary"] = None if status in ("replied", "done") else summary
                try:
                    if status in ("replied", "done"):
                        chat_ids = ([request_id] if request_id else []) + self._submit_chat_ids
                        for chat_id in dict.fromkeys(chat_ids):
                            self.journal("chat_committed", requestId=chat_id)
                            self.observe("chat_committed", request_id=chat_id)
                    if status == "error":
                        self.journal("turn_end", status=status, summary=summary)
                    self.save_meta()
                except BaseException:
                    self._turn_outcome = "failed"
                    raise
                return status, summary
            finally:
                self._submit_chat_ids = []
                self.finish_live_turn()

    def commit_acp_chat(self, chat: tuple[str, list[tuple[str, bytes]], str]) -> None:
        """Commit an ACKed chat after its transcript write; used for contiguous text-only prefixes."""
        text, images, request_id = chat
        parts = [{"type": "input_text", "text": text}]
        for _, data in images:
            mime = image_mime(data)
            if mime:
                parts.append({"type": "input_image",
                              "image_url": f"data:{mime};base64:{base64.b64encode(data).decode('ascii')}",
                              "detail": "auto"})
        item = self.provider.user(parts)
        self.items.append(item)
        try:
            self.save_transcript()
            self.save_meta()
        except BaseException:
            if self.items and self.items[-1] is item:
                self.items.pop()
            raise
        self.journal("user", text=text, images=len(images), requestId=request_id, queued=True, steered=True,
                     receipt="chat")
        self.acp_chats.pop(request_id, None)
        self.acp_chat_attempted.discard(request_id)
        self.acp_chat_acknowledged.discard(request_id)
        self.acp_chat_committed.add(request_id)
        self.acp_prompt_order = [entry for entry in self.acp_prompt_order if entry[1] is not chat]
        self.observe("agy_chats_confirmed", request_ids=[request_id])

    def flush_acp_text_chats(self) -> None:
        """Commit only the contiguous ACKed text-only prefix, preserving wire order and image recovery."""
        for lane, chat in list(self.acp_prompt_order):
            if lane != "chat" or chat[1] or chat[2] not in self.acp_chat_acknowledged:
                break
            self.commit_acp_chat(chat)

    def release_acp_chat(self, request_id: str) -> None:
        self.acp_chats.pop(request_id, None)
        self.acp_chat_attempted.discard(request_id)
        self.acp_chat_acknowledged.discard(request_id)
        self.acp_prompt_order = [entry for entry in self.acp_prompt_order
                                 if entry[0] != "chat" or entry[1][2] != request_id]
        self.observe("agy_chat_unsent", request_id=request_id)

    def interrupted(self) -> None:
        """The person stopped the turn. Close tool calls left without a result so the transcript stays valid.
        submit() calls this itself, under the session lock; call it only for a turn that did not go through it."""
        for call_id in self.provider.open_calls(self.items):
            self.items.append(self.provider.tool_result(call_id, "[interrupted by the user before this finished]"))
        self.notes.append("[harness] the user interrupted your previous turn.")
        self.journal("interrupt")
        self.meta["status"] = "idle"
        self._cancel.clear()
        self.save_transcript()
        self.save_meta()

    def run_turn(self, interactive: bool = False) -> tuple[str, str]:
        """Call the model and run its tools until the turn ends; returns (status, summary). A turn ends when the model
        replies without a tool call (summary = the reply; status "done" headless, "replied" interactive) or a stop
        condition is reached."""
        # Start the private activity record at the user-turn boundary, even when a stop condition
        # prevents the first model call. The model_call observer is idempotent for the same turn.
        if self._neon_client is not None:
            reset = getattr(self._neon_client, "reset_turn_matching", None)
            if callable(reset):
                reset()
        try:
            self.turn_activity.start()
        except Exception as exc:  # noqa: BLE001  (activity is advisory and must not block execution)
            self.turn_activity.last_error = exc
            self.turn_activity._disable_locked()
        self._activity_final_candidate = None
        self.agy_home = None
        self.agy_plan = []
        self.paid_turn_usd = None
        self._or_addon = None
        self._fallback_effort = None
        if not hasattr(self, "_turn_inputs"):
            self._turn_inputs = []
        if _subs.route(self.cfg) != "neon":
            self.close_neon()
        try:
            return self._run_turn(interactive)
        finally:
            for path in self.acp_receipts:
                self.observe("agy_wake_unconfirmed", message=f"Wake unconfirmed; check {path} before retrying.")
            self.acp_receipts.clear()
            for request_id in dict.fromkeys([*self.acp_chats, *self.acp_chat_acknowledged]):
                self.observe("agy_chat_unconfirmed", request_id=request_id)
            self.acp_chats.clear()
            self.acp_chat_attempted.clear()
            self.acp_chat_acknowledged.clear()
            self.acp_prompt_order.clear()
            self.acp_chat_output.clear()
            self.acp_chat_committed.clear()
            if self._openrouter:
                self._consume_once_credits()
            self._openrouter = False
            self._or_addon = None
            self._fallback_effort = None
            self.agy_home = None
            self.agy_checking = False
            if _subs.route(self.cfg):
                self.notify_route()

    def _run_turn(self, interactive: bool) -> tuple[str, str]:
        if self.cfg.get("max_cost_usd") and self.meta["cost_usd"] >= float(self.cfg["max_cost_usd"]):
            return "stopped_max_cost", f"max_cost_usd={self.cfg['max_cost_usd']} reached"
        if _subs.route(self.cfg) == "neon":
            self._req = None
            self.meta["auth"] = "antigravity"
            self.observe("model_call", turn=self.meta["turn"] + 1)
            try:
                reply = _subs.neon(self)
            except FallbackCapReached as exc:
                return "stopped_max_cost", str(exc)
            except _subs.AntigravityError as exc:
                return "error", str(exc)
            if reply is not None:
                self._mark_activity_final_reply()
                if self.cfg.get("agy_transport") == "print":
                    self._on_stream("response.output_text.delta", {"delta": reply})
                self._on_stream("response.completed", {})
                return ("replied" if interactive else "done"), reply
            # Crossing agy -> OpenRouter: agy's context_used reflects agy's internal system prompt and tool traces,
            # not Freehand's transcript. Re-estimate from items so OpenRouter doesn't trigger false compaction.
            self.meta.pop("compaction_usage", None)
            self.meta["last_context_tokens"] = (
                _compaction.estimate(self.prompt) + _compaction.estimate(self.tools) + _compaction.estimate(self.items)
            )
            self.context_est = None
        elif _subs.is_argon(self.cfg.get("model")) and not _subs.argon_route(self.cfg):
            return "error", _subs.ARGON_ERROR
        # Keep session-wide turn numbers while giving each run its own loop budget.
        start_turn = self.meta["turn"]
        empty_replies = 0
        progress = _progress.Reminder() if self.cfg.get("progress_updates") is True else None
        overflow_compacted = False
        while True:
            m = self.meta
            if m["turn"] - start_turn >= int(self.cfg.get("max_turns") or 10**9):
                return "stopped_max_turns", f"max_turns={self.cfg.get('max_turns')} reached"
            if self.cfg.get("max_cost_usd") and m["cost_usd"] >= float(self.cfg["max_cost_usd"]):
                return "stopped_max_cost", f"max_cost_usd={self.cfg.get('max_cost_usd')} reached"
            if self._openrouter:
                cap_reason = self._fallback_cap_reason()
                if cap_reason:
                    return "stopped_max_cost", cap_reason
            self._check_cancel()
            self.load_transcript_if_edited()
            self.flush_notes()
            gate = self.take_pending_gate
            pending = [] if gate is not None and gate() else self.take_pending()
            for text, images in pending:
                if hasattr(text, "request_id"):
                    self._submit_chat_ids.append(text.request_id)
                self.items.append(self.provider.user([{"type": "input_text", "text": text}, *images]))
                if not hasattr(self, "_turn_inputs"):
                    self._turn_inputs = []
                self._turn_inputs.append(self.items[-1])
                identity = {"requestId": text.request_id} if hasattr(text, "request_id") else {}
                self.journal("user", text=text, queued=True, images=len(images), **identity)
                self.observe("delivered", text=text, message=text, images=images)
            m["turn"] += 1
            if not overflow_compacted:
                self.compact_context()
            if self.cfg.get("max_cost_usd") and m["cost_usd"] >= float(self.cfg["max_cost_usd"]):
                return "stopped_max_cost", f"max_cost_usd={self.cfg.get('max_cost_usd')} reached"
            if self._openrouter:
                cap_reason = self._fallback_cap_reason()
                if cap_reason:
                    return "stopped_max_cost", cap_reason
            if progress is not None:
                note = progress.note()
                if note:
                    self.append_note(note)
                    self.journal("progress_reminder", count=progress.sent)
                    self.save_transcript()
            self.observe("model_call", turn=m["turn"])
            track = self.quiet_status is not None or _compaction.settings(self.cfg)["enabled"]
            checkpoint = _compaction.usage_checkpoint(self) if track else None
            try:
                resp = self.call_model()
                if hasattr(self, "_turn_inputs"):
                    self._turn_inputs.clear()
            except FallbackCapReached as exc:
                return "stopped_max_cost", str(exc)
            except ModelError as exc:
                # An effort validation error cannot be repaired by rewriting the conversation or dropping thinking.
                if exc.status == 400 and re.search(r"\beffort\b|\breasoning_effort\b", exc.body, re.I):
                    if (self._openrouter and _subs.route(self.cfg) == "neon"
                            and self.cfg.get("reasoning_effort") == "xhigh"
                            and not self._fallback_effort):
                        self._fallback_effort = "high"
                        self.observe("transport_fallback",
                                     message="OpenRouter rejected xhigh effort for Neon; retrying with high effort.")
                        continue
                    return "error", self.failure_text(exc)
                if _compaction.overflow(exc):
                    if not overflow_compacted and self.compact_context(force=True):
                        overflow_compacted = True
                        continue
                    window = f" of {int(self.cfg['context_window']):,}" if self.cfg.get("context_window") else ""
                    return "context_full", (f"the context no longer fits the model's window{window} tokens "
                                            f"(last request: {m['last_context_tokens']:,} tokens before this turn)")
                last_good = self.state_dir / "transcript.last_good.json"
                if self.edited_pending and exc.rejects_transcript_edit() and last_good.is_file():
                    restored = json.loads(last_good.read_text(encoding="utf-8"))["items"]
                    # Preserve this turn's own unaccepted user inputs (e.g. batched wakes) on rollback.
                    restored.extend(self._turn_inputs)
                    self.items = restored
                    reason = f"HTTP {exc.status}" if exc.status in (400, 422) else "stream validation"
                    self.append_note(f"[harness] the API rejected your edited transcript ({reason}); "
                                     f"the last accepted transcript was restored. Error: {exc.body[:1500]}")
                    self.journal("transcript_revert", error=exc.body[:1500])
                    self.edited_pending = False
                    self.save_transcript(good=False)
                    self.save_meta()
                    continue
                if exc.status == 400 and UNPAIRED.search(exc.body) and self.repair_tool_pairs():
                    continue
                image_rejected = ((exc.status in (400, 422)
                                   and (re.search(r"\b(?:image|vision|multimodal)\b", exc.body, re.I)
                                        or image_input_error(exc.body)))
                                  or (exc.status == 200 and image_input_error(exc.body)))
                if image_rejected and self.provider.strip_images(self.items):
                    # A rejected image part poisons every later request, including crash resumes: drop the attachments
                    # and keep going rather than losing the run.
                    # strip_images already leaves the existing rejection marker in place of each image.
                    if exc.status in (400, 422):
                        self.append_note(f"[harness] the API rejected an attached image (HTTP {exc.status}), "
                                         "so every image attached so far was removed from your transcript. "
                                         "Inspect such files with bash before viewing them. Error: " + exc.body[:1000])
                    self.journal("image_strip", error=exc.body[:1000])
                    self.save_transcript()
                    self.save_meta()
                    continue
                if (exc.status == 400 and re.search(r"reasoning|encrypted|thinking|signature|thought", exc.body, re.I)
                        and self.provider.strip_reasoning(self.items)):
                    # Encrypted reasoning only verifies for the model that produced it, e.g. after /model.
                    self.append_note("[harness] the API rejected earlier reasoning items (HTTP 400), so "
                                     "they were removed from your transcript. Error: " + exc.body[:1000])
                    self.journal("reasoning_strip", error=exc.body[:1000])
                    self.save_transcript()
                    self.save_meta()
                    continue
                if exc.code == USAGE_LIMIT_CODE:
                    return "stopped_usage_limit", ("Usage limit reached on your ChatGPT plan (or on Freehand's share "
                                                   f"of it). Manage usage: {_auth.USAGE_URL}")
                if exc.code == "context_length_exceeded" or re.search(
                        r"context (length|window)|maximum context|prompt is too long|input token count.*exceeds|"
                        r"exceeded the model's context size",
                        exc.body, re.I):
                    window = f" of {int(self.cfg['context_window']):,}" if self.cfg.get("context_window") else ""
                    return "context_full", (f"the context no longer fits the model's window{window} tokens "
                                            f"(last request: {m['last_context_tokens']:,} tokens before this turn)")
                return "error", self.failure_text(exc)
            except _auth.NeedLogin as exc:
                return "error", f"{exc}"
            self.edited_pending = False      # the API accepted what we sent
            if resp.get("_steered"):
                self.steered(list(resp["_steered"]))
            self.account(resp)
            overflow_compacted = False
            if checkpoint is not None:
                self.meta["compaction_usage"] = {**checkpoint, "tokens": m["last_context_tokens"]}
            refused = self.handle_refusal(resp)
            if refused:
                self.save_transcript()
                self.save_meta()
                return "stopped_refusal", refused
            new_items, calls, reply = self.provider.digest(resp, bool(self.cfg.get("keep_reasoning_items", True)))
            if not calls and not reply.strip() and resp.get("status") != "incomplete":
                # A completed API request can still contain no answer. Retry without adding empty assistant turns
                # or extra harness notes to the context; the trace and usage keep every attempt.
                empty_replies += 1
                self.items.extend(item for item in new_items if item.get("role") == "user")
                self.save_transcript()
                self.save_meta()
                if empty_replies >= 3:
                    return "error", ("the model returned no assistant text or tool calls in 3 consecutive responses; "
                                     "no final answer was received")
                self.log(f"model returned no assistant text or tool calls; retrying in {RETRY_DELAY_S:g}s "
                         f"({empty_replies}/2)")
                self.observe("retry", reason="the model sent an empty reply", status=None, wait_s=RETRY_DELAY_S,
                             attempt=empty_replies, max_retries=2, layer="empty")
                self._sleep(RETRY_DELAY_S)
                continue
            empty_replies = 0
            if progress is not None:
                progress.observe(reply)
            self.items.extend(new_items)
            if resp.get("status") == "incomplete":
                self.notes.append(f"[harness] the model response was cut off: {json.dumps(resp.get('incomplete_details'))}")
            if reply:
                self.journal("assistant", text=reply)
            if resp.get("input_transformations"):        # Anthropic: thinking blocks the API dropped (e.g. after edits)
                self.journal("input_transformations", entries=resp["input_transformations"])
            for k, call in enumerate(calls, 1):
                self._check_cancel()
                name = call.get("name")
                try:
                    args = json.loads(call.get("arguments") or "{}")
                except json.JSONDecodeError as exc:
                    args, result = {}, f"{name}: arguments are not valid JSON ({exc})"
                else:
                    result = call.get("invalid") or invalid_arguments(name, args)
                m["tool_calls"] += 1
                self.journal("tool_call", tool=name, args=json.dumps(args, ensure_ascii=False))   # whole: replay and traces need it
                # output: where a bash command's output is being written, for a display to show it as it comes
                self.observe("tool_start", name=name, args=args,
                             output=str(self.out_path(k)) if name == "bash" and result is None else None)
                native_calls = self._live_native_calls.get(name) or []
                occurrence = native_calls[0] if native_calls else uuid.uuid4().hex
                activity_status = "completed"
                activity_code = None
                if result is not None:
                    activity_status = "failed"
                elif name != "bash":
                    result = f"unknown tool {name}"
                    activity_status = "failed"
                else:
                    try:
                        result = self.tool_bash(args, k)
                        activity_code = getattr(self, "_last_bash_rc", None)
                        if type(activity_code) is not int:
                            activity_status = "unknown"
                        else:
                            activity_status = "failed" if activity_code != 0 else "completed"
                    except Cancelled:
                        self._activity_update(occurrence, "cancelled", getattr(self, "_last_bash_rc", None))
                        raise
                    except KeyboardInterrupt:
                        self._activity_update(occurrence, "interrupted", getattr(self, "_last_bash_rc", None))
                        raise
                    except Exception as exc:  # noqa: BLE001  -- a tool error is the model's to see, not a crash
                        result = f"{name}: the tool call failed ({exc.__class__.__name__}: {exc})"
                        activity_status = "failed"
                        self.journal("tool_error", tool=name, error=result[:3000])
                self.items.append(self.provider.tool_result(call.get("call_id"), result))
                self.observe("tool_end", name=name, args=args, result=result, status=activity_status,
                             result_code=activity_code)
            self.load_transcript_if_edited(when="mid-turn")   # edited through bash during this turn: keep the edit
            self.flush_notes()                                 # so transcript.json is exactly what the next call sends
            if self.cfg.get("status_line", True):
                line = self.status_line()
                if self.quiet_status is not None:
                    extra = self.quiet_status.render(time.time(), m["last_context_tokens"], self.cfg.get("context_window"))
                    line += " | " + extra
                self.append_note(line)
            kv_alert = self.kv_budget_alert()
            if kv_alert:
                self.append_note(kv_alert)
            self.save_transcript()
            self.save_meta()
            self.log(self.status_line()[10:] + f" | {len(calls)} tool calls | {len(self.items)} items")
            # A reply cut off by the output limit is not the model's decision to stop: it gets another call.
            if not calls and resp.get("status") != "incomplete":
                if reply:
                    self._mark_activity_final_reply()
                return ("replied" if interactive else "done"), reply


def main() -> int:
    agent = Agent()
    try:
        return agent.run()
    except SystemExit:
        raise
    except SessionBusy as exc:
        # Another process owns the session. Its files are current; this process loaded nothing to save.
        agent.log(f"not started: {exc}")
        return 2
    except BaseException:  # noqa: BLE001
        tb = traceback.format_exc()
        agent.log("crash:\n" + tb)
        agent.meta["status"] = "error"
        agent.meta["crashes"] += 1
        agent.meta["finish_summary"] = "harness process crashed; see .state/last_error.txt"
        if agent.state_loaded:
            try:
                agent.save_transcript(good=False)
                agent.save_meta()
            except Exception:  # noqa: BLE001
                pass
        (agent.state_dir / "last_error.txt").write_text(tb, encoding="utf-8")
        return 1


if __name__ == "__main__":
    sys.exit(main())
