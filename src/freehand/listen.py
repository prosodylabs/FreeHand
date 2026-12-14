"""A single, explicit audio request. No session, inherited prompt, tools, retries or plan fallback."""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import struct
import sys
from typing import Any
import urllib.error
import urllib.request
import wave

from freehand.runtime import providers, subscriptions

MAX_BYTES = 4_000_000


def read_clips(paths: list[Path]) -> list[str]:
    remaining = MAX_BYTES
    clips = []
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Not a regular file: {path}")
        with path.open("rb") as f:
            raw = f.read(remaining + 1)
        remaining -= len(raw)
        if remaining < 0:
            raise ValueError("Clips must total at most 4 MB.")
        try:
            with wave.open(io.BytesIO(raw)) as audio:
                frames, channels = audio.getnframes(), audio.getnchannels()
                if (not frames or channels not in (1, 2) or audio.getsampwidth() != 2 or audio.getframerate() < 1
                        or len(audio.readframes(frames)) != frames * channels * 2):
                    raise wave.Error("invalid format")
        except (EOFError, wave.Error, struct.error) as exc:
            raise ValueError(f"Expected a complete mono or stereo 16-bit PCM WAV: {path}") from exc
        clips.append(base64.b64encode(raw).decode("ascii"))
    return clips


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def ask(via: str, question: str, clips: list[str]) -> str:
    # An explicit endpoint and its own credential, independent of the active connection and /credits.
    if via == "openrouter":
        url = subscriptions.OPENROUTER + "/chat/completions"
        key = providers.api_key(subscriptions.KEY)
        parts = [{"type": "text", "text": question}]
        parts.extend({"type": "input_audio", "input_audio": {"format": "wav", "data": clip}} for clip in clips)
        body = {"model": "openai/" + subscriptions.ASTRA, "messages": [{"role": "user", "content": parts}]}
    elif via == "openai":
        url = providers.Responses.api_base + "/responses"
        key = providers.api_key(providers.Responses.api_key_env)
        parts = [{"type": "input_text", "text": question}]
        parts.extend({"type": "input_audio", "audio_url": "data:audio/wav;base64," + clip} for clip in clips)
        body = {"model": subscriptions.ASTRA, "input": [providers.Responses().user(parts)], "store": False}
    else:
        raise ValueError("Choose --via openai or --via openrouter.")
    if not key:
        raise ValueError(f"No API key for {via}. Use `freehand login {via}`. ChatGPT sign-in cannot send audio.")
    body["max_tokens" if via == "openrouter" else "max_output_tokens"] = 2048
    request = urllib.request.Request(url, json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urllib.request.build_opener(_NoRedirect()).open(request, timeout=120) as resp:
        result = json.load(resp)
    # Never log provider error bodies: they can echo a recording or request headers.
    if isinstance(result, dict) and not result.get("error"):
        if via == "openrouter":
            choices = result.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                msg = choices[0].get("message")
                if choices[0].get("finish_reason") == "stop" and isinstance(msg, dict):
                    text = msg.get("content")
                    if isinstance(text, str) and text.strip():
                        return text.strip()
        elif result.get("status") == "completed" and isinstance(result.get("output"), list):
            text = providers.Responses().digest(result)[2].strip()
            if text:
                return text
    raise ValueError("No complete response to the audio request.")


def run(args: argparse.Namespace) -> int:
    try:
        if any((args.provider, args.api_base, args.api_key_env, args.session_model, args.credits, args.task,
                args.resume is not None, args.cont, args.fork, args.session_effort, args.json)):
            raise ValueError("listen takes only --via, --question and WAV paths; session options do not apply.")
        if not args.question.strip():
            raise ValueError("Give a question with -q.")
        clips = read_clips(args.clips)
        print(ask(args.via, args.question, clips))
        return 0
    except urllib.error.HTTPError as exc:
        print(f"{args.via} rejected the audio request (HTTP {exc.code}). No fallback.", file=sys.stderr)
    except (OSError, TypeError, AttributeError, json.JSONDecodeError):
        print("Could not read the audio or complete the request. No fallback.", file=sys.stderr)
    except ValueError as exc:
        print(exc, file=sys.stderr)
    return 2
