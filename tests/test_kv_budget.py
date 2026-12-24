"""Adaptive shared-KV budget header capture and live in-context context alerts."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import threading
import time

from freehand.runtime import agent as runtime_agent


def _chat_agent(tmp_path: Path, api_base: str) -> runtime_agent.Agent:
    session_dir = tmp_path / "sess-kv"
    session_dir.mkdir(parents=True)
    (session_dir / "config.json").write_text(json.dumps({
        "provider": "openai-chat",
        "api_base": api_base,
        "auth": "none",
        "model": "qwen4-35b-a3b",
        "context_window": 368640,
        "max_output_tokens": 16384,
        "workdir": str(tmp_path),
    }), encoding="utf-8")
    (session_dir / "prompt.md").write_text("Test prompt {transcript_path}\n", encoding="utf-8")
    a = runtime_agent.Agent(session_dir)
    a.start()
    return a


def test_local_gateway_kv_headers_adapt_status_line_alerts_and_expansion(tmp_path):
    received_headers: list[dict[str, str]] = []
    # Turn 1: 2 sessions (equal share 172,032), prompt hits 180,000 -> trim alert.
    # Turn 2: 1 session (equal share expands to 368,640), prompt drops to 120,000 -> expansion notice.
    turns = [
        (
            {
                "X-Athena-KV-Model": "qwen4-35b-a3b",
                "X-Athena-KV-Pool": "393216",
                "X-Athena-KV-Sessions": "2",
                "X-Athena-KV-Share": "172032",
                "X-Athena-KV-Reserve": "24576",
                "X-Athena-KV-Used": "210000",
                "X-Athena-KV-Usable": "344064",
                "X-Athena-KV-Hard-Ceiling": "368640",
                "X-Athena-KV-Alert": "trim",
            },
            180000,
            "first reply",
        ),
        (
            {
                "X-Athena-KV-Model": "qwen4-35b-a3b",
                "X-Athena-KV-Pool": "393216",
                "X-Athena-KV-Sessions": "1",
                "X-Athena-KV-Share": "368640",
                "X-Athena-KV-Reserve": "24576",
                "X-Athena-KV-Used": "120000",
                "X-Athena-KV-Usable": "368640",
                "X-Athena-KV-Hard-Ceiling": "368640",
                "X-Athena-KV-Alert": "ok",
            },
            120000,
            "second reply",
        ),
    ]
    idx = {"n": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(length)
            received_headers.append({k.lower(): v for k, v in self.headers.items()})
            kv_hdrs, prompt_tokens, reply_text = turns[idx["n"]]
            idx["n"] += 1
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            for k, v in kv_hdrs.items():
                self.send_header(k, v)
            self.end_headers()
            chunk = {
                "choices": [{"delta": {"content": reply_text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 12, "total_tokens": prompt_tokens + 12},
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        a = _chat_agent(tmp_path, f"http://127.0.0.1:{port}/v1")
        assert a.submit("hello")[0] == "replied"
        assert received_headers[0].get("x-session-id") == "freehand:sess-kv"
        notes_t1 = [it.get("content", "") for it in a.items if it.get("role") == "user"]
        assert any("180,000 / 172,032 tokens (2 sessions on 393,216 KV, +24,576 reserve)" in n for n in notes_t1)
        assert any("[harness] KV alert (trim):" in n and "7,968 over equal share" in n for n in notes_t1)

        assert a.submit("next")[0] == "replied"
        notes_t2 = [it.get("content", "") for it in a.items if it.get("role") == "user"]
        assert any("120,000 / 368,640 tokens (1 session on 393,216 KV, +24,576 reserve)" in n for n in notes_t2)
        assert any("[harness] KV share expanded:" in n and "172,032 -> 368,640" in n for n in notes_t2)
    finally:
        server.shutdown()
        server.server_close()


def test_hook_state_file_triggers_critical_alert_and_ignores_other_model(tmp_path):
    a = _chat_agent(tmp_path, "http://127.0.0.1:8010/v1")
    a.meta["last_context_tokens"] = 140000
    (a.state_dir / "kv-budget.json").write_text(json.dumps({
        "model": "qwen4-35b-a3b",
        "pool_tokens": 393216,
        "active_sessions": 3,
        "equal_share_tokens": 106496,
        "reserve_per_session": 24576,
        "usable_pool_tokens": 319488,
        "hard_session_ceiling": 368640,
        "global_used_tokens": 280000,
        "updated_at": time.time(),
    }), encoding="utf-8")

    alert = a.kv_budget_alert()
    assert alert is not None
    assert "[harness] KV alert (critical):" in alert
    assert "24,576-token management reserve" in alert

    # Switching model ignores stale kv-budget.json from the previous model.
    a.cfg["model"] = "google/gemini-4-neon"
    assert a.live_kv_budget() is None
    assert a.kv_budget_alert() is None
