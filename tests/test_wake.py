from __future__ import annotations

import json
from pathlib import Path
import pytest

from freehand import tui, wake


def test_wake_server_roundtrip_started_and_queued(tmp_path: Path):
    sdir = tmp_path / "20261211-160000-abcdef"
    sdir.mkdir()
    (sdir / "session.json").write_text(json.dumps({"cwd": "/tmp/demo", "title": "Demo"}), encoding="utf-8")
    received: list[dict] = []
    busy_flag = {"busy": False}

    def on_wake(payload: dict) -> str:
        received.append(payload)
        return "queued" if busy_flag["busy"] else "started"

    srv = wake.WakeServer(sdir, on_wake)
    assert srv.start()
    try:
        assert wake.probe_wake(sdir)
        live = wake.list_live_sessions(tmp_path)
        assert len(live) == 1 and live[0]["id"] == sdir.name

        r1 = wake.send_wake(sdir, "Slurm job 1644 finished", source="when:v4")
        assert r1["ok"] and r1["status"] == "started"

        busy_flag["busy"] = True
        r2 = wake.send_wake(sdir, "Second notice", source="when:v4-b")
        assert r2["ok"] and r2["status"] == "queued"

        assert received == [
            {"text": "Slurm job 1644 finished", "source": "when:v4"},
            {"text": "Second notice", "source": "when:v4-b"},
        ]
    finally:
        srv.close()

    assert not (sdir / wake.WAKE_SOCK_NAME).exists()
    with pytest.raises(wake.WakeUnavailable):
        wake.send_wake(sdir, "after close")


def test_format_wake_message_tags_provenance():
    msg = wake.format_wake_message("Run finished.", source="when:job-1644")
    assert "[wake · when:job-1644]" in msg
    assert "not new user authorization" in msg
    assert msg.endswith("Run finished.")
    assert tui.WAKE == "\x00wake"
