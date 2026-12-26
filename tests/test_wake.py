from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
import pytest

from fakes import FakeResponses, say
from freehand import session, tui, wake
from repl_driver import Driver, wait_until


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
    assert msg == "[wake · when:job-1644]\nRun finished."
    assert wake.Notice("external", "Keep going.").message == "[wake · external]\nKeep going."
    assert tui.WAKE == "\x00wake"


@pytest.fixture
def short_home(monkeypatch):
    # Unix socket paths include the session ID and must fit in sockaddr_un.
    with tempfile.TemporaryDirectory() as directory:
        monkeypatch.setenv("FREEHAND_HOME", directory)
        yield


def test_idle_wake_resumes_without_a_keypress_and_keeps_draft(tmp_path, short_home):
    srv = FakeResponses([[say("Received.")]])
    try:
        session.save_setting("api_base", srv.url)
        d = session.create(tmp_path, interactive=True)
        drv = Driver(d, tmp_path)
        try:
            drv.send("unfinished draft")
            wait_until(lambda: drv.app.prompt.buffer.text == "unfinished draft")
            assert wake.send_wake(d, "job finished", source="worker")["status"] == "started"
            wait_until(lambda: drv.app.turns_started == 1, 3, "wake without Enter")
            drv.wait_idle()
            assert drv.app.prompt.buffer.text == "unfinished draft"
            assert len(srv.requests) == 1
            sent = srv.requests[0]["input"][0]["content"][0]["text"]
            assert sent.endswith(wake.format_wake_message("job finished", source="worker"))
            assert "unfinished draft" not in sent
        finally:
            drv.send("\x15")
            wait_until(lambda: not drv.app.prompt.buffer.text)
            drv.quit()
    finally:
        srv.close()


def test_switch_moves_wake_listener_and_session_id(tmp_path, monkeypatch, short_home):
    session.save_setting("api_base", "http://127.0.0.1:1")
    d = session.create(tmp_path, interactive=True)
    monkeypatch.setenv("FREEHAND_SESSION_ID", d.name)
    drv = Driver(d, tmp_path)
    try:
        drv.send("/new\r")
        wait_until(lambda: drv.app.dir != d and drv.app.prompt.app.is_running)
        assert not wake.probe_wake(d)
        assert wake.probe_wake(drv.app.dir)
        assert os.environ["FREEHAND_SESSION_ID"] == drv.app.dir.name
    finally:
        drv.quit()


def test_second_listener_cannot_unlink_first_on_close(tmp_path):
    owner = wake.WakeServer(tmp_path, lambda _: "started")
    other = wake.WakeServer(tmp_path, lambda _: "queued")
    assert owner.start()
    try:
        assert not other.start()
        other.close()
        assert wake.send_wake(tmp_path, "still live")["status"] == "started"
    finally:
        owner.close()


def test_resume_only_dispatches_never_submitted_receipts_in_order(tmp_path, short_home):
    srv = FakeResponses([[say("one")], [say("two")]])
    try:
        session.save_setting("api_base", srv.url)
        d = session.create(tmp_path, interactive=True)
        inbox = d / ".state" / "wakes"
        unconfirmed = wake.Notice("worker", "may have changed files").save(inbox).claim()
        first = wake.Notice("worker", "first\n\nnotice").save(inbox)
        bad = inbox / "0.pending.json"
        bad.write_text("{")
        second = wake.Notice("worker", "second").save(inbox)
        drv = Driver(d, tmp_path)
        try:
            wait_until(lambda: drv.app.turns_started == 2, 4)
            drv.wait_idle()
            assert len(srv.requests) == 2
            assert srv.requests[0]["input"][-1]["content"][0]["text"].endswith(first.message)
            assert srv.requests[1]["input"][-1]["content"][0]["text"] == second.message
            assert "may have changed files" not in json.dumps(srv.requests)
            assert "Could not recover wake" in drv.out and "Unconfirmed wakes" in drv.out
            assert set(inbox.iterdir()) == {unconfirmed, bad}
        finally:
            drv.quit()
    finally:
        srv.close()


def test_wake_rejected_before_ack_if_it_cannot_be_saved(tmp_path, short_home):
    session.save_setting("api_base", "http://127.0.0.1:1")
    d = session.create(tmp_path, interactive=True)
    drv = Driver(d, tmp_path)
    try:
        (d / ".state" / "wakes").touch()
        with pytest.raises(wake.WakeUnavailable):
            wake.send_wake(d, "failed receipt")
        assert not drv.app._wake_pending and not drv.app.turns_started
    finally:
        drv.quit()


def receipt(d, key):
    return json.loads((d / '.state' / 'wake-receipts' / f'{key}.json').read_text())


def test_tracked_wake_recovers_lost_interrupt_and_deduplicates_busy_and_completed(tmp_path, short_home, monkeypatch):
    import threading
    gate = threading.Event()
    srv = FakeResponses([lambda _: (gate.wait(8), [say('one')])[1], [say('two')]])
    session.save_setting('api_base', srv.url)
    d = session.create(tmp_path, interactive=True)
    monkeypatch.setattr(wake, 'RECOVERY_SECONDS', 0.1)
    drv = Driver(d, tmp_path)
    first, second = 'a' * 32, 'b' * 32
    try:
        drv.send('draft')
        wait_until(lambda: drv.app.prompt.buffer.text == 'draft')
        interrupt = drv.app.prompt.interrupt_for_wake
        with monkeypatch.context() as m:
            m.setattr(drv.app.prompt, 'interrupt_for_wake', lambda: False)
            res = wake.send_wake(d, 'first', wake_id=first)
            assert res['status'] == 'delivered' and res['wake_id'] == first
            assert receipt(d, first)['state'] == 'delivered' and not srv.requests
            assert wake.send_wake(d, 'first', wake_id=first)['duplicate']
            assert len(drv.app._wake_pending) == 1
        assert drv.app.prompt.interrupt_for_wake == interrupt
        wait_until(lambda: len(srv.requests) == 1, 4, 'watchdog retry of missed prompt interrupt')
        assert receipt(d, first)['state'] == 'started'
        assert wake.send_wake(d, 'first', wake_id=first)['duplicate']
        assert wake.send_wake(d, 'second', wake_id=second)['status'] == 'delivered'
        assert receipt(d, second)['state'] == 'delivered' and len(drv.app._wake_pending) == 1
        gate.set()
        wait_until(lambda: receipt(d, second)['state'] == 'completed', 5)
        drv.wait_idle()
        assert wake.send_wake(d, 'first', wake_id=first)['duplicate']
        with pytest.raises(wake.WakeUnavailable):
            wake.send_wake(d, 'changed', wake_id=first)
        with pytest.raises(wake.WakeUnavailable):
            wake.send_wake(d, 'bad', wake_id='../escape')
        assert len(srv.requests) == 2 and drv.app.prompt.buffer.text == 'draft'
        for key in (first, second):
            r = receipt(d, key)
            assert r['delivered_at'] <= r['started_at'] <= r['completed_at'] and r['state'] == 'completed'
            assert 'text' not in r and r['session_id'] == d.name and r['wake_id'] == key
        assert not list((d / '.state/wakes').iterdir())
    finally:
        gate.set()
        drv.send('\x15')
        wait_until(lambda: not drv.app.prompt.buffer.text)
        drv.quit()
        srv.close()


def test_failed_wake_never_claims_success_or_replays(tmp_path, short_home, monkeypatch):
    session.save_setting('api_base', 'http://127.0.0.1:1')
    d = session.create(tmp_path, interactive=True)
    drv = Driver(d, tmp_path)
    key = 'd' * 32
    try:
        monkeypatch.setattr(drv.app.agent, 'submit', lambda *a, **kw: ('error', 'preflight failed'))
        wake.send_wake(d, 'held', wake_id=key)
        wait_until(lambda: receipt(d, key)['state'] == 'failed', 4)
        assert 'started_at' not in receipt(d, key) and 'completed_at' not in receipt(d, key)
        assert wake.send_wake(d, 'held', wake_id=key)['duplicate']
        assert drv.app.turns_started == 1 and list((d / '.state/wakes').glob('*.unconfirmed.json'))
    finally:
        drv.quit()


def test_restore_never_replays_claimed_or_changed_tracked_body(tmp_path, short_home):
    srv = FakeResponses([[say('received')]])
    try:
        session.save_setting('api_base', srv.url)
        d = session.create(tmp_path, interactive=True)
        directory = d / '.state/wakes'
        wake.Notice('job', 'claimed', wake_id='a' * 32).save(directory).claim()
        changed = wake.Notice('job', 'original', wake_id='b' * 32).save(directory).pending
        changed.write_text(changed.read_text().replace('original', 'tampered'))
        wake.Notice('job', 'unclaimed', wake_id='c' * 32).save(directory)
        drv = Driver(d, tmp_path)
        try:
            wait_until(lambda: receipt(d, 'c' * 32)['state'] == 'completed', 5)
            assert wake.send_wake(d, 'claimed', source='job', wake_id='a' * 32)['duplicate']
            assert len(srv.requests) == 1 and 'tampered' not in json.dumps(srv.requests)
            assert receipt(d, 'a' * 32)['state'] == 'claimed'
        finally:
            drv.quit()
    finally:
        srv.close()


def test_busy_untracked_wake_persists_durably_across_turn_error_and_unpauses(tmp_path, short_home, monkeypatch):
    import threading
    gate = threading.Event()
    srv = FakeResponses([[say('delivered after error')]])
    session.save_setting('api_base', srv.url)
    d = session.create(tmp_path, interactive=True)
    monkeypatch.setattr(wake, 'RECOVERY_SECONDS', 0.1)
    drv = Driver(d, tmp_path)
    orig_submit = drv.app.agent.submit
    calls = {'n': 0}

    def flaky_submit(*a, **kw):
        calls['n'] += 1
        if calls['n'] == 1:
            gate.wait(5)
            return ('error', 'transient failure')
        return orig_submit(*a, **kw)

    try:
        monkeypatch.setattr(drv.app.agent, 'submit', flaky_submit)
        drv.send('first turn\r')
        wait_until(lambda: drv.app.busy, 3, 'first turn busy')
        res = wake.send_wake(d, 'bus notice while busy', source='bus:worker')
        assert res['ok'] and res['status'] == 'queued'
        # Must be durably persisted on disk instead of volatile in-memory queue.
        assert list((d / '.state/wakes').glob('*.pending.json'))
        assert not drv.app.queued
        gate.set()
        wait_until(lambda: len(srv.requests) == 1, 5, 'durable wake dispatched after failed busy turn')
        drv.wait_idle()
        assert srv.requests[0]['input'][-1]['content'][0]['text'].endswith(
            wake.format_wake_message('bus notice while busy', source='bus:worker')
        )
        assert not drv.app.prompt.buffer.text
        assert not list((d / '.state/wakes').glob('*.pending.json'))
    finally:
        gate.set()
        drv.quit()
        srv.close()


def test_has_unresolved_wakes_ignores_terminal_and_superseded(tmp_path):
    from freehand.ui import _has_unresolved_wakes

    sdir = tmp_path / "sess"
    wakes = sdir / ".state" / "wakes"
    receipts = sdir / ".state" / "wake-receipts"
    log_dir = sdir / "log"
    wakes.mkdir(parents=True)
    receipts.mkdir(parents=True)
    log_dir.mkdir(parents=True)

    assert not _has_unresolved_wakes(sdir)

    key_active = "a" * 32
    active = wakes / f"{key_active}.unconfirmed.json"
    active.write_text('{"source":"x","text":"hi"}')
    (receipts / f"{key_active}.json").write_text('{"state":"started"}')
    assert _has_unresolved_wakes(sdir)

    # Terminal receipt clears unresolved_effects even if the historical file stays on disk.
    (receipts / f"{key_active}.json").write_text('{"state":"failed"}')
    assert not _has_unresolved_wakes(sdir)

    # Legacy or stuck-started unconfirmed file strictly older than a newer journal write is historical.
    legacy = wakes / "1798000000-deadbeef.unconfirmed.json"
    legacy.write_text('{"source":"x","text":"old"}')
    assert _has_unresolved_wakes(sdir)
    journal = log_dir / "journal.jsonl"
    journal.write_text('{"kind":"turn"}\n')
    os.utime(legacy, ns=(journal.stat().st_mtime_ns - 10_000_000, journal.stat().st_mtime_ns - 10_000_000))
    assert not _has_unresolved_wakes(sdir)

