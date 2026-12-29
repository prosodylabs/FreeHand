"""Adversarial tests for guarded_project_note: v1 receiver and runtime-owned admission_epoch."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import time

import pytest

from freehand import phonechat, wake

BIND = {"project_id": "sample-team", "ownership_revision": 3}
KEY = "a" * 32


def _rpc(path: Path, raw: bytes | dict, timeout: float = 2.0) -> dict:
    payload = raw if isinstance(raw, bytes) else (json.dumps(raw, allow_nan=False).encode("utf-8") + b"\n")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(str(path))
        sock.sendall(payload)
        chunks: list[bytes] = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
            if b"\n" in data:
                break
    return json.loads(b"".join(chunks).decode("utf-8"))


def _generation(path: Path) -> str:
    info = path.lstat()
    return f"{os.getpid()}:{info.st_dev}:{info.st_ino}:{info.st_ctime_ns}"


def _digest(source: str, text: str) -> str:
    return hashlib.sha256(json.dumps([source, text]).encode()).hexdigest()


def _receipt_path(sdir: Path, key: str) -> Path:
    return sdir / ".state" / "wake-receipts" / f"{key}.json"


def _make_frame(sdir: Path, sid: str, view: dict, epoch: int, *, wake_id: str = KEY,
                text: str = "Review verified return.", source: str = "athena:project",
                expires_at: float | None = None, binding: dict | None = None,
                generation: str | None = None, event_seq: int | None = None,
                admission_epoch: int | None = None) -> dict:
    return {
        "op": "project.note_if_settled",
        "version": 1,
        "session_id": sid,
        "source": source,
        "text": text,
        "wake_id": wake_id,
        "expected": {
            "binding": BIND if binding is None else binding,
            "generation": _generation(sdir / "wake.sock") if generation is None else generation,
            "event_seq": view["event_seq"] if event_seq is None else event_seq,
            "admission_epoch": epoch if admission_epoch is None else admission_epoch,
            "expires_at": time.time() + 30 if expires_at is None else expires_at,
        },
    }


@pytest.fixture
def env(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        root = Path(tmp)
        monkeypatch.setenv("FREEHAND_HOME", tmp)
        monkeypatch.setenv("XDG_STATE_HOME", tmp)
        monkeypatch.setenv("FREEHAND_PHONE_CHAT", "1")
        hub = stack.enter_context(socket.socket(socket.AF_UNIX))
        hub_path = root / "agents" / "mobile" / "hub.sock"
        hub_path.parent.mkdir(parents=True)
        hub.bind(str(hub_path))
        hub.listen(64)

        def start(sid: str = "sess-1", *, on_wake=None, admission_check=None,
                  with_chat: bool = True, enrol: bool = True, settle: bool = True):
            sdir = root / sid
            sdir.mkdir(exist_ok=True)
            state = {
                "readiness": "idle",
                "busy": False,
                "draft": False,
                "pending": 0,
                "outstanding_tools": 0,
                "waiting_capacity": False,
                "unresolved_effects": False,
                "last_turn_result": None,
                "active_turn": None,
            }
            calls: list[dict] = []
            lock = threading.RLock()

            def default_on_wake(payload: dict) -> str:
                calls.append(payload)
                wake.Notice(payload["source"], payload["text"], wake_id=payload["wake_id"]).save(
                    sdir / ".state" / "wakes"
                )
                return "delivered"

            srv = wake.WakeServer(
                sdir,
                on_wake or default_on_wake,
                on_chat=(lambda msg: "started") if with_chat else None,
                inspect=(lambda: dict(state)) if with_chat else None,
                queue_lock=lock,
                get_model=lambda: {"model": "gpt-6.3-astra"},
                set_model=lambda m, e, p, d: {"model": m},
                admission_check=admission_check,
            )
            assert srv.start()
            stack.callback(srv.close)
            if enrol and srv.contract is not None:
                res = _rpc(srv.path, {
                    "op": "session.control", "version": 2, "session_id": sid,
                    "action": "enrol", "brief": "mission", **BIND,
                })
                assert res["ok"], res
                if settle:
                    sub = _rpc(srv.path, {
                        "op": "session.submit", "version": 2, "session_id": sid,
                        "requestId": "f" * 32, "kind": "work_event", "text": "seed", **BIND,
                    })
                    assert sub["ok"], sub
                    turn = srv.contract.take()
                    assert turn is not None
                    srv.contract.finish(turn, True)
            return srv, sdir, state, calls, lock

        yield start


def _inspect_and_epoch(srv: wake.WakeServer, sid: str) -> tuple[dict, int]:
    view = _rpc(srv.path, {"op": "session.inspect", "version": 2, "session_id": sid})
    assert view["ok"] is True
    assert "admission_epoch" not in view
    ep = _rpc(srv.path, {"op": "session.admission_epoch", "version": 2, "session_id": sid})
    assert ep["ok"] is True and type(ep["admission_epoch"]) is int and ep["admission_epoch"] > 0
    return view, ep["admission_epoch"]


def test_ping_advertises_only_with_contract_and_healthy_ledger(env):
    srv_v1, _, _, _, _ = env("v1-only", with_chat=False, enrol=False)
    ping_v1 = _rpc(srv_v1.path, {"ping": True})
    assert ping_v1["ok"] is True and ping_v1["alive"] is True and ping_v1["receipts"] == 1
    assert "guarded_project_note" not in ping_v1

    srv_unenrolled, _, _, _, _ = env("unenrolled", enrol=False)
    ping_u = _rpc(srv_unenrolled.path, {"ping": True})
    assert ping_u["guarded_project_note"] == "v1"
    ep_u = _rpc(srv_unenrolled.path, {"op": "session.admission_epoch", "version": 2, "session_id": "unenrolled"})
    assert ep_u["ok"] is False and ep_u["error"] == "not_enrolled"

    srv, sdir, _, _, _ = env("sess-ok")
    ping = _rpc(srv.path, {"ping": True})
    assert ping["guarded_project_note"] == "v1"
    assert ping["session_id"] == "sess-ok" and type(ping["receipts"]) is int and ping["receipts"] == 1

    # Simulate broken ledger -> ping stops advertising and guarded op refuses.
    assert srv.contract is not None
    srv.contract.db.close()
    srv.contract.db = None
    assert "guarded_project_note" not in _rpc(srv.path, {"ping": True})
    assert _rpc(srv.path, {"op": "project.note_if_settled", "version": 1})["ok"] is False


def test_admission_epoch_monotonic_on_all_transitions(env):
    srv, sdir, state, calls, _ = env("sess-ep")
    view0, e0 = _inspect_and_epoch(srv, "sess-ep")

    # Ordinary wake advances epoch.
    w = _rpc(srv.path, {"source": "worker", "text": "hello", "wake_id": "b" * 32})
    assert w["ok"] is True
    _, e1 = _inspect_and_epoch(srv, "sess-ep")
    assert e1 > e0

    # Control pause / resume advance epoch.
    assert _rpc(srv.path, {"op": "session.control", "version": 2, "session_id": "sess-ep",
                           "action": "pause", **BIND})["ok"]
    _, e2 = _inspect_and_epoch(srv, "sess-ep")
    assert e2 > e1
    assert _rpc(srv.path, {"op": "session.control", "version": 2, "session_id": "sess-ep",
                           "action": "resume", **BIND})["ok"]
    _, e3 = _inspect_and_epoch(srv, "sess-ep")
    assert e3 > e2

    # set_model advances epoch.
    assert _rpc(srv.path, {"op": "session.set_model", "version": 2, "session_id": "sess-ep",
                           "model": "gpt-6.3-astra", **BIND})["ok"]
    _, e4 = _inspect_and_epoch(srv, "sess-ep")
    assert e4 > e3

    # submit -> take -> finish each advance epoch.
    assert _rpc(srv.path, {"op": "session.submit", "version": 2, "session_id": "sess-ep",
                           "requestId": "c" * 32, "kind": "work_event", "text": "turn2", **BIND})["ok"]
    _, e5 = _inspect_and_epoch(srv, "sess-ep")
    assert e5 > e4
    turn = srv.contract.take()
    assert turn is not None
    _, e6 = _inspect_and_epoch(srv, "sess-ep")
    assert e6 > e5
    srv.contract.finish(turn, True)
    _, e7 = _inspect_and_epoch(srv, "sess-ep")
    assert e7 > e6

    # Explicit revoke_admission advances epoch.
    e8 = srv.contract.revoke_admission()
    assert type(e8) is int and e8 > e7


def test_guarded_note_accepts_exact_frame_once_and_rotates_epoch(env):
    srv, sdir, state, calls, _ = env("sess-ok")
    view, epoch = _inspect_and_epoch(srv, "sess-ok")
    frame = _make_frame(sdir, "sess-ok", view, epoch)
    reply = _rpc(srv.path, frame)
    assert reply == {"ok": True, "status": "delivered", "wake_id": KEY, "session_id": "sess-ok"}
    assert len(calls) == 1
    assert (sdir / ".state" / "wakes" / f"{KEY}.pending.json").is_file()
    saved = json.loads(_receipt_path(sdir, KEY).read_text())
    assert saved["wake_id"] == KEY and saved["session_id"] == "sess-ok"
    assert saved["digest"] == _digest("athena:project", frame["text"])
    assert saved["state"] == "delivered"

    # Replaying exact same frame is rejected and never requeues.
    replay = _rpc(srv.path, frame)
    assert replay["ok"] is False and len(calls) == 1

    # Even with fresh event_seq and fresh epoch, duplicate wake_id is refused.
    view2, epoch2 = _inspect_and_epoch(srv, "sess-ok")
    assert epoch2 > epoch and view2["event_seq"] > view["event_seq"]
    dup = _rpc(srv.path, _make_frame(sdir, "sess-ok", view2, epoch2, wake_id=KEY))
    assert dup == {"ok": False, "error": "duplicate"}
    assert len(calls) == 1

    # Reusing wake_id with different text is refused as conflict.
    conflict = _rpc(srv.path, _make_frame(sdir, "sess-ok", view2, epoch2, wake_id=KEY, text="Different text"))
    assert conflict == {"ok": False, "error": "conflict"}
    assert len(calls) == 1


def test_guarded_note_rejects_unauthorized_and_malformed_frames(env, monkeypatch):
    srv, sdir, _, calls, _ = env("sess-bad")
    view, epoch = _inspect_and_epoch(srv, "sess-bad")
    good = _make_frame(sdir, "sess-bad", view, epoch)

    # Non-hub peer rejected.
    with monkeypatch.context() as m:
        m.setattr(phonechat, "hub_peer", lambda conn: False)
        assert _rpc(srv.path, good) == {"ok": False, "error": "unauthorized"}

    # Duplicate JSON key rejected.
    dup_json = ('{"op":"project.note_if_settled","op":"project.note_if_settled","version":1}\n').encode()
    assert _rpc(srv.path, dup_json)["ok"] is False

    # Oversized frame rejected.
    huge = json.dumps(dict(good, text="x" * (wake.MAX_PAYLOAD_BYTES + 10))).encode() + b"\n"
    assert _rpc(srv.path, huge)["ok"] is False

    bad_frames = [
        dict(good, extra=1),
        {k: v for k, v in good.items() if k != "wake_id"},
        dict(good, version=True),
        dict(good, version=2),
        dict(good, source="external"),
        dict(good, session_id="other"),
        dict(good, wake_id="NOTHEX"),
        dict(good, text="  leading"),
        dict(good, text="bad\x00char"),
        dict(good, text=""),
        dict(good, expected=dict(good["expected"], extra=1)),
        dict(good, expected=dict(good["expected"], binding={"project_id": "sample-team", "ownership_revision": True})),
        dict(good, expected=dict(good["expected"], binding={"project_id": "other", "ownership_revision": 3})),
        dict(good, expected=dict(good["expected"], binding={"project_id": "sample-team", "ownership_revision": 2})),
        dict(good, expected=dict(good["expected"], generation="0:0:0:0")),
        dict(good, expected=dict(good["expected"], event_seq=view["event_seq"] + 1)),
        dict(good, expected=dict(good["expected"], event_seq=True)),
        dict(good, expected=dict(good["expected"], admission_epoch=epoch + 1)),
        dict(good, expected=dict(good["expected"], admission_epoch=True)),
        dict(good, expected=dict(good["expected"], admission_epoch=0)),
        dict(good, expected=dict(good["expected"], expires_at=time.time() - 1)),
        dict(good, expected=dict(good["expected"], expires_at=True)),
    ]
    for bad in bad_frames:
        res = _rpc(srv.path, bad)
        assert res["ok"] is False, bad
    assert not calls

    # Non-finite expires_at rejected.
    nan_raw = json.dumps(dict(good, expected=dict(good["expected"], expires_at=float("nan"))), allow_nan=True)
    assert _rpc(srv.path, (nan_raw + "\n").encode())["ok"] is False
    assert not calls


@pytest.mark.parametrize("mutation", [
    {"busy": True},
    {"draft": True},
    {"pending": 1},
    {"outstanding_tools": 1},
    {"active_turn": "local-1"},
    {"waiting_capacity": True},
    {"unresolved_effects": True},
    {"readiness": "paused"},
    {"readiness": "blocked"},
    {"readiness": "queued"},
    {"last_turn_result": "failed"},
    {"quota_paused": True},
])
def test_guarded_note_rejects_unsettled_ui_states(env, mutation):
    srv, sdir, state, calls, _ = env("sess-ui")
    view, epoch = _inspect_and_epoch(srv, "sess-ui")
    frame = _make_frame(sdir, "sess-ui", view, epoch)
    state.update(mutation)
    res = _rpc(srv.path, frame)
    assert res["ok"] is False and res["error"] == "unsettled"
    assert not calls and not _receipt_path(sdir, KEY).exists()


def test_guarded_note_respects_admission_check_and_symlink_and_expiry_edge(env, monkeypatch):
    allowed = {"ok": False}
    srv, sdir, state, calls, _ = env("sess-chk", admission_check=lambda req: allowed["ok"])
    view, epoch = _inspect_and_epoch(srv, "sess-chk")
    frame = _make_frame(sdir, "sess-chk", view, epoch)
    assert _rpc(srv.path, frame) == {"ok": False, "error": "refused"}
    assert not calls

    # Symlinked wakes directory refused.
    allowed["ok"] = True
    wakes_dir = sdir / ".state" / "wakes"
    other = sdir / "elsewhere"
    other.mkdir()
    wakes_dir.symlink_to(other)
    assert _rpc(srv.path, frame) == {"ok": False, "error": "unavailable"}
    assert not calls
    wakes_dir.unlink()

    # Exact equality expires_at == now is rejected.
    now = 1_800_000_000.0
    monkeypatch.setattr(wake.time, "time", lambda: now)
    eq_frame = _make_frame(sdir, "sess-chk", view, epoch, expires_at=now)
    assert _rpc(srv.path, eq_frame) == {"ok": False, "error": "expired"}
    assert not calls


def test_concurrent_race_only_one_delivery_and_mutator_order(env):
    srv, sdir, state, calls, lock = env("sess-race")
    view, epoch = _inspect_and_epoch(srv, "sess-race")
    f1 = _make_frame(sdir, "sess-race", view, epoch, wake_id="1" * 32)
    f2 = _make_frame(sdir, "sess-race", view, epoch, wake_id="2" * 32)
    results: list[dict] = []
    barrier = threading.Barrier(2)

    def send(frame):
        barrier.wait()
        results.append(_rpc(srv.path, frame))

    t1 = threading.Thread(target=send, args=(f1,))
    t2 = threading.Thread(target=send, args=(f2,))
    t1.start()
    t2.start()
    t1.join(5)
    t2.join(5)
    assert len(results) == 2
    assert sum(1 for r in results if r.get("ok") is True) == 1
    assert sum(1 for r in results if r.get("ok") is False) == 1
    assert len(calls) == 1

    # Draft / submit winning the lock first vetoes the waiting guarded note.
    view3, epoch3 = _inspect_and_epoch(srv, "sess-race")
    f3 = _make_frame(sdir, "sess-race", view3, epoch3, wake_id="3" * 32)
    with lock:
        res_holder: list[dict] = []
        t3 = threading.Thread(target=lambda: res_holder.append(_rpc(srv.path, f3)))
        t3.start()
        time.sleep(0.05)
        state["draft"] = True
    t3.join(5)
    assert res_holder == [{"ok": False, "error": "unsettled"}]
    assert len(calls) == 1


def test_crash_missing_receipt_lost_ack_and_restart_recovery(env):
    # on_wake fails to persist receipt -> returns unavailable, never ok:true.
    srv_bad, sdir_bad, _, _, _ = env("sess-norec", on_wake=lambda p: "delivered")
    view_b, epoch_b = _inspect_and_epoch(srv_bad, "sess-norec")
    res_b = _rpc(srv_bad.path, _make_frame(sdir_bad, "sess-norec", view_b, epoch_b))
    assert res_b == {"ok": False, "error": "unavailable"}

    # Lost ACK: server saves durable notice + receipt before reply fails to reach client.
    srv, sdir, _, calls, _ = env("sess-lost")
    view, epoch = _inspect_and_epoch(srv, "sess-lost")
    frame = _make_frame(sdir, "sess-lost", view, epoch, wake_id="e" * 32)
    # Send frame and immediately close client socket without waiting for ACK.
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.connect(str(srv.path))
        sock.sendall(json.dumps(frame).encode("utf-8") + b"\n")
    deadline = time.time() + 2.0
    while time.time() < deadline and not _receipt_path(sdir, "e" * 32).exists():
        time.sleep(0.01)
    assert _receipt_path(sdir, "e" * 32).is_file()
    saved = json.loads(_receipt_path(sdir, "e" * 32).read_text())
    assert saved["state"] == "delivered" and saved["digest"] == _digest("athena:project", frame["text"])
    assert len(calls) == 1
    # Retry with same frame never requeues.
    retry = _rpc(srv.path, frame)
    assert retry["ok"] is False and len(calls) == 1

    # Simulated crash restart with a 'started' input bumps epoch and refuses guarded note.
    assert _rpc(srv.path, {
        "op": "session.submit", "version": 2, "session_id": "sess-lost",
        "requestId": "d" * 32, "kind": "work_event", "text": "inflight", **BIND,
    })["ok"]
    assert srv.contract.take() is not None
    _, pre_crash_epoch = _inspect_and_epoch(srv, "sess-lost")
    srv.close()

    srv2, sdir2, _, calls2, _ = env("sess-lost", enrol=False)
    assert srv2.contract is not None and srv2.contract.recovery == "d" * 32
    view_r, post_crash_epoch = _inspect_and_epoch(srv2, "sess-lost")
    assert post_crash_epoch > pre_crash_epoch
    assert _rpc(srv2.path, _make_frame(sdir2, "sess-lost", view_r, post_crash_epoch, wake_id="9" * 32)) == {
        "ok": False, "error": "recovery_required",
    }
    assert not calls2
