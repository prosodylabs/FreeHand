"""Tests ensuring WakeServer always unlinks only its owned wake.sock on exit or signal."""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from freehand.wake import WakeServer


def _child_script(session_dir: Path, action: str) -> str:
    return f"""
import os, signal, sys, time
from pathlib import Path
from freehand.wake import WakeServer
if {action!r} in ("SIGTERM", "SIGHUP"):
    signal.signal(getattr(signal, {action!r}), signal.SIG_DFL)
srv = WakeServer(Path({str(session_dir)!r}), lambda n: None)
assert srv.start(), "failed to bind wake.sock"
sys.stdout.write("READY\\n")
sys.stdout.flush()
if {action!r} == "exit":
    sys.exit(0)
time.sleep(10)
"""


def test_close_unlinks_owned_socket_and_ignores_replacement(tmp_path: Path) -> None:
    srv = WakeServer(tmp_path, lambda n: None)
    assert srv.start()
    sock_path = tmp_path / "wake.sock"
    assert sock_path.exists()
    # Replace wake.sock with a different inode to prove close() never unlinks a newer listener's file.
    sock_path.unlink()
    other = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        other.bind(str(sock_path))
        other_ino = sock_path.lstat().st_ino
        srv.close()
        assert sock_path.exists()
        assert sock_path.lstat().st_ino == other_ino
    finally:
        other.close()
        sock_path.unlink(missing_ok=True)


def test_normal_exit_unlinks_socket_via_atexit(tmp_path: Path) -> None:
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    proc = subprocess.run(
        [sys.executable, "-c", _child_script(tmp_path, "exit")],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0, proc.stderr
    assert "READY" in proc.stdout
    assert not (tmp_path / "wake.sock").exists()


@pytest.mark.parametrize("sig_name", ["SIGTERM", "SIGHUP"])
def test_signal_unlinks_socket_and_preserves_signal_exit(tmp_path: Path, sig_name: str) -> None:
    sig = getattr(signal, sig_name)
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    proc = subprocess.Popen(
        [sys.executable, "-c", _child_script(tmp_path, sig_name)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "READY"
        assert (tmp_path / "wake.sock").exists()
        proc.send_signal(sig)
        rc = proc.wait(timeout=5)
        assert rc == -sig
        assert not (tmp_path / "wake.sock").exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_non_main_thread_start_and_close_cleanly(tmp_path: Path) -> None:
    errors: list[BaseException] = []

    def run() -> None:
        try:
            srv = WakeServer(tmp_path, lambda n: None)
            assert srv.start()
            assert (tmp_path / "wake.sock").exists()
            srv.close()
            assert not (tmp_path / "wake.sock").exists()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=run)
    t.start()
    t.join(timeout=5)
    assert not errors


def test_non_terminating_sighup_keeps_socket_alive(tmp_path: Path) -> None:
    script = f"""
import signal, sys
from pathlib import Path
from freehand.wake import WakeServer, probe_wake
called = []
def handler(signum, frame):
    called.append(signum)
signal.signal(signal.SIGHUP, handler)
srv = WakeServer(Path({str(tmp_path)!r}), lambda n: None)
assert srv.start()
signal.raise_signal(signal.SIGHUP)
assert called == [signal.SIGHUP]
assert (Path({str(tmp_path)!r}) / "wake.sock").exists()
assert probe_wake(Path({str(tmp_path)!r})) is True
srv.close()
assert not (Path({str(tmp_path)!r}) / "wake.sock").exists()
assert signal.getsignal(signal.SIGHUP) is handler
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=10)
    assert proc.returncode == 0, proc.stderr


def test_signal_handlers_restore_after_cross_thread_close_and_multiple_servers(tmp_path: Path) -> None:
    d1, d2 = tmp_path / "a", tmp_path / "b"
    d1.mkdir()
    d2.mkdir()
    script = f"""
import signal, threading
from pathlib import Path
from freehand.wake import WakeServer
signal.signal(signal.SIGTERM, signal.SIG_DFL)
signal.signal(signal.SIGHUP, signal.SIG_DFL)
a = WakeServer(Path({str(d1)!r}), lambda n: None)
b = WakeServer(Path({str(d2)!r}), lambda n: None)
assert a.start() and b.start()
# Closing A from a worker thread must not leave handlers leaked once B closes on main.
t = threading.Thread(target=a.close)
t.start()
t.join(timeout=5)
assert signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
b.close()
assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
assert signal.getsignal(signal.SIGHUP) is signal.SIG_DFL
assert not (Path({str(d1)!r}) / "wake.sock").exists()
assert not (Path({str(d2)!r}) / "wake.sock").exists()
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=10)
    assert proc.returncode == 0, proc.stderr


def test_concurrent_unregister_during_sigterm_preserves_exit_and_remaining_socket(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    script = f"""
import linecache, os, signal, sys, threading, time, weakref
from pathlib import Path
from freehand import wake

first = wake.WakeServer(Path({str(first)!r}), lambda n: None)
second = wake.WakeServer(Path({str(second)!r}), lambda n: None)
assert first.start() and second.start()
paused = threading.Event()
resume = threading.Event()
errors = []
cleanup_first_line = wake._unlink_all_live_wake_servers.__code__.co_firstlineno
wake_file = wake.__file__
weakref_file = weakref.WeakSet.__iter__.__code__.co_filename


def pause_cleanup():
    paused.set()
    if not resume.wait(5):
        raise RuntimeError("timed out waiting to resume signal cleanup")


def trace(frame, event, arg):
    if event != "line" or paused.is_set():
        return trace
    filename = frame.f_code.co_filename
    source_line = linecache.getline(filename, frame.f_lineno).strip()
    snapshot_iteration = (
        filename == wake_file
        and frame.f_code.co_name == "_unlink_all_live_wake_servers"
        and frame.f_lineno == cleanup_first_line + 1
        and source_line == "for server_ref in _LIVE_WAKE_SERVERS:"
    )
    weakset_yield = (
        filename == weakref_file
        and frame.f_code.co_name == "__iter__"
        and source_line.startswith("yield")
    )
    if snapshot_iteration or weakset_yield:
        pause_cleanup()
    return trace


def unregister_first():
    try:
        if not paused.wait(5):
            raise RuntimeError("signal cleanup was not paused")
        first.close()
    except BaseException as exc:
        errors.append(exc)
    finally:
        resume.set()


worker = threading.Thread(target=unregister_first)
worker.start()
sys.settrace(trace)
os.kill(os.getpid(), signal.SIGTERM)
time.sleep(10)
if errors:
    raise RuntimeError(errors)
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    proc = subprocess.Popen(
        [sys.executable, "-c", script], env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        returncode = proc.wait(timeout=10)
        assert returncode == -signal.SIGTERM, proc.stderr.read()
        assert not (first / "wake.sock").exists()
        assert not (second / "wake.sock").exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


@pytest.mark.parametrize("action", ["exit", "SIGTERM"])
def test_fork_child_cleanup_does_not_unlink_parent_sockets(tmp_path: Path, action: str) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    script = f"""
import os, signal, sys
from pathlib import Path
from freehand.wake import WakeServer, probe_wake

first = WakeServer(Path({str(first)!r}), lambda n: None)
second = WakeServer(Path({str(second)!r}), lambda n: None)
assert first.start() and second.start()
servers = (first, second)
directories = (first.session_dir, second.session_dir)
inodes = tuple((directory / "wake.sock").lstat().st_ino for directory in directories)
pid = os.fork()
if pid == 0:
    if {action!r} == "exit":
        sys.exit(0)
    os.kill(os.getpid(), signal.SIGTERM)
    os._exit(120)
_, status = os.waitpid(pid, 0)
expected = 0 if {action!r} == "exit" else -signal.SIGTERM
assert os.waitstatus_to_exitcode(status) == expected, status
assert all(server._thread is not None and server._thread.is_alive() for server in servers)
for directory, inode in zip(directories, inodes):
    assert (directory / "wake.sock").lstat().st_ino == inode
    assert probe_wake(directory)
for server in servers:
    server.close()
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    proc = subprocess.run(
        [sys.executable, "-c", script], env=env,
        capture_output=True, text=True, timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
