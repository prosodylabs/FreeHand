"""One socket owner, one durable input queue. Only the terminal takes turns from it."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
from typing import Callable
from uuid import uuid4

CAPABILITIES = dict.fromkeys("attach submit lookup observe inspect control recover enrol release model_switch".split(), True)
RETAIN = 96  # Even a whole ring, plus a recovery snapshot, fits a 64 KiB reply.
BINDING = {"project_id", "ownership_revision"}
KINDS = ("owner_turn", "athena_guidance", "work_event")


@dataclass(frozen=True)
class Turn:
    request_id: str
    turn_id: str
    text: str
    context: Path | None  # None means a private, native owner turn.


class Refused(ValueError):
    pass


def require(condition: object, error: str = "invalid_request") -> None:
    if not condition:
        raise Refused(error)


def valid_text(value: object, limit: int) -> bool:
    return (isinstance(value, str) and bool(value.strip()) and len(value.encode()) <= limit
            and not re.search(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", value))


class SessionContract:
    def __init__(self, directory: Path, inspect: Callable[[], dict], *, lock=None,
                 notify: Callable[[], None] | None = None, interrupt: Callable[[], None] | None = None,
                 get_model: Callable[[], dict] | None = None,
                 set_model: Callable[[str, str | None, bool, bool], dict] | None = None,
                 on_resume: Callable[[], None] | None = None):
        import fcntl  # The authenticated listener is Linux-only.

        self.sid, self.inspect = directory.name, inspect
        self.lock = lock or threading.RLock()
        self.notify, self.interrupt = notify, interrupt
        self.get_model, self.set_model = get_model, set_model
        self.on_resume = on_resume
        self.root = directory / ".state/session-contract"
        self.db: sqlite3.Connection | None = None
        self.recovery: str | None = None
        # Lock the directory before testing or removing a stale socket. No ledger for v1-only use.
        self.fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.root.exists() or self.root.is_symlink():
                self._open()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        with self.lock:
            if self.db is not None:
                self.db.close()
                self.db = None
            if self.fd >= 0:
                os.close(self.fd)
                self.fd = -1

    def _open(self) -> None:
        path = self.root / "ledger.sqlite3"
        if self.fd < 0 or self.root.parent.is_symlink() or self.root.is_symlink() or path.is_symlink():
            return
        new = not self.root.exists()
        if not new and not path.is_file():
            return  # Never recreate missing history as an empty queue.
        db = None
        try:
            if new:
                self.root.mkdir(mode=0o700, parents=True)
            db = sqlite3.connect(path, timeout=0.5, check_same_thread=False)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA synchronous=FULL")
            with db:
                if new:
                    db.execute("CREATE TABLE session (sid TEXT, revision INTEGER, project TEXT, context TEXT, "
                               "paused INTEGER, last_result TEXT)")
                    db.execute("INSERT INTO session VALUES (?,0,NULL,NULL,0,NULL)", (self.sid,))
                    db.execute("CREATE TABLE assignments (context TEXT PRIMARY KEY, project TEXT, shared TEXT)")
                    db.execute("CREATE TABLE inputs (id TEXT PRIMARY KEY, payload TEXT, kind TEXT, state TEXT, "
                               "turn TEXT, attempt TEXT, interrupted INTEGER DEFAULT 0)")
                    db.execute("CREATE INDEX queue ON inputs(state)")
                    db.execute("CREATE TABLE events (seq INTEGER PRIMARY KEY AUTOINCREMENT, data TEXT)")
                db.execute("CREATE TABLE IF NOT EXISTS admission ("
                           "id INTEGER PRIMARY KEY CHECK (id=1), epoch INTEGER NOT NULL CHECK (epoch>0))")
                db.execute("INSERT OR IGNORE INTO admission VALUES (1, 1)")
                require(db.execute("SELECT sid FROM session").fetchone()[0] == self.sid)
                require(db.execute("PRAGMA quick_check").fetchone()[0] == "ok")
                require(self._read_epoch(db) > 0)
                # No caller can receive a Turn until 'started' commits. Only claims are safe to requeue.
                self._ledger_identity = path.stat()
                self.db = db
                claimed = db.execute("SELECT id FROM inputs WHERE state='claimed'").fetchall()
                for row in claimed:
                    self._transition(row[0], "delivered")
                started = db.execute("SELECT id FROM inputs WHERE state='started'").fetchall()
                require(len(started) <= 1)
                self.recovery = started[0][0] if started else None
                if claimed or self.recovery:
                    self._bump_epoch()
        except (sqlite3.Error, OSError, ValueError, TypeError):
            if db is not None:
                db.close()
            self.db = None

    def _ledger_healthy(self) -> bool:
        if self.fd < 0 or self.db is None:
            return False
        path = self.root / "ledger.sqlite3"
        try:
            return (not self.root.is_symlink() and not self.root.parent.is_symlink()
                    and not path.is_symlink() and path.is_file()
                    and os.path.samestat(path.stat(), self._ledger_identity))
        except OSError:
            return False

    def _read_epoch(self, db: sqlite3.Connection | None = None) -> int:
        conn = self.db if db is None else db
        row = conn.execute("SELECT epoch FROM admission WHERE id=1").fetchone()
        require(row is not None and type(row[0]) is int and row[0] > 0, "unavailable")
        return row[0]

    def _bump_epoch(self) -> int:
        self.db.execute("UPDATE admission SET epoch=epoch+1 WHERE id=1")
        return self._read_epoch()

    def admission_epoch(self) -> int | None:
        """Read-only runtime-owned epoch; returns None if ledger is missing, closed or unhealthy."""
        with self.lock:
            if not self._ledger_healthy():
                return None
            try:
                return self._read_epoch()
            except (sqlite3.Error, Refused, ValueError, TypeError):
                return None

    def revoke_admission(self) -> int | None:
        """Monotonically advance admission_epoch under the contract lock; safe no-op if unopened."""
        with self.lock:
            if not self._ledger_healthy():
                return None
            try:
                with self.db:
                    return self._bump_epoch()
            except (sqlite3.Error, Refused, ValueError, TypeError):
                return None

    def _session(self) -> sqlite3.Row:
        return self.db.execute("SELECT * FROM session").fetchone()

    def _input(self, key: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM inputs WHERE id=?", (key,)).fetchone()

    def _receipt(self, key: str) -> dict:
        row = self._input(key)
        if not row:
            return dict(requestId=key, state="absent")
        return dict(requestId=key, state=row["state"], kind=row["kind"], turn_id=row["turn"], attempt_id=row["attempt"])

    def _event(self, kind: str, key: str | None = None) -> None:
        row = self._input(key) if key else None
        data = dict(session_id=self.sid, event_id=uuid4().hex, timestamp=datetime.now(timezone.utc).isoformat(),
                    kind=kind, cause=key or "control", turn_id=row["turn"] if row else None,
                    attempt_id=row["attempt"] if row else None)
        seq = self.db.execute("INSERT INTO events(data) VALUES (?)", (json.dumps(data),)).lastrowid
        self.db.execute("DELETE FROM events WHERE seq<=?", (seq - RETAIN,))

    def _transition(self, key: str, state: str) -> None:
        self.db.execute("UPDATE inputs SET state=? WHERE id=?", (state, key))
        self._event(state, key)

    @staticmethod
    def _binding(session) -> dict | None:
        if session["project"]:
            return dict(project_id=session["project"], ownership_revision=session["revision"])
        return None

    def allows_wake(self) -> bool:
        """Only an explicit control fences routine wakes, not dialogue or a turn interrupt."""
        with self.lock:
            if self.db is None:
                return not self.root.exists()
            try:
                if not self._ledger_healthy():
                    return False
                row = self._session()
                return bool(row and row["sid"] == self.sid and row["paused"] == 0)
            except (sqlite3.Error, OSError):
                return False

    def active_binding(self, *, drained: bool = False) -> dict | None:
        """Read-only: never enrol, open a ledger or settle work just to assemble a request."""
        with self.lock:
            if self.db is None or self.recovery:
                return None
            try:
                path = self.root / "ledger.sqlite3"
                if (self.root.is_symlink() or self.root.parent.is_symlink() or path.is_symlink()
                        or not os.path.samestat(path.stat(), self._ledger_identity)):
                    return None
                if drained and self.db.execute(
                        "SELECT 1 FROM inputs WHERE state IN ('delivered','claimed') LIMIT 1").fetchone():
                    return None
                row = self._session()
                if row and row["sid"] == self.sid and not row["paused"]:
                    return self._binding(row)
            except (sqlite3.Error, OSError):
                pass
            return None

    def _check_binding(self, args: dict, *, project: bool = False) -> None:
        binding = self._binding(self._session())
        if binding is None:
            require(not project and not BINDING.intersection(args), "not_enrolled")
        else:
            require(type(args.get("ownership_revision")) is int and all(args.get(k) == v for k, v in binding.items()),
                    "stale_binding")

    def _shared(self, session) -> dict | None:
        if session["context"]:
            return json.loads(self.db.execute("SELECT shared FROM assignments WHERE context=?",
                                              (session["context"],)).fetchone()[0])
        return None

    def _snapshot(self, ui: dict) -> dict:
        s = self._session()
        current = self.db.execute("SELECT * FROM inputs WHERE state='started'").fetchone()
        pending = self.db.execute("SELECT count(*) FROM inputs WHERE state IN ('delivered','claimed')").fetchone()[0]
        pending += ui["pending"]
        busy = bool(current or ui["busy"])
        tools = ui.get("outstanding_tools", 0)
        waiting = bool(ui.get("waiting_capacity"))
        readiness = ui["readiness"]
        if s["paused"]:
            readiness = "paused"
        elif self.recovery or waiting or ui.get("unresolved_effects"):
            readiness = "blocked"
        elif readiness == "idle":
            readiness = "busy" if busy or tools else "queued" if pending else "idle"
        state = "waiting_capacity" if waiting else "ready" if readiness == "idle" else readiness
        snap = dict(capabilities=CAPABILITIES, binding=self._binding(s), ownership_revision=s["revision"],
                    shared=self._shared(s), state=state, readiness=readiness, busy=busy,
                    active_turn=current["turn"] if current else ui.get("active_turn"), outstanding_tools=tools,
                    interrupt_requested=bool(current and current["interrupted"]),
                    pending=pending, pending_count=pending, unresolved_effects=bool(ui.get("unresolved_effects")),
                    draft=ui["draft"], has_draft=ui["draft"], waiting_capacity=waiting, recovery_required=self.recovery,
                    last_turn_result=s["last_result"] or ui.get("last_turn_result"),
                    can_start_turn=state == "ready" and not (tools or busy or pending),
                    event_seq=self.db.execute("SELECT coalesce(max(seq),0) FROM events").fetchone()[0])
        if waiting or ui.get("quota_paused") is True:
            snap["quota_paused"] = True
            reset_at = ui.get("quota_reset_at")
            reason = ui.get("quota_reason")
            plan = ui.get("quota_plan")
            snap["quota_reset_at"] = reset_at if isinstance(reset_at, str) and reset_at.strip() else None
            snap["quota_reason"] = reason if isinstance(reason, str) and reason.strip() else None
            snap["quota_plan"] = plan if isinstance(plan, str) and plan.strip() else None
        return snap

    def receive(self, req: dict) -> dict:
        envelope = {k: req.get(k) for k in ("session_id", "op", "version")}
        op = req.get("op")
        args = {k: v for k, v in req.items() if k not in envelope}
        with self.lock:
            try:
                require(req.get("session_id") == self.sid and type(req.get("version")) is int and req["version"] == 2)
                key = args.get("requestId")
                if op in ("session.submit", "session.lookup") or "requestId" in args:
                    require(isinstance(key, str) and re.fullmatch("[0-9a-f]{32}", key))
                if op == "session.admission_epoch":
                    require(not args)
                    if self.db is None:
                        if not self.root.exists():
                            return dict(envelope, ok=False, error="not_enrolled")
                        raise sqlite3.DatabaseError
                    require(self._ledger_healthy(), "unavailable")
                    return dict(envelope, ok=True, admission_epoch=self._read_epoch())
                ui = self.inspect()  # Also fences a terminal which has switched sessions.
                if self.db is None and not self.root.exists():
                    self._open()
                if self.db is None:
                    raise sqlite3.DatabaseError
                with self.db:
                    data = self._operation(op, args, ui)
            except Refused as exc:
                return dict(envelope, ok=False, error=str(exc))
            except (sqlite3.Error, OSError, TypeError, ValueError):
                if op == "session.lookup" and "requestId" in args:
                    return dict(envelope, ok=True, requestId=args["requestId"], state="unknown")
                return dict(envelope, ok=False, error="unavailable")
            # Side effects only after the transaction commits, even when the peer drops the ACK.
            if op == "session.control" and args["action"] == "interrupt" and self.interrupt:
                self.interrupt()
            if self.notify and (op == "session.submit" or op == "session.recover" or op == "session.set_model"
                                or (op == "session.control" and args["action"] == "resume")):
                self.notify()
            if (op == "session.control" and args["action"] == "resume" and self.on_resume is not None
                    and not ui.get("busy") and not self.recovery):
                self.on_resume()
            return dict(envelope, ok=True, **data)

    def _operation(self, op: str, args: dict, ui: dict) -> dict:
        if op == "session.attach" and args:
            require(set(args) == BINDING)
            self._check_binding(args)
        elif op == "session.lookup":
            require(set(args) <= {"requestId", "expected_sha256"})
            if "expected_sha256" in args:
                # A dropped conflict response must not authenticate somebody else's input.
                row = self._input(args["requestId"])
                if row:
                    digest = hashlib.sha256(row["payload"].encode()).hexdigest()
                    require(args["expected_sha256"] == digest, "request_conflict")
            return self._receipt(args["requestId"])
        elif op == "session.submit":
            return self._submit(args)
        elif op == "session.observe":
            cursor = args.get("after_seq")
            require(set(args) == {"after_seq"} and type(cursor) is int and 0 <= cursor < 2**63)
            earliest = self.db.execute("SELECT coalesce(min(seq),1) FROM events").fetchone()[0]
            snapshot = self._snapshot(ui)
            gap = cursor < earliest - 1 or cursor > snapshot["event_seq"]
            events = [dict(json.loads(data), seq=seq) for seq, data in self.db.execute(
                "SELECT seq,data FROM events WHERE seq>? ORDER BY seq", (cursor,))]
            return dict(events=events, gap=gap, earliest_seq=earliest, event_seq=snapshot["event_seq"],
                        **({"snapshot": snapshot} if gap else {}))
        elif op == "session.control":
            self._control(args, ui)
        elif op == "session.model":
            require(not args)
            require(self.get_model is not None, "unsupported")
            return self.get_model()
        elif op == "session.set_model":
            return self._set_model(args, ui)
        elif op == "session.recover" and args:
            require(set(args) - BINDING == {"requestId", "outcome"})
            self._check_binding(args)
            require(self.recovery == args["requestId"] and args["outcome"] in ("failed", "completed"))
            self._finish(self.recovery, args["outcome"])
            self._bump_epoch()
            self.recovery = None
        else:
            require(op in ("session.attach", "session.inspect", "session.recover") and not args)
        return self._snapshot(ui)

    def _submit(self, args: dict) -> dict:
        require(set(args) - BINDING <= {"requestId", "kind", "text", "metadata"})
        key = args["requestId"]
        require(args.get("kind") in KINDS and valid_text(args.get("text"), 8192))
        require(isinstance(args.get("metadata", {}), dict))
        payload = json.dumps(args, sort_keys=True, allow_nan=False)
        previous = self._input(key)
        if previous:
            require(previous["payload"] == payload, "request_conflict")
            return self._receipt(key)
        self._check_binding(args, project=args["kind"] != "owner_turn")
        require(not self._session()["paused"], "paused")
        self.db.execute("INSERT INTO inputs(id,payload,kind,state,turn,attempt) VALUES (?,?,?,'delivered',?,?)",
                        (key, payload, args["kind"], uuid4().hex, uuid4().hex))
        self._event("delivered", key)
        self._bump_epoch()
        return self._receipt(key)

    def _control(self, args: dict, ui: dict) -> None:
        action = args.get("action")
        fields = set(args) - BINDING - {"action"}
        s = self._session()
        snapshot = self._snapshot(ui)
        settled = not (snapshot["busy"] or snapshot["pending"] or snapshot["outstanding_tools"]
                       or snapshot["unresolved_effects"] or snapshot["waiting_capacity"])
        if action == "enrol":
            require(fields <= {"brief", "artefacts"} and valid_text(args.get("brief"), 4096))
            refs = args.get("artefacts", [])
            require(isinstance(refs, list) and len(refs) <= 32 and all(valid_text(ref, 512) for ref in refs))
            require(isinstance(args.get("project_id"), str) and re.fullmatch(r"[\w.-]{1,128}", args["project_id"]))
            rev = args.get("ownership_revision")
            require(not s["project"] and type(rev) is int and s["revision"] < rev < 2**63, "stale_binding")
            require(settled, "unsettled")
            context = uuid4().hex
            shared = json.dumps(dict(brief=args["brief"], artefacts=refs), ensure_ascii=False)
            self.db.execute("INSERT INTO assignments VALUES (?,?,?)", (context, args["project_id"], shared))
            self.db.execute("UPDATE session SET project=?, revision=?, context=?", (args["project_id"], rev, context))
        else:
            self._check_binding(args, project=action not in ("detach", "interrupt"))
            if action == "advance_binding":
                rev = args.get("new_revision")
                require(fields == {"new_revision"} and type(rev) is int and s["revision"] < rev < 2**63,
                        "stale_binding")
                # Keep the old receipts and payloads, but never dispatch them under a different grant.
                for row in self.db.execute("SELECT id FROM inputs WHERE state IN ('delivered','claimed')").fetchall():
                    self._transition(row[0], "failed")
                self.db.execute("UPDATE session SET revision=?", (rev,))
            elif action == "release":
                require(fields == {"settled"} and args["settled"] is True and settled, "unsettled")
                self.db.execute("UPDATE session SET project=NULL, context=NULL, paused=0")
            else:
                require(not fields and action in ("pause", "resume", "interrupt", "detach"))
                if action == "interrupt":
                    row = self.db.execute("SELECT id FROM inputs WHERE state='started'").fetchone()
                    require(row and not self.recovery, "no_active_turn")
                    self.db.execute("UPDATE inputs SET interrupted=1 WHERE id=?", (row[0],))
                    self._event(action, row[0])
                    self._bump_epoch()
                    return
                if action in ("pause", "resume"):
                    self.db.execute("UPDATE session SET paused=?", (action == "pause",))
        self._event(action)
        self._bump_epoch()

    def _set_model(self, args: dict, ui: dict) -> dict:
        require(self.set_model is not None, "unsupported")
        require(set(args) - BINDING <= {"model", "reasoning_effort", "allow_paid_fallback", "persist_default"})
        if BINDING & set(args):
            self._check_binding(args, project=True)
        model = args.get("model")
        require(valid_text(model, 256))
        effort = args.get("reasoning_effort")
        if effort is not None:
            require(valid_text(effort, 32))
        allow_paid = args.get("allow_paid_fallback", False)
        persist_default = args.get("persist_default", False)
        require(type(allow_paid) is bool and type(persist_default) is bool)
        snapshot = self._snapshot(ui)
        # Allow deterministic switch even while waiting_capacity (e.g. cloud quota hit -> full local).
        settled = not (snapshot["busy"] or snapshot["pending"] or snapshot["outstanding_tools"]
                       or snapshot["unresolved_effects"] or self.recovery)
        require(settled, "unsettled")
        try:
            result = self.set_model(model, effort, allow_paid, persist_default)
        except Refused:
            raise
        except Exception as exc:
            raise Refused(str(exc) or "model_switch_failed") from exc
        self._event("model_changed", model)
        self._bump_epoch()
        return result

    def ready(self) -> bool:
        with self.lock:
            if self.db is None or self.recovery or self._session()["paused"]:
                return False
            ui = self.inspect()
            return (ui["readiness"] == "idle" and not (ui["busy"] or ui["pending"] or ui.get("outstanding_tools")
                                                      or ui.get("waiting_capacity") or ui.get("unresolved_effects"))
                    and not self.db.execute("SELECT 1 FROM inputs WHERE state='started'").fetchone()
                    and bool(self.db.execute("SELECT 1 FROM inputs WHERE state IN ('delivered','claimed')").fetchone()))

    def claim(self) -> str | None:
        with self.lock:
            if not self.ready():
                return None
            with self.db:
                row = self.db.execute("SELECT * FROM inputs WHERE state IN ('claimed','delivered') ORDER BY rowid "
                                      "LIMIT 1").fetchone()
                if row["state"] == "delivered":
                    self._transition(row["id"], "claimed")
                    self._bump_epoch()
                return row["id"]

    def take(self) -> Turn | None:
        with self.lock:
            key = self.claim()
            if not key:
                return None
            with self.db:
                row = self._input(key)
                args = json.loads(row["payload"])
                self._check_binding(args, project=args["kind"] != "owner_turn")
                s = self._session()
                text, context = args["text"], None
                if s["context"]:
                    context = self.root / s["context"]
                    text = json.dumps(dict(self._shared(s), kind=args["kind"], text=text), ensure_ascii=False)
                self._transition(key, "started")
                self._bump_epoch()
                return Turn(key, row["turn"], text, context)

    def _finish(self, key: str, result: str) -> None:
        self._transition(key, result)
        self.db.execute("UPDATE session SET last_result=?", (result,))

    def finish(self, turn: Turn, success: bool) -> None:
        with self.lock, self.db:
            row = self._input(turn.request_id)
            require(row and row["state"] == "started" and row["turn"] == turn.turn_id and not self.recovery)
            self._finish(turn.request_id, "completed" if success else "failed")
            self._bump_epoch()
