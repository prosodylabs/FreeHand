"""Optional human-configured status extension; never a command or work order."""
from __future__ import annotations

import json
import os
import re
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path

PERTH = timezone(timedelta(hours=8), 'AWST')
SID = re.compile(r'[0-9]{8}-[0-9]{6}-[a-fA-F0-9]{6}')
MAX_BYTES = 16384


class QuietStatus:
    def __init__(self, sid: str) -> None:
        self.sid = sid
        self.band = 0
        self.seen: frozenset[str] = frozenset()
        self.count = self.priority = 0
        self.last = 0.0

    def render(self, now: float, used: int, window: int | None) -> str:
        parts = [datetime.fromtimestamp(now, PERTH).strftime('%Y-%m-%d %H:%M AWST')]
        if type(window) is int and window > 0 and type(used) is int and used > 0:
            pct = used * 100 // window
            parts.append(f'{pct}% window')
            band = 95 if pct >= 95 else 85 if pct >= 85 else 70 if pct >= 70 else 0
            if band > self.band:
                parts.append({70: 'Consider a checkpoint at the next milestone.',
                              85: 'A structured handoff is recommended before compaction.',
                              95: 'Protective compaction threshold reached.'}[band])
            # Rearm only after meaningful headroom returns, not on boundary jitter.
            if band > self.band or pct < self.band - 5:
                self.band = band
        try:
            notice = self._mail(now)
        except (OSError, ValueError, TypeError, KeyError, RecursionError, OverflowError):
            notice = ''  # A broken or missing cache must not break a model turn.
        return ' | '.join(parts) + ('\n' + notice if notice else '')

    def _mail(self, now: float) -> str:
        if not SID.fullmatch(self.sid) or not hasattr(os, 'getuid') or not hasattr(os, 'O_NOFOLLOW'):
            return ''
        base = Path(os.environ.get('XDG_STATE_HOME') or Path.home() / '.local/state')
        folder = base / 'agents/inbox/.status'
        if not base.is_absolute() or folder.resolve() != folder:
            return ''
        path = folder / (self.sid + '.json')
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            self.seen = frozenset()
            self.count = self.priority = 0
            return ''
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077
                    or info.st_nlink != 1 or info.st_size > MAX_BYTES):
                return ''
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            return ''
        row = json.loads(raw)
        if (not isinstance(row, dict) or row.get('version') != 1 or row.get('sid') != self.sid
                or not 0 <= now - row['at'] <= 120):
            return ''
        count, priority, ids = row['open'], row['priority'], row['ids']
        if (type(count) is not int or type(priority) is not int or not 0 <= priority <= count <= 10**7
                or not isinstance(ids, list) or len(ids) != min(count, 256)
                or any(not re.fullmatch('[0-9a-f]{8}', key) for key in ids) or len(set(ids)) != len(ids)):
            return ''
        age = int((now - row['oldest']) // 60)
        keys = frozenset(ids)
        added = len(keys - self.seen) if count <= 256 and self.count <= 256 else 0
        changed = added or count != self.count or priority != self.priority
        self.seen, self.count, self.priority = keys, count, priority
        if not count or (not changed and now - self.last < 900):
            return ''
        self.last = now
        bits = [f'[inbox] {count} open']
        if added:
            bits.append(f'{added} new')
        if priority:
            bits.append(f'{priority} priority')
            sender, issue = row.get('sender'), row.get('issue')
            # No free-form subjects or body fragments in privileged harness notes.
            if sender in ('athena', 'athena-ops', 'posttrain', 'project-agents', 'project-verse-rlvr',
                          'project-mid-training', 'project-wren-pretrain', 'project-audit', 'project-folio'):
                ref = f' #{issue}' if type(issue) is int and 0 < issue < 10**8 else ''
                bits.append(sender + ref)
        if 0 <= age < 10**7:
            bits.append(f'oldest {age}m')
        return ' · '.join(bits)
