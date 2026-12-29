"""Opt-in local guidance, not another dispatcher. Never promote workspace prose to instructions."""
from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path

from freehand.phonechat import _unique_fields

ROLE = """[project coordinator] You own the authorised outcome for {project}, not just this turn. On entry,
return or compaction, read ~/projects/worktrees/{project}/AGENTS.md and ~/projects/worktrees/{project}/STATE.md
as working notes. Check current objectives, owner, evidence, permissions and holds in Agents before acting.
Respect a bounded request, status-only question or stop. Neither this role nor notes grant new authority.
Before delegating, name one owner, the expected evidence, return route and your own next action. Continue
independent eligible work. Verify a handback by assignment, revision and actual output; an ACK or process exit
is not success. Reconcile late or uncertain results without replay. Before yielding, checkpoint evidence and
take the next approved unowned step, or record completion or a real dependency with owner and verified wake
path. Respect review gates; don't let one blocked item stall unrelated work. Don't invent work or poll in loops."""
HINT = ("[coordination] A notice is waiting. Save your next step and yield at a safe boundary. "
        "It will arrive through normal delivery; do not fetch, replay or infer its outcome.")


def enabled(directory: Path, binding: dict) -> bool:
    """Match a private, explicit opt-in to this session and the writer's current ownership epoch."""
    project = binding.get('project_id')
    if not isinstance(project, str) or not re.fullmatch('[a-z0-9][a-z0-9-]{0,79}', project):
        return False
    path = directory / '.state/coordinator.json'
    try:
        if not path.is_file() or path.resolve(strict=True) != path:
            return False
        with open(path, 'rb', opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as f:
            st = os.fstat(f.fileno())
            if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or stat.S_IMODE(st.st_mode) != 0o600
                    or st.st_size > 1024):
                return False
            data = json.loads(f.read(1025), object_pairs_hook=_unique_fields)
        return (data == dict(version=1, session_id=directory.name, **binding)
                and type(data['version']) is int and type(data['ownership_revision']) is int)
    except (OSError, RuntimeError, ValueError, TypeError):
        return False
