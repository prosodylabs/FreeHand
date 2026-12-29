# Managed Astra coordinators (Linux, opt-in)

A coordinator is not a local directory name, environment variable or a prompt copied from a prior turn. For an
already enrolled interactive coordinator on `gpt-6.3-astra` (Responses), the session owner can atomically install
`<session>/.state/coordinator.json` as a private regular file, mode 0600, exactly:

```json
{"version":1,"session_id":"SESSION_ID","project_id":"example-project","ownership_revision":3}
```

Use the **current**, exclusive assignment from the existing Agents/FreeHand session contract. No enrolment,
transfer, privilege or project change is performed by this file. Do not copy it between sessions. A mismatch,
release, pause, recovery state, missing ledger or missing opt-in disables the guidance. Remove it to disable on
the next request. Restore an earlier executable only at a verified idle boundary, without replaying the brief.

A short role and pointers to the working notes are assembled afresh per ordinary model request, including after
compaction. No dynamic workspace text, inbox content or assignment description becomes a privileged instruction.
A tracked pending notice may add a generic advisory once per UI turn at a completed tool batch. No added model
call, early receipt, body, new channel, synthetic user input, automatic task execution or terminal keystroke.
The advisory does not imply completion. Managed subcontexts do not see the main queue's advisory. The normal
queue owner still handles delivery. The assignment, hold and continuation rules remain with Agents.

Only enable on a dedicated, single-project session. The primary history belongs to the original owner, not a new
assignment. Never transfer it or opt in mid-turn. The first enabled revision is pinned until terminal reopen;
transport retries revalidate binding and private opt-in. An already transmitted request cannot be withdrawn.
