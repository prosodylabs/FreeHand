# Managed coordinators and Athena (Linux, opt-in)

A coordinator is not a local directory name, environment variable or a prompt copied from a prior turn. For an
already enrolled interactive terminal, the session owner can atomically install
`<session>/.state/coordinator.json` as a private regular file, mode 0600, exactly:

```json
{"version":1,"session_id":"SESSION_ID","project_id":"example-project","ownership_revision":3}
```

Use the **current**, exclusive assignment from the existing Agents/FreeHand session contract. No enrolment,
transfer, privilege or project change is performed by this file. Do not copy it between sessions. A mismatch,
release, pause, recovery state, missing ledger or missing opt-in disables the guidance. Remove it to disable on
the next request. Restore an earlier executable only at a verified idle boundary, without replaying the brief.

On Astra (Responses), the role and working-note pointers are assembled afresh per ordinary model request,
including after compaction. A tracked pending notice may add a generic advisory once at a completed tool batch.
The advisory never reads out a notice or claims a receipt. Managed subcontexts never receive the main queue.

At normal queued dispatch, non-ACP terminals can deliver a consecutive run of tracked project or worker notices
in one user message (up to 32 notices and 16 KiB). A larger individual notice keeps its ordinary delivery.
The message groups explicit assignment, source and attempt labels, falling back to the wake ID for ambiguous
attempts. Each body is retained; identical updates in a group share a list of IDs. Labels and contents are data,
not authority. Other inputs retain their order. ACP keeps its own delivery protocol.

Each ID keeps its own [receipt](docs/wake-receipts.md). A crash leaves claimed bodies unconfirmed, not replayable;
only the still-pending, verified suffix can be delivered on restart. If either file fails verification, inspect
both and the transcript before intervening. Completion means a committed reply, not a verified project outcome.

On any model the last eligible wake request, or the first request after a tool batch on ongoing work, can carry
one conditional pre-yield check. Transports that own their entire tool loop receive it with their native prompt.
Explicit assistant checkpoints (`Next owner:`, `Active delegate:`, `Verified wait:`, `Mission complete:`) suppress
it. Interpret scope in context; obey stops and limits. A question, a model declining a task, or a turn
interrupt neither pauses the session nor authorises continuation. Only a direct operator request through
`session.control` should pause/resume. The old inferred `mission_hold` flag is not a control. No new model
call, task, approval, timer or automatic replay. The model must still verify external state in Agents.

Only enable on a dedicated, single-project session. The primary history belongs to the original owner, not a new
assignment. Never transfer it or opt in mid-turn. The first enabled revision is pinned until terminal reopen;
transport retries revalidate binding and private opt-in. An already transmitted request cannot be withdrawn.
