# Observe an interactive FreeHand session

Version 1 adds two read operations to the existing private terminal wake socket.
They require the same opt-in and live local hub identity as owner chat.
Ping advertises the highest `session_api` as an integer. Version 2 listeners still answer the
exact version 1 requests below. Ping itself never contacts the hub.
A listener without this field cannot be observed through this protocol.

Use one newline-terminated JSON object per connection. Pass the expected directory name as
`session_id`, the integer `version` 1 and exactly one `op`. Success echoes those fields with
`ok` true and the following additional fields.

* `session.inspect` returns `capabilities` containing `session.inspect` and `wake.lookup`,
  boolean `busy` and `draft`, integer `pending` and a `readiness` of `idle`, `queued`,
  `busy`, `paused` or `blocked`. Queue depth includes pending owner turns, queued messages
  and pending notices. The draft flag covers prefill and current editor text. The snapshot
  describes the UI at one instant. It reserves no slot and grants no authority.
* `wake.lookup` also requires and echoes a `requestId` of 32 lowercase hexadecimal characters.
  It reports the tracked wake receipt's `state` as `delivered`, `claimed`, `started`, `completed`
  or `failed`. Missing or unverifiable history returns `unknown`. Never replay on that basis.
  A failed wake can coexist with an idle listener. Owner chat has no durable lookup in this version.

Reject wrong identities, unrecognised versions, extra or duplicate fields and switched sessions.
Do not infer readiness from refusal, silence or missing data. Check the peer again before any
effect. No transcript, draft contents, prompt, model output or digest leaves the terminal.
These operations have no cursor, mutation, recovery or ownership transfer semantics.

## Version 2: one local writer

An opted-in terminal with inspection advertises `session_api: 2` and a `capabilities` map
of booleans: `attach`, `inspect`, `submit`, `lookup`, `observe`, `control`, `recover`, `enrol`
and `release`. Send `version: 2`, `session_id` and `op` on each connection. The listener
checks `SO_PEERCRED` against the current owner hub, not a caller-supplied label. Replies
carry the envelope and `ok`; refusals carry `error`. No operation sends editor keystrokes.

* `session.attach` and `session.inspect` return the binding, revision, shared material,
  event position, active turn, outstanding tools, pending count, held draft flag, capacity
  wait, last result and `can_start_turn`. Attach may assert `project_id` and
  `ownership_revision`. Views have no independent queue or ownership.
* `session.submit` takes `requestId` (32 lowercase hex), `kind`, `text` and optional object
  `metadata`. Private input is `owner_turn`. While bound, **all** v2 inputs must match the
  project and integer revision. `athena_guidance` and `work_event` always require a binding.
  A receipt progresses from `delivered` to `claimed`, `started`, then `completed` or `failed`.
  Reusing the ID returns its current receipt or `request_conflict` for a different payload.
* `session.lookup` takes the same ID. `absent` means no such input in the intact ledger;
  `unknown` means history is unavailable. To reconcile a lost ACK, optional `expected_sha256`
  checks the submitted fields excluding the envelope (`json.dumps(..., sort_keys=True)` in
  UTF-8). The terminal never emits that digest, metadata, draft text or transcript.
* `session.observe` reads strictly after `after_seq`. The last 96 events retain identifiers,
  cause, timestamp and disposition, not input or output. On `gap`, use `earliest_seq` and
  `snapshot.event_seq` to resynchronise. Receipt retention is independent of this ring.
* `session.control` takes `action`. `enrol` requires a fresh project/revision, `brief` and
  optional `artefacts` list. It creates a separate runtime transcript for that assignment
  under the same native session. Only the brief, references and typed input enter the first
  managed message. This separates model context, not OS access to the workspace or tools.
  Bound actions require the current pair. `pause` holds pending inputs and routine wakes; `resume`
  rechecks them. These controls are for explicit operator requests only. Neither assistant prose nor
  owner-message keywords change this state. `advance_binding` takes a higher `new_revision` and fails obsolete queued requests.
  `detach` leaves work intact. `interrupt` requests a cooperative stop, not job cancellation.
  `release` requires `settled: true` from the hub **and** no outstanding local effects.
  Late inputs fail with `not_enrolled`, `paused` or `stale_binding` as applicable.
* `session.recover` reports the recovered snapshot. Opening the same session acquires a
  nonblocking exclusive lock and validates `.state/session-contract/ledger.sqlite3` before
  dispatch. Each transition commits with its event. Only pre-dispatch claims requeue.
  A previous `started` receipt blocks dispatch as `recovery_required` until the hub verifies
  effects and supplies `requestId`, `outcome` (`completed` or `failed`) and current binding.
  The socket cannot launch a missing terminal or reconcile external jobs itself.
