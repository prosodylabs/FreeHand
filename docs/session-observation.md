# Observe an interactive FreeHand session

Version 1 adds two read operations to the existing private terminal wake socket.
They require the same opt-in and live local hub identity as owner chat.
Ping has an optional integer `session_api` equal to 1. Ping itself never contacts the hub.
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
