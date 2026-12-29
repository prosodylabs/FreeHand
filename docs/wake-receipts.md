# Tracked session wakes

`freehand wake --json --source when:example SESSION MESSAGE` returns a `wake_id` and `delivered` after the
running terminal or web controller saves the notice. Use `--wake-id` with a unique 32-character lowercase hex ID
and the exact session ID to correlate a scheduler reservation. Reusing a key with the same source and message returns
its existing state, never a second delivery. Reusing it with different content is rejected.

The private file `SESSION/.state/wake-receipts/ID.json` contains identity, a content digest and UTC timestamps, not
the message. `delivered_at` means persisted, `claimed_at` means reserved by the worker and `started_at` marks the
first model dispatch (or submission on a live ACP stream). `completed_at` means the turn returned a successful reply,
not that its requested real-world outcome has been verified. `failed_at` includes interrupted or unsuccessful turns.
Treat a missing receipt, a timeout, or an older listener's `started`/`queued` acknowledgement as unverified. A tracked
JSON CLI exit 3 with matching `offline: true` means the socket could not be connected; no bytes were sent.

The listener retries a missed idle terminal interrupt every five seconds, without inserting text, creating another
worker, or overriding a pause. A busy terminal queues tracked messages durably for their own turn, except when a
live Neon ACP stream claims them or an [opted-in coordinator](../COORDINATORS.md) batches verified project notices.
Only the session's socket owner restores pending files; a browser tab alone does
not initiate model work. Claimed `.unconfirmed.json` files can represent actions already taken and must never be
replayed automatically. Inspect the transcript before acting. Old listeners need an idle exit and `freehand --resume
SESSION` to load this protocol; do not start another writer alongside the old one.
