# Subscription routing

These routes are opt-in. Merge one example into the active connection in
`~/.freehand/config.json` before starting a new session. Remove any gateway setting.
Keep credentials out of this file. Configure `OPENROUTER_API_KEY` in the environment
or FreeHand's key store if you want paid fallback.

## When a plan runs out

New sessions and forks start with paid fallback off. In the terminal or web
composer, run `/credits` to check the current session.

- `/credits off` waits for a subscription reset. The current task resumes
  automatically while FreeHand stays running. Keep the terminal or web server
  alive. Interrupting the task cancels the wait.
- `/credits once` permits paid OpenRouter fallback for a single turn and
  automatically resets back to off once that paid turn completes. It wakes a
  paused task immediately.
- `/credits on` permits paid OpenRouter fallback for the rest of this session.
  It can wake a paused task immediately. Turning credits off cannot undo a
  request that has already started.
- Set `"max_fallback_usd"` in `~/.freehand/config.json` (or session config) to
  cap cumulative paid OpenRouter fallback spend per session without stopping
  subscription turns.
- For a headless run, use `freehand --credits once -p "your task"` or
  `freehand --credits on -p "your task"` to permit paid fallback. The switch
  only applies to these subscription routes. A direct OpenRouter connection
  bills normally.

FreeHand keeps confirmed exhaustion deadlines under `~/.freehand/quota/`, keyed
by a hash of the signed-in account. FreeHand does not poll while it waits for a known reset.
FreeHand checks a plan again at its reset if a task is waiting, or on the next
message if the session is idle. Without a usable reset time a waiting task
retries every 30 minutes. Paid turns finish on OpenRouter before switching back.
Automatic titles and next-message suggestions are skipped on subscription routes
to avoid background charges.

## ChatGPT Astra

Sign in with ChatGPT in FreeHand first.

```json
{
  "subscription_route": "astra",
  "provider": "openai-responses",
  "auth": "chatgpt",
  "api_base": "https://api.openai.com/v1",
  "model": "gpt-6.3-astra"
}
```

Only an explicit ChatGPT subscription limit can trigger a wait or, with
credits enabled, a paid request to `openai/gpt-6.3-astra` on OpenRouter.
FreeHand keeps completed tool results. On a paid handoff it converts the
outbound transcript and drops encrypted reasoning.

## Antigravity Neon and Carbon

Use a trusted project. Antigravity runs a complete text task with its own tools
and permissions. OpenRouter runs FreeHand's normal tool loop. The subscription
route sends visible conversation history to the selected account on handoff.
Only configure accounts authorised to see that history and the workspace.

```json
{
  "subscription_route": "neon",
  "agy_transport": "acp",
  "provider": "openai-chat",
  "auth": "api_key",
  "api_base": "https://openrouter.ai/api/v1",
  "api_key_env": "OPENROUTER_API_KEY",
  "model": "google/gemini-4-neon",
  "reasoning_effort": "high"
}
```

**Carbon (`google/gemini-4-carbon`)** uses the same `neon` subscription route and Antigravity profiles.
With the [model menu](config.md#a-short-model-menu-across-connections) configured, run `freehand --model carbon`
for one new session, or `/model carbon` to switch the current conversation and the default. Carbon accepts `low`,
`medium` and `high` effort. A connection set to `xhigh` uses `high` for Carbon and keeps `xhigh` for Neon.

**Argon** uses a direct, paid OpenRouter connection (`route: "openrouter"`), not Antigravity.
Run `freehand --model argon-normal` for streaming chat (`google/gemini-4-argon`).
`freehand --model argon` still uses the half-price batch endpoint (`google/gemini-4-argon:batch`).
These switches apply to one new session. In the terminal, `/model argon-normal` and `/model argon`
switch both the current conversation and the default.

FreeHand starts `agy acp --include-default-customizations=false --dangerously-skip-permissions --gemini-dir
<profile>/.gemini` when either model first needs it, keeping your real `HOME` and `FREEHAND_SESSION` intact for tools
and matching FreeHand's trusted-project tool loop without permission prompts or bundled Antigravity IDE/swarm skills.
This is separate from `freehand acp`, which lets an editor drive FreeHand. The terminal and browser show replies as they
arrive, along with folded tool activity (`Ctrl+O` expands in the terminal), file diffs, plan steps, live thought titles,
and Antigravity's header quota ring. FreeHand keeps raw tool outputs and private thinking out of `transcript.json`.
Cancelling stops the active ACP turn and closes its worker. If you set `"agy_yolo": false` (or `"agy_sandbox": true`),
interactive terminal and browser sessions prompt you to approve, deny, or cancel each `session/request_permission`
request directly inside FreeHand; headless sessions never auto-grant permission requests.

A matching follow-up reuses the worker — including across `/effort` changes (via `session/set_model`), `!command`
outputs, and `/undo` notes. When switching between Antigravity profiles on ACP (quota exhaustion or pre-mutation
rollover), FreeHand safely snapshots only that conversation's local SQLite trajectory (`conversations/<id>.db`, via
SQLite's online backup API) and non-symlink `brain/<id>/` artifacts into the next profile — never touching credentials
or settings — and calls native `session/resume` (or `session/fork`) with zero text handoff, cycling state cleanly
across profiles (`A → B → A`). If the conversation DB is missing or a cross-profile resume is rejected before any
workspace mutation, FreeHand falls back cleanly to a fresh session with a bounded readable handoff. When a session
crosses into OpenRouter fallback, FreeHand restores your user `AGENTS.md`, skills, and `freehand mcp` notes into
OpenRouter's system prompt, summarizes recent Antigravity file/command actions, resets context-size estimates to
prevent false compaction, and retries once with `high` if OpenRouter rejects `xhigh` effort. Returning from OpenRouter
to Antigravity (on the same profile or a cycled profile) resumes the warm ACP session with a compact delta of the
intervening OpenRouter work. If a profile hits quota mid-turn (whether via an RPC error or Antigravity's terminal
quota banner) *before* running any mutating tool (`edit`, `delete`, `move`, `execute`), FreeHand records its cooldown
and safely rolls over to remaining profiles (or waits/falls back once exhaustion is confirmed by `agy usage --json`).
If quota is hit mid-turn *after* workspace actions started and no native subagents or live wakes are in flight,
FreeHand closes the exhausted worker, records its cooldown, syncs its local conversation trajectory DB into the next
available Antigravity profile, and resumes natively via `session/resume` with a continuation prompt (never replaying
from scratch or crossing to paid OpenRouter mid-turn); if no other profile is available under `/credits off` and
exhaustion is verified, it waits for the earliest reset and resumes the saved trajectory. Forking or branching at the
tip uses `session/fork`
when supported, and stale saved IDs fall back cleanly to a fresh session with visible history. Attached images travel natively over ACP (`promptCapabilities.image`). Global MCP servers stay behind `freehand mcp`
in bash by default (matching FreeHand's bash-first MCP model); set `"agy_forward_mcp": true` only if you explicitly
want FreeHand to forward them as ACP `mcpServers`. Optional connection settings: `"agy_yolo": false` (default `true`),
`"agy_sandbox": true` (default `false`), `"agy_mode": "auto" | "accept-edits" | "plan" | "default"` (omitted by
default in yolo mode), `"max_fallback_usd"` (per-session paid fallback spend cap), and top-level `"title_connection"`
(e.g. a local gateway ID) for zero-cost automatic titles on subscription chats. `/status refresh` (or **Recheck
quotas** in the web UI) clears cached cooldowns and immediately wakes a paused turn to recheck profiles.

ACP requires Google AI credits to be off in the selected profile's `agy` settings. FreeHand checks this before it opens
a worker. For a CLI without ACP support, set `"agy_transport": "print"` on the Neon connection. Print mode accepts text
only and returns only the final reply. FreeHand never switches transports automatically after an error.

`/status` shows the last known balance state of each profile and any recorded
reset times. Unchecked profiles are labelled as such. Give profiles optional
display names in the top level of `~/.freehand/config.json`, keyed by the
absolute directory in `agy_homes`:

```json
{
  "agy_profile_names": {
    "/home/me/.local/share/freehand-agy/3": "Research"
  }
}
```

Run `freehand connection` to list saved connections. Use `freehand connection neon`
or `freehand connection astra` to set the default for new sessions when those IDs
are configured. Existing sessions keep their saved settings.

Run `freehand agy-profiles` to inspect the four slots. Run
`freehand agy-profiles --setup` on the machine that runs FreeHand to enrol
them. Use `--connection ID` if the saved Neon connection has a different ID.
Slots 2–4 use private homes under `~/.local/share/freehand-agy/`. Slot 1
uses your normal login unless you create `~/.local/share/freehand-agy/1`
before setup. Use a private directory for slot 1 if you switch accounts
outside FreeHand. Each profile can have different settings and tools.
The official CLI handles each login. Open the printed URL in a browser,
select a distinct account, and enter the code directly in the terminal.
Each successful sign-in updates the connection's `agy_homes` list immediately.
Rerun setup after an interruption. Start a new Neon session after setup.

Keep each directory tied to one account. FreeHand checks the last profile first,
then the others in order. Duplicate sign-ins count once. FreeHand tries profiles
without a saved deadline first. If none has quota, it rechecks any zero balance
recorded at least 30 minutes ago before waiting or using paid fallback. To force
a check sooner, run `freehand agy-profiles --refresh` before your next turn.
Google AI credits stay disabled.

FreeHand waits for the earliest eligible account when all are exhausted.
On ACP transport, switching between Antigravity profiles syncs the active
conversation's local `.db` + `brain/<id>/` and resumes natively via
`session/resume` without needing a text handoff; only OpenRouter fallback (or
print mode / unavailable DB fallback) hands off via visible conversation text.

Paid fallback requires a reported zero weekly or five-hour Gemini balance for
every profile. An unknown balance blocks payment. If an Antigravity task fails,
inspect any workspace changes before retrying. FreeHand never replays it
automatically. A missing fallback key stops the turn.

The routing settings apply only to the exact provider, address, model and auth
combinations above. Other models use their normal provider and may bill directly.
Use /status to check the plan and fallback in the terminal.
