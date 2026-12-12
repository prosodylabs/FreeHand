# Subscription routing

These routes are opt-in. Merge one example into the active connection in
`~/.freehand/config.json` before starting a new session. Remove any gateway setting.
Keep credentials out of this file. Configure `OPENROUTER_API_KEY` in the environment
or FreeHand's key store if you want paid fallback.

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

Only an explicit ChatGPT subscription usage limit triggers paid requests to
`openai/gpt-6.3-astra` on OpenRouter. FreeHand continues the tool loop, converting
the outbound transcript and dropping encrypted reasoning. The next user turn
starts on ChatGPT again.

## Antigravity Neon

Use a trusted project. Antigravity runs a complete text task with its own tools
and permissions. OpenRouter runs FreeHand's normal tool loop. The subscription
route sends visible conversation history to the selected account on handoff.
Only configure accounts authorised to see that history and the workspace.

```json
{
  "subscription_route": "neon",
  "provider": "openai-chat",
  "auth": "api_key",
  "api_base": "https://openrouter.ai/api/v1",
  "api_key_env": "OPENROUTER_API_KEY",
  "model": "google/gemini-4-neon",
  "reasoning_effort": "high"
}
```

By default FreeHand uses the current `agy login`. To use four accounts on Linux,
sign in to each profile once, choosing a different account each time. Use fresh
private directories outside your projects. Changing HOME also changes which
personal settings and tools Antigravity can see.

```sh
for n in 1 2 3 4; do
  profile="$HOME/.local/share/freehand-agy/$n"
  mkdir -p -m 700 "$profile"
  env -u XDG_CONFIG_HOME -u XDG_CACHE_HOME -u XDG_DATA_HOME -u XDG_STATE_HOME \
    HOME="$profile" agy login --no-browser || break
done
```

Add the resulting absolute paths as an `agy_homes` array in the Neon config.
For example, on Athena use the following paths.

```json
{
  "agy_homes": [
    "/home/jordan/.local/share/freehand-agy/1",
    "/home/jordan/.local/share/freehand-agy/2",
    "/home/jordan/.local/share/freehand-agy/3",
    "/home/jordan/.local/share/freehand-agy/4"
  ]
}
```

Keep each directory tied to one account. FreeHand checks the last profile first,
then the others in order. It resumes by conversation ID only when the profile,
session path and transcript still match. A switch starts a fresh conversation
with prior user and assistant text. Native tool state stays in the old profile.

Paid fallback requires a reported zero weekly or five-hour Gemini balance for
every profile. An unknown balance blocks payment. If an Antigravity task fails,
inspect any workspace changes before retrying. FreeHand never replays it
automatically. A missing fallback key stops the turn.

The routing settings apply only to the exact provider, address, model and auth
combinations above. Other models use their normal provider and may bill directly.
Use /status to check the plan and fallback in the terminal.
