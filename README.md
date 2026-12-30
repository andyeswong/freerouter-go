# FreeRouter-Go

Self-hosted, OpenAI-compatible LLM router. Sends each request to the cheapest
model capable of handling it, using your own API keys — no middleman markup.

Unlike keyword-only routers, routing here is **data-driven**: models live in a
table (the *vademécum*) with `tier_max / cost / weight / mcp_native`, and the
cheapest sufficient model wins. A lightweight heuristic classifier is only a
**fallback** for requests that don't declare their own tier.

## Inspiration & lineage

This project is a Go reimplementation inspired by
**[openfreerouter/freerouter](https://github.com/openfreerouter/freerouter)**
(TypeScript, MIT) — the 14-dimension classifier and the OpenAI-compatible
drop-in idea come from there. FreeRouter itself is forked from **ClawRouter**.

It is **not a 1:1 port**. Two concrete bugs in the original were fixed here, and
the routing model was changed to match how my own
Pillbox agent system already routes:

| Original (freerouter, TS)                                   | FreeRouter-Go                                                          |
|-------------------------------------------------------------|-----------------------------------------------------------------------|
| Keyword match via naive `text.includes(kw)` (substring)     | Word-boundary `\b…\b` match — no more `art` matching `start`           |
| Savings baseline hardcoded to `claude-opus` pricing         | Baseline = most-expensive **enabled** model in your own table         |
| Tiers + model choice from static JSON                       | Vademécum in SQLite, CRUD + health-scan at runtime                     |
| Routing driven by classifier only                           | Caller may declare `tier` / `requires_mcp`; classifier is the fallback |

Two patterns are borrowed directly from my existing Go/agent work:

- **`scopeCandidatesFor` ordering** (`tier_max ASC, cost ASC, weight DESC`) from
  Pillbox — the cheapest sufficient model wins.
- **`requires_tooling` ≠ `requires_mcp`** (Pillbox commit `5e2448c`): plain tool
  use must **not** pin a request to an MCP-native model; only genuine agentic
  orchestration filters on `mcp_native`.
- **`Message.Content` accepts string *or* array of blocks** — a real bug from
  [cc_bridge](https://github.com/andyeswong/cc_bridge) (2026-06-17): OpenClaw's
  WhatsApp channel sends content as an array, Telegram as a string.

## Stack

Go 1.25 · Gin · Gorm · SQLite (pure-Go `glebarez/sqlite`, builds with
`CGO_ENABLED=0` into a single static binary, same as cc_bridge).

## Build & run

```sh
CGO_ENABLED=0 go build -o freerouter .
cp freerouter.config.example.json freerouter.config.json   # optional; runs on defaults otherwise
./freerouter                                                # FRGO_CONFIG_PATH overrides config location
```

## API

OpenAI-compatible surface + a small admin API for the vademécum.

| Method | Path                       | Purpose                                            |
|--------|----------------------------|----------------------------------------------------|
| GET    | `/health`                  | liveness                                           |
| GET    | `/v1/models`               | list routable models (OpenAI shape); only enabled ones for tokens that [choose](#choosing-a-model) |
| POST   | `/v1/chat/completions`     | classify → pick model → proxy (streaming passes through); tokens that [choose](#choosing-a-model) may name the model |
| GET    | `/admin/models`            | list vademécum                                     |
| POST   | `/admin/models`            | add a model                                        |
| PUT    | `/admin/models/:id`        | update a model                                     |
| DELETE | `/admin/models/:id`        | remove a model                                     |
| POST   | `/admin/models/:id/scan`   | probe endpoint, record `health`                    |
| GET    | `/admin/tokens`            | list issued dev tokens (prefix, enabled, last used) |
| POST   | `/admin/tokens`            | issue a token `{"name":"dev"}` → plaintext shown ONCE |
| POST   | `/admin/tokens/:id/revoke` | disable a token                                    |
| POST   | `/admin/tokens/:id/enable` | re-enable a token                                  |
| PUT    | `/admin/tokens/:id/model-choice` | let a token name its model `{"allow":true}`  |
| GET    | `/admin/usage`             | usage aggregated by user+model (`?user=&model=&from=&to=`) |
| GET    | `/admin/usage/recent`      | raw usage records (`?limit=`)                      |
| GET    | `/admin/secrets`           | list stored provider secrets (masked: name, preview, updated_at) |
| POST   | `/admin/secrets`           | set/rotate a secret `{"name":"DEEPSEEK_KEY","value":"sk-…"}` |
| DELETE | `/admin/secrets/:name`     | remove a stored secret                             |
| GET    | `/admin/keys`              | list the API-key refs models use, and whether each resolves |

Every `/v1/chat/completions` response carries the routing decision in headers:
`X-FreeRouter-Model`, `X-FreeRouter-Tier`, `X-FreeRouter-Savings`.

## Auth & usage

FreeRouter is a **gateway**: hand each dev a single `frgo_…` token instead of
every provider's key. Tokens are stored hashed (sha256); the plaintext is shown
once at issue time.

- `/v1/*` requires `Authorization: Bearer frgo_…` (per-dev token).
- `/admin/*` requires the static admin token (`FRGO_ADMIN_TOKEN` env or
  `admin_token` in config). If unset, `/admin` is open and a warning is logged.
- Every billed request records `{user, model, tier, prompt/completion/total
  tokens, cost}`. Token counts are the upstream's real numbers; streamed
  requests get `stream_options.include_usage` injected so they bill too.

Query "who used how many tokens of which model": `GET /admin/usage` returns
buckets grouped by `user` + `model`.

### Provider keys

Each model references its upstream key by name (`api_key_ref`). A ref resolves
from the **DB secret store first** (`POST /admin/secrets`), then falls back to an
**environment variable** of the same name — so you can add or rotate provider
keys through the API (or dashboard) without editing the VM's `.env` or
restarting. `GET /admin/keys` shows which refs the models need and whether each
one currently resolves. Secret values are stored server-side and never returned
(listings are masked to a short preview).

### Caller hints (data-driven path)

The request body may declare routing intent, which overrides the classifier:

```json
{ "model": "auto", "tier": 2, "requires_mcp": false,
  "messages": [{ "role": "user", "content": "..." }] }
```

Or use a prompt-prefix mode override: `/simple`, `/medium`, `/complex`,
`/reason`, `/max` (also bracket form, e.g. `[simple]`).

## Choosing a model

By default FreeRouter picks the model and ignores the `model` field. An admin can
let a token choose instead (off for every token until turned on):

```bash
curl -X PUT "$FRGO_URL/admin/tokens/3/model-choice" \
  -H "Authorization: Bearer $FRGO_ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"allow": true}'
```

Then send the model's FreeRouter name, as listed by `GET /v1/models`, not the
provider's model id:

```json
{ "model": "minimax", "messages": [{ "role": "user", "content": "..." }] }
```

That model serves the request or the request fails; no other model takes its
place. Tier hints, prompt-prefix overrides and load-balancing groups do not apply.
An empty `model` or `"auto"` keeps automatic routing.

FreeRouter rejects the request, without calling any provider, with
`{"error": {"message", "type", "code"}}`:

| Status | `code`                    | Reason                                           |
|--------|---------------------------|--------------------------------------------------|
| 404    | `model_not_found`         | no model with that name                          |
| 404    | `model_disabled`          | the model is switched off                        |
| 400    | `model_not_capable`       | it cannot handle the tools, JSON schema or images sent |
| 400    | `context_length_exceeded` | input plus `max_tokens` clearly does not fit in its context window (estimated; the provider decides borderline requests) |

Provider error responses (such as 429) are passed through and, as with automatic
routing, leave no usage record. Served and rejected requests that name a model are
recorded with method `pinned` and tier `0`.

## License

MIT, matching the upstream FreeRouter / ClawRouter lineage.
