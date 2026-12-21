# Tracing model calls through NeMo Relay

KHAI talks to its models through an OpenAI-compatible endpoint. To record the model calls
(the request, the response, the timing, the tokens) place a [NeMo Relay](https://docs.nvidia.com/nemo/relay/about-nemo-relay/overview)
gateway in front of that endpoint and point KHAI's base URLs at the gateway. KHAI's own
telemetry (`llm.call` in `telemetry.sqlite`) keeps counts and durations only, never content.
The Relay gateway can record content and export it (ATOF, ATIF, OTLP) to a backend.

This is the basic integration. KHAI has no Relay client, SDK or hook: the gateway is a proxy
on the model path, and KHAI only adds correlation headers when you turn them on.

## Data flow

```
khai gateway (Intake, CV agent, Feedback)   ── KHAI_LLM_BASE_URL  ──┐
plan supervisor (Responses API)             ── KHAI_DEFT_BASE_URL ──┤
gear containers: gap-analysis VLM           ── KHAI_DEFT_BASE_URL ──┤
                                                                    ▼
                                         NeMo Relay gateway  (records LLM start/end events)
                                                                    │  same path, same Authorization
                                                                    ▼
                                         upstream OpenAI-compatible endpoint
```

One chat-agent call with trace headers on (values from the call's telemetry correlation):

```
POST http://127.0.0.1:4040/v1/chat/completions
Authorization: Bearer …                      # KHAI's key, passed through unchanged
x-nemo-relay-session-id: 6f1c…               # chat session; a plan's calls without one use the plan id
x-nemo-relay-request-id: model-turn-1-3      # the model request (LLMRequest.request_id)
x-khai-session-id: 6f1c…
x-khai-turn-id: turn-1
x-khai-plan-id: plan-42                      # only for calls made for a plan
x-khai-invocation-id: inv-7
x-khai-agent: intake
x-khai-purpose: agent
{"model": "…", "messages": […], …}
```

## Setup

1. Start the Relay gateway (the `nemo-relay` CLI from the NeMo Relay release) with the real endpoint
   as its upstream, and an exporter in the `plugins.toml` beside its `config.toml`. Checked with
   NeMo Relay 1.0.0; `enable_full_payloads = true` keeps whole requests in the start events.

   ```toml
   # plugins.toml
   version = 1

   [[components]]
   kind = "observability"
   enabled = true

   [components.config]
   version = 4
   enable_full_payloads = true

   [components.config.atof]
   enabled = true

   [[components.config.atof.sinks]]
   type = "file"
   output_directory = "/var/log/nemo-relay"
   filename = "events.jsonl"
   ```

   ```sh
   nemo-relay --config ./config.toml --bind 127.0.0.1:4040 \
     --openai-base-url https://inference-api.nvidia.com/v1 gateway start
   ```

   Use `gateway start`, not `daemon` (the multi-user daemon does not pass model calls through).
   Event files hold prompts and responses: protect them like the chat database.
2. Point KHAI at the gateway. Keep the `/v1` path; the API keys stay KHAI's own, and the gateway
   forwards the `Authorization` header when Relay authentication is off.

   ```sh
   KHAI_LLM_BASE_URL=http://127.0.0.1:4040/v1     # Intake, CV agent, Feedback
   KHAI_DEFT_BASE_URL=http://<address>:4040/v1    # plan supervisor and the gap-analysis VLM
   KHAI_LLM_TRACE_HEADERS=true                    # optional: the correlation headers above
   ```

   Both base URLs are also changed with `/model`. A plain-http URL works unless
   `KHAI_LLM_ALLOW_HTTP=false` (harness profile only).
3. Restart the gateway. `KHAI_LLM_TRACE_HEADERS` is read at each start from the environment or
   `.env` and never saved to `config.yaml`; it is off by default.

## What the trace headers carry

`KHAI_LLM_TRACE_HEADERS=true` makes both providers (harness and DEFT) send, on every model
request, the correlation bound where the call is made
([`trace_headers`](../../khai/integrations/llm/openai.py)). Each header is sent only when
its value is a plain identifier (`[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}`); others are left out.
They hold identifiers and agent labels only, never prompt text, content or credentials, and they
cannot replace `Authorization` or `Accept`.

| Header | Value |
|---|---|
| `x-nemo-relay-session-id` | KHAI session id, else the plan id |
| `x-nemo-relay-request-id` | the model request id (`LLMRequest.request_id`) |
| `x-khai-session-id`, `x-khai-turn-id`, `x-khai-plan-id`, `x-khai-invocation-id` | KHAI's correlation ids, when bound |
| `x-khai-agent`, `x-khai-purpose`, `x-khai-task` | the agent name, the call's purpose and task label, when bound |

The `x-nemo-relay-*` headers are Relay's own correlation headers: Relay opens one session scope per
`x-nemo-relay-session-id`, so a KHAI chat's calls share the KHAI session id in Relay's events. A call
without it (trace headers off, or the VLM) gets its own `gateway-isolated-…` session. The `x-khai-*` headers are
recorded with the call's request headers (`data.headers` of the ATOF start event). Relay also
forwards them to the upstream endpoint, which must accept unknown headers.

## Limitations

- **The VLM calls carry no trace headers.** The gap-analysis VLM client runs in the gear
  containers (tao-data-services) and is not KHAI's provider: its calls reach Relay through
  `KHAI_DEFT_BASE_URL` and are recorded, but they are not grouped under a plan or session.
- **One DEFT URL for both callers.** `KHAI_DEFT_BASE_URL` serves the plan supervisor and the VLM
  (and the gateway's VLM model check); routing only one of them through Relay is not possible.
- **Not every model endpoint.** The synthetic-data services (`/model sdg`: `KHAI_SDG_BASE_URL`,
  `KHAI_SDG_VERIFIER_BASE_URL`) call their own endpoints; point those at Relay too to record them.
  Startup limit discovery (`/models`) and the VLM model check carry no trace headers.
- **The gear containers must reach the gateway.** For a worker on the same machine a
  `localhost`/`127.0.0.1` DEFT URL is rewritten to the containers' host-gateway alias, which a
  Relay gateway bound only to `127.0.0.1` does not accept: bind it to an address the containers
  reach, or run a Relay gateway on the worker machine. A remote worker needs an address it can
  reach. In an OpenShell deployment the gateway's address also needs an egress rule.
- KHAI does not check that the base URL is a Relay gateway, and adds no Relay hooks (Relay has
  hooks for Claude Code, Codex and Pi only); turns and tool calls are not Relay scopes.
