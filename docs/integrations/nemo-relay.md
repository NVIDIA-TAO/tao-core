# Tracing model calls through NeMo Relay

KHAI talks to its models through an OpenAI-compatible endpoint. To record the model calls
(the request, the response, the timing, the tokens) place a [NeMo Relay](https://docs.nvidia.com/nemo/relay/about-nemo-relay/overview)
gateway in front of that endpoint and point KHAI's base URLs at the gateway. KHAI's own
telemetry (`llm.call` in `telemetry.sqlite`) keeps counts and durations only, never content.
The Relay gateway can record content and export it (ATOF, ATIF, OTLP) to a backend such as AURA.

This is the basic integration. KHAI has no Relay client, SDK or hook: the gateway is a proxy
on the model path, and KHAI only adds correlation headers when you turn them on. With
`KHAI_NEMO_RELAY=true` the KHAI gateway starts that proxy itself for the harness endpoint; otherwise
you run it and point the base URLs at it ([Setup](#setup)). With `KHAI_NEMO_RELAY_MODE=sdk` the
gateway traces in process instead, through Relay's Python API
([In-process tracing](#in-process-tracing-khai_nemo_relay_modesdk)).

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

## Let the gateway run Relay

Set the flag and keep the real endpoint in `/model` → `khai llm` (`KHAI_LLM_BASE_URL`). These settings
are read at each start from the environment or `.env` and never saved to `config.yaml`:

```sh
KHAI_NEMO_RELAY=true                               # off when unset
KHAI_NEMO_RELAY_BIN=/path/to/nemo-relay            # optional: the Relay CLI when it is not on PATH
KHAI_NEMO_RELAY_OTLP_ENDPOINT=<OTLP traces URL>    # optional: also export spans, e.g. to AURA
KHAI_NEMO_RELAY_SERVICE_NAME=khai                  # optional: the spans' service.name
AURA_OTLP_AUTHORIZATION="Basic …"                  # the backend's credential, with the OTLP endpoint
```

```
khai gateway serve
  ├─ nemo-relay --bind 127.0.0.1:<free port> --openai-base-url <KHAI_LLM_BASE_URL> gateway start
  │     ├─► events.jsonl, and OTLP spans when an endpoint is set
  │     └─► KHAI_LLM_BASE_URL (the real endpoint)
  └─ Intake, CV agent, Feedback ──► http://127.0.0.1:<free port>/v1, with the trace headers
```

- The gateway starts Relay at startup, and once more for each new endpoint set with `/model`. It stops
  them when it stops, and waits up to 15 s for their last export. The harness calls go through Relay
  with the trace headers on.
- Relay's files are in `nemo-relay/` beside the chat database (`~/.khai/nemo-relay/` by default),
  readable by their owner only: `plugins.toml` (written by the gateway; it names the credential's
  variable, not its value), `relay.log`, and `logs/events.jsonl`, which
  [`relay_calls.py`](#reading-the-recorded-calls) reads.
- With an OTLP endpoint, the gateway posts an empty span batch at startup and logs a warning when the
  backend refuses the credential (401 or 403); without `AURA_OTLP_AUTHORIZATION` it records locally
  only and says so.
- `AURA_OTLP_AUTHORIZATION` holds the header value alone, `Basic …`. AURA shows it inside a headers
  line, `Authorization=Basic …,x-langfuse-ingestion-version=4`: keep the part after `Authorization=`
  and before the comma. The gateway warns at startup when the value still has either part. A value
  exported in the shell takes precedence over the one in `.env`.
- When Relay cannot serve the endpoint, the gateway logs a warning and calls the endpoint directly
  (trace headers only with `KHAI_LLM_TRACE_HEADERS=true`): the CLI is missing or does not start, or
  the endpoint is plain `http://` on another machine (Relay forwards to `https://` or loopback
  endpoints only).
- Only the harness profile goes through this Relay. The plan supervisor, the gap-analysis VLM and the
  SDG services call their endpoints directly; to record them, run Relay yourself as below.

## In-process tracing (`KHAI_NEMO_RELAY_MODE=sdk`)

With `KHAI_NEMO_RELAY=true` and `KHAI_NEMO_RELAY_MODE=sdk` the gateway starts no proxy. It traces
through NeMo Relay's Python API, with the same `plugins.toml` and OTLP settings:

- Each chat turn is one trace, a Relay Agent scope with the KHAI session id; each agent run inside it
  is a nested Agent scope. A plan-supervisor run is a trace of its own. Tool calls are Tool spans and
  model calls are LLM spans.
- Every model call the gateway process makes is recorded with its whole request and response, the
  DEFT endpoint (plan supervisor) included. Calls from outside the process, such as the gap-analysis
  VLM in the gear containers, are not.
- Tool spans hold each tool call's arguments and result, as LLM spans hold the model's request and
  response (never the `Authorization` header).
- It needs the `relay-sdk` extra (Python 3.11 or later): `KHAI_INSTALL_RELAY_SDK=1 scripts/install_cli.sh`.
  The KHAI Docker image does not install it. Without it, or with KHAI telemetry off, the gateway warns
  and starts the proxy.

## Setup

Run Relay yourself to record the DEFT and SDG endpoints too, or to share one Relay between gateways.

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
   `gateway start` listens on a loopback address only: Relay 1.0.0 refuses any other `--bind`
   (`explicit Relay gateways require a loopback bind address`).
   Event files hold prompts and responses: protect them like the chat database.
2. Point KHAI at the gateway. Keep the `/v1` path; the API keys stay KHAI's own, and the gateway
   forwards the `Authorization` header when Relay authentication is off.

   ```sh
   KHAI_LLM_BASE_URL=http://127.0.0.1:4040/v1     # Intake, CV agent, Feedback
   KHAI_DEFT_BASE_URL=http://127.0.0.1:4040/v1    # plan supervisor and the gap-analysis VLM
   KHAI_LLM_TRACE_HEADERS=true                    # optional: the correlation headers above
   ```

   The gear containers call the DEFT URL too, which needs a port forward on Linux
   ([Limitations](#limitations)). Both base URLs are also changed with `/model`. A plain-http
   URL works unless `KHAI_LLM_ALLOW_HTTP=false` (harness profile only).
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

## Reading the recorded calls

Relay has no viewer for its events. [`relay_calls.py`](../../khai/scripts/relay_calls.py) (Python
standard library only) reads the ATOF file sink's `events.jsonl`, pairs each call's start and end
events, and shows KHAI's model calls by session and turn. Any part of an id matches.

```sh
python3 khai/scripts/relay_calls.py /var/log/nemo-relay/events.jsonl                    # one line per call
python3 khai/scripts/relay_calls.py /var/log/nemo-relay/events.jsonl --session 6f1c --table
python3 khai/scripts/relay_calls.py /var/log/nemo-relay/events.jsonl --turn turn-1      # requests and responses
python3 khai/scripts/relay_calls.py /var/log/nemo-relay/events.jsonl --last             # the most recent turn
```

```
time                 agent         turn      session     tokens in->out  reply
2026-12-22 09:22:18  intake        491ec715  dad44ee1    123 -> 11       Hello! How can I help?
2026-12-22 09:26:47  -             -         i:01a29b92  10 -> 5         OK
```

`agent`, `turn` and `session` come from the trace headers, or in
[sdk mode](#in-process-tracing-khai_nemo_relay_modesdk) from the scopes around the call; `i:` marks
Relay's own session for a call with neither (trace headers off, the VLM, the `/model` check). `--full`
shows every call, `--raw` prints the request and response JSON as recorded.

Every request repeats the conversation so far, so a call shows only the messages that differ from
the same agent's previous call in the session (`--all-messages` shows them all); after compaction
the whole new request is shown. For a long session:

```sh
python3 khai/scripts/relay_calls.py events.jsonl --sessions                       # one line per session
python3 khai/scripts/relay_calls.py events.jsonl --session 6f1c --turns           # one line per turn
python3 khai/scripts/relay_calls.py events.jsonl --session 6f1c --tail 5 --full   # the last 5 turns
python3 khai/scripts/relay_calls.py events.jsonl --last-minutes 10 --turns        # the last 10 minutes
python3 khai/scripts/relay_calls.py events.jsonl --from "2026-12-22 09:00" --to "2026-12-22 10:00" --turns
```

The file is read line by line and only the chosen calls are read whole: a 1000-turn, 3,000-call,
200 MB file lists in about 0.3 s with about 20 MB of memory. Relay's file sink keeps growing; start a
new file (stop Relay, move `events.jsonl` away) between test runs.

`--export [FOLDER]` writes the chosen calls (or all) to a folder, by default
`./relay-export-<id>-<time>`: `README.md` (a summary table and what each call changed) and one
`calls/NN-<time>-<agent>-<turn>.request.json` / `.response.json` pair per call (headers, whole body,
usage). The folder is readable by its owner only, since it holds prompts and responses.

## Sending the calls to AURA

AURA analyses agent traces it receives as OTLP spans in the OpenInference convention. Relay sends
them next to the local event file. When the gateway runs Relay, set `KHAI_NEMO_RELAY_OTLP_ENDPOINT`
and `AURA_OTLP_AUTHORIZATION` ([Let the gateway run Relay](#let-the-gateway-run-relay)); when you run
it yourself, add an OpenTelemetry endpoint to the same `plugins.toml`.

```
khai gateway ──► Relay gateway ──► upstream model endpoint
                     ├─► events.jsonl (ATOF file sink)
                     └─► OTLP/HTTP, OpenInference spans ──► AURA project (traces, sessions, cost, findings)
```

1. Create an AURA project for the KHAI deployment. Its page shows the OTLP endpoint and an
   `Authorization` value once; keep the value out of files and put it in the environment of the
   process that starts Relay:

   ```sh
   export AURA_OTLP_AUTHORIZATION="Basic …"      # the project's ingest credential
   ```

2. Add the endpoint to `plugins.toml`, under the observability component shown in Setup:

   ```toml
   [components.config.opentelemetry]
   enabled = true

   [[components.config.opentelemetry.endpoints]]
   type = "openinference"          # gives AURA the model name and token counts
   endpoint = "<the project's OTLP traces endpoint>"
   transport = "http_binary"
   service_name = "tao-core-khai"  # AURA groups the traces by service name

   [components.config.opentelemetry.endpoints.headers]
   x-langfuse-ingestion-version = "4"

   [components.config.opentelemetry.endpoints.header_env]
   authorization = "AURA_OTLP_AUTHORIZATION"
   ```

3. Check the credential before starting Relay: an empty batch must not be refused with `401`.

   ```sh
   curl -sS -o /dev/null -w '%{http_code}\n' -X POST "<endpoint>" \
     -H "Authorization: $AURA_OTLP_AUTHORIZATION" -H 'x-langfuse-ingestion-version: 4' \
     -H 'Content-Type: application/json' --data '{"resourceSpans":[]}'
   ```

4. Start Relay from that environment and run one chat turn. The project's traces list it with
   the model name and the input and output tokens.

Relay drops the spans without an error when the variable is missing or the credential is refused,
while the local event file keeps recording; `nemo-relay doctor --offline` reports a missing
variable. With `enable_full_payloads = true` the spans carry the prompts and responses to AURA.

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
  `localhost`/`127.0.0.1` DEFT URL is rewritten to the containers' host-gateway alias
  (`host.docker.internal`, same port). On a Linux host that alias is the Docker bridge address,
  not loopback, and a Relay gateway listens on loopback only. Forward the port from the bridge
  address to the gateway, listening on that address alone:

  ```sh
  ip -4 addr show docker0          # the bridge address, often 172.17.0.1
  socat TCP-LISTEN:4040,bind=172.17.0.1,reuseaddr,fork TCP:127.0.0.1:4040
  ```

  Never listen on `0.0.0.0`: anyone who reaches the port can send model calls through your Relay
  and into its exporter. A remote worker reaches no loopback or bridge address of this machine:
  leave its DEFT calls direct, or give it a forward it alone can reach (a firewall rule). In an
  OpenShell deployment the gateway's address also needs an egress rule.
- **In gateway mode `KHAI_NEMO_RELAY` covers the harness endpoint only**, and its Relay listens on `127.0.0.1`.
  Leave `KHAI_LLM_BASE_URL` at the real endpoint: pointed at another Relay, the calls pass through
  two.
- **In gateway mode a session's root span is exported when Relay stops.** Relay opens one root span per
  `x-nemo-relay-session-id`, named `gateway`, with the session id and the service name, and ends it
  only when the process stops. The turn and model-call spans inside it are exported as they end. While
  Relay runs, an OTLP backend shows the calls and their tokens, but the trace has no name, session or
  service yet, and a sessions view stays empty. Stop the gateway (or your own Relay) with Ctrl-C or
  `SIGTERM` so Relay sends the root spans; a Relay killed outright loses them.
- KHAI does not check that the base URL is a Relay gateway, and adds no Relay hooks (Relay has
  hooks for Claude Code, Codex and Pi only); outside sdk mode, turns and tool calls are not Relay scopes.
