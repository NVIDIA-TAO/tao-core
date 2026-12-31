# Tracing model calls through NeMo Relay

With `KHAI_NEMO_RELAY=true` the KHAI gateway records what its agents do, each chat turn, agent run,
tool call and model call with its content, through [NeMo Relay](https://docs.nvidia.com/nemo/relay/about-nemo-relay/overview)'s
Python API. The events go to a local file, and optionally as OpenInference spans to an OTLP backend
such as AURA. KHAI's own telemetry (`llm.call` in `telemetry.sqlite`) keeps counts and durations only,
never content.

Relay runs inside the gateway process: there is no Relay process or port, and the model calls go
straight to `KHAI_LLM_BASE_URL` and `KHAI_DEFT_BASE_URL`. The gap analysis calls the VLM from its own
container, which [traces these calls itself](#the-vlm-calls-of-a-gap-analysis). Other calls made outside
the gateway need a [Relay gateway you run yourself](#recording-calls-made-outside-the-gateway).

## Data flow

```
khai gateway serve
  ├─ Intake, CV agent, Feedback ──► KHAI_LLM_BASE_URL
  ├─ plan supervisor ─────────────► KHAI_DEFT_BASE_URL
  └─ NeMo Relay (in process)
        ├─► nemo-relay/logs/events.jsonl
        └─► OTLP/HTTP, OpenInference spans ──► AURA project   (when an endpoint is set)

gap analysis (a container on a worker)
  ├─ VLM calls ───────────────────► KHAI_DEFT_BASE_URL
  └─ NeMo Relay (in process) ─────► the same AURA project     (when an endpoint and its credential are set)
```

One chat turn is one trace, exported when the turn ends:

```
khai chat turn                      AGENT   session.id = the KHAI session
└─ intake                           AGENT
   ├─ openai.chat_completions       LLM     request, response, tokens
   └─ cv_agent                      TOOL    arguments, result
      └─ khai-cv-agent              AGENT
         └─ openai.chat_completions LLM
```

A plan-supervisor run is a trace of its own (`khai-plan-supervisor`, with `openai.responses` calls),
with the session id of the plan's chat. So is a run of an agent that does a step of a plan
(`khai-step-agent`), but with the plan id as its session id.

A failed tool call's span ends with an error and has no output: the failure is in its status message.

## Turn it on

1. Install the `relay-sdk` extra (Python 3.11 or later). The KHAI Docker image does not have it.

   ```sh
   KHAI_INSTALL_RELAY_SDK=1 khai/scripts/install_cli.sh
   ```

2. Set the flag in the environment or `.env`. These settings are read at each start and never saved to
   `config.yaml`:

   ```sh
   # Off when unset
   KHAI_NEMO_RELAY=true
   # Optional: also export spans, e.g. to AURA
   KHAI_NEMO_RELAY_OTLP_ENDPOINT=<OTLP traces URL>
   # Optional: the spans' service.name
   KHAI_NEMO_RELAY_SERVICE_NAME=khai
   # The backend's credential, with the OTLP endpoint
   AURA_OTLP_AUTHORIZATION="Basic …"
   ```

   Put no comment behind a quoted value: `.env` then keeps the quotes as part of it, and the
   credential is wrong.

3. Restart the gateway. Its log says `NeMo Relay SDK tracing on`.

- Relay's files are in `nemo-relay/` beside the chat database (`~/.khai/nemo-relay/` by default),
  readable by their owner only: `plugins.toml` (written by the gateway; it names the credential's
  variable, not its value) and `logs/events.jsonl`, which
  [`relay_calls.py`](#reading-the-recorded-calls) reads.
- The events and spans hold prompts, responses, and each tool call's arguments and result, never the
  `Authorization` header. Protect them like the chat database.
- Without the extra, with KHAI telemetry off, or when Relay does not start, the gateway logs a warning
  and runs without tracing.
- Tracing changes no endpoint, request or result: a failure inside Relay is logged and the work goes on.

## The VLM calls of a gap analysis

A gap analysis that calls the VLM (`astra_attribute` with `verify`, or `astra_discover`) runs in the data
container, not in the gateway. With `KHAI_NEMO_RELAY=true`, an OTLP endpoint and `AURA_OTLP_AUTHORIZATION`
the gateway tells that Job, and no other, to trace its calls:

```
the Job's environment
  KHAI_NEMO_RELAY=true
  KHAI_NEMO_RELAY_OTLP_ENDPOINT=<the gateway's>     a localhost address becomes host.docker.internal
  KHAI_NEMO_RELAY_SERVICE_NAME=khai
  KHAI_NEMO_RELAY_SESSION_ID=plan-42
  AURA_OTLP_AUTHORIZATION                           only named; the worker asks the gateway for the value

khai-gap-analysis                   AGENT   session.id = the plan id
├─ openai.responses                 LLM     question, answer, tokens; "[image]" for each image
└─ …                                        one for each VLM call
```

- One Job is one trace, exported while it runs. A Job can make hundreds of VLM calls.
- The credential goes to the worker as the VLM's own key does ([a Job's credentials](README.md#a-jobs-credentials)):
  use one that can only write traces.
- The container needs an image whose `khai-data-services` has this tracing and the `nemo-relay` package. An
  older image ignores the settings; one without the package says so in the Job's log. The Job runs untraced.
- Nor does a Job fail because of its trace: when the backend is down or refuses the spans, they are lost.
- An endpoint on the gateway's own machine is out of reach for a worker on another one. The gateway's log then
  says so, and the Job runs untraced.

## Reading the recorded calls

Relay has no viewer for its events. [`relay_calls.py`](../../khai/scripts/relay_calls.py) (Python
standard library only) reads `events.jsonl`, pairs each call's start and end events, and shows KHAI's
model calls by session and turn, not the tool calls. Any part of an id matches.

```sh
python3 khai/scripts/relay_calls.py ~/.khai/nemo-relay/logs/events.jsonl                    # one line per call
python3 khai/scripts/relay_calls.py ~/.khai/nemo-relay/logs/events.jsonl --session 6f1c --table
python3 khai/scripts/relay_calls.py ~/.khai/nemo-relay/logs/events.jsonl --turn turn-1      # requests and responses
python3 khai/scripts/relay_calls.py ~/.khai/nemo-relay/logs/events.jsonl --last             # the most recent turn
```

```
time                 agent         turn      session     tokens in->out  reply
2026-12-22 09:22:18  intake        491ec715  dad44ee1    123 -> 11       Hello! How can I help?
2026-12-22 09:26:47  -             -         i:01a29b92  10 -> 5         OK
```

`agent`, `turn` and `session` come from the scopes around the call; a run of the plan supervisor
or of a step's agent has no turn, so `--turns` shows each of its calls on a line of its own.
For a Relay gateway you run yourself they come from the trace headers, and `i:` marks Relay's own
session for a call without them (trace headers off, the VLM, the `/model` check). `--full` shows every
call, `--raw` prints the request and response JSON as recorded.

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
new file (stop the gateway, move `events.jsonl` away) between test runs.

`--export [FOLDER]` writes the chosen calls (or all) to a folder, by default
`./relay-export-<id>-<time>`: `README.md` (a summary table and what each call changed) and one
`calls/NN-<time>-<agent>-<turn>.request.json` / `.response.json` pair per call (headers, whole body,
usage). The folder is readable by its owner only, since it holds prompts and responses.

## Sending the traces to AURA

AURA analyses agent traces it receives as OTLP spans in the OpenInference convention.

1. Create an AURA project for the KHAI deployment. Its page shows the OTLP endpoint and an
   `Authorization` value once; keep the value out of files others can read.
2. Set `KHAI_NEMO_RELAY_OTLP_ENDPOINT` and `AURA_OTLP_AUTHORIZATION` ([Turn it on](#turn-it-on)).
   `AURA_OTLP_AUTHORIZATION` holds the header value alone, `Basic …`. AURA shows it inside a headers
   line, `Authorization=Basic …,x-langfuse-ingestion-version=4`: keep the part after `Authorization=`
   and before the comma. A value exported in the shell takes precedence over the one in `.env`.
3. Restart the gateway and run one chat turn. The project's traces list it as `khai chat turn`, with
   its session, service and tokens.

At startup the gateway posts an empty span batch and logs a warning when the backend refuses the
credential (401 or 403) or the value still has either part of the headers line. Relay itself drops the
spans without an error when the credential is refused, while the local event file keeps recording.
Without `AURA_OTLP_AUTHORIZATION` the gateway records locally only and says so.

## Recording calls made outside the gateway

The synthetic-data services (`/model sdg`) are called from the gear containers, so the gateway cannot
trace them. To record these calls, run a Relay gateway, a proxy on the model path, and point their base
URLs at it. The same works for the gap-analysis VLM with an image that cannot
[trace its calls itself](#the-vlm-calls-of-a-gap-analysis).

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
2. Point the DEFT profile at the gateway (also with `/model`). Keep the `/v1` path; the API keys stay
   KHAI's own, and the gateway forwards the `Authorization` header when Relay authentication is off.

   ```sh
   KHAI_DEFT_BASE_URL=http://127.0.0.1:4040/v1    # the gap-analysis VLM and the plan supervisor
   ```

   The gear containers call this URL too, which needs a port forward on Linux
   ([Limitations](#limitations)). For the synthetic-data services, point `KHAI_SDG_BASE_URL` and
   `KHAI_SDG_VERIFIER_BASE_URL` at a Relay gateway in the same way.
3. To export these calls as well, add the endpoint to `plugins.toml`, under the observability
   component above, and start Relay with `AURA_OTLP_AUTHORIZATION` in its environment:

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

   Check the credential first: an empty batch must not be refused with `401`.

   ```sh
   curl -sS -o /dev/null -w '%{http_code}\n' -X POST "<endpoint>" \
     -H "Authorization: $AURA_OTLP_AUTHORIZATION" -H 'x-langfuse-ingestion-version: 4' \
     -H 'Content-Type: application/json' --data '{"resourceSpans":[]}'
   ```

### Trace headers

Without `KHAI_NEMO_RELAY`, a Relay gateway can also stand in front of `KHAI_LLM_BASE_URL`. It sees model
calls only, so KHAI can send it each call's correlation as headers:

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

- **A Relay gateway does not group the VLM calls.** The gap-analysis VLM client (tao-data-services) sends no
  trace headers: a Relay gateway records its calls, but not under a plan or session.
- **The VLM calls of a gap analysis are not in the gateway's `events.jsonl`.** The container traces them, and
  its own event file goes with the container: they stay in the OTLP backend only.
- **One DEFT URL for both callers.** `KHAI_DEFT_BASE_URL` serves the plan supervisor and the VLM (and the
  gateway's VLM model check). With `KHAI_NEMO_RELAY=true` and a Relay gateway at that URL, the
  supervisor's and the gap analysis's model calls are recorded twice, once by each. Keep `KHAI_LLM_BASE_URL` at the real
  endpoint for the same reason.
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
- **A Relay gateway exports a session's root span only when it stops.** It opens one root span per
  `x-nemo-relay-session-id`, named `gateway`, with the session id and the service name. While it runs, an
  OTLP backend shows the calls and their tokens, but the trace has no name, session or service yet.
  Stop it with Ctrl-C or `SIGTERM`; a Relay killed outright loses the root spans.
- KHAI does not check that a base URL is a Relay gateway.
