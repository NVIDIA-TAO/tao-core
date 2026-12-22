# Worker connection protocol

## Worker transport

The default workflow listener and the [enrolled execution listener](#shared-openshell-listener)
use the same WebSocket protocol. The following defaults describe a standalone workflow listener.

The host listens on an explicit IPv4/IPv6 address and port. WorkerService connects to `ws://host:port`, or to `wss://host:port` when the channel is [encrypted](compute.md#encrypted-channel), for both local and remote targets, and uses one bidirectional WebSocket for registration, commands, replies and application heartbeats. Local composition selects loopback. The worker is installed by an operator on its own machine, then dials the host over this WebSocket; the host never connects to or provisions the worker.

**There is no login.** Every peer that reaches the port can register. `worker_id`, `scope`, `target_id` and `instance_id` are routing/partition identities, not credentials: a peer can take any identity that the listener accepts, a configured one when an allowlist is set, any identity under open enrollment (the default), which also applies no scope or target partitioning to the requests it routes. So the port belongs on a trusted network.

- **Plain channel**: whoever can listen to it can read everything.
- **Encrypted channel** (TLS 1.3, `compute/tls.py`): the host shows its certificate, and the worker checks it before it sends anything. The host does not check who the worker is.

A listener speaks one of the two, never both, and neither side falls back to plain text. This default workflow listener uses no client certificates.

## Shared OpenShell listener

The [unified gateway](openshell-unified.md) checks the configured worker ID, scope, target ID,
runtime, GPU map and target images. Each provider receives a view of its permitted workers.
Only the workflow workers can request plan credentials, signed URLs or transfers for their Jobs.

Use `KHAI_WORKER_TRANSPORT=ws` on loopback or an isolated trusted network. The connection is
unencrypted and gives no proof of the peer's identity. An inventory restricts routing, but another
host with access to the listener can impersonate a worker. A unified deployment with a Docker
workflow worker requires `ws`. Follow the [standard encrypted workflow setup](compute.md#encrypted-channel)
for a separate TLS workflow listener.

Script-only listeners also accept `mtls` with a CA, key, certificate and matching worker
certificate fingerprints. Configure the same transport on each peer. Never mix the default
listener's TLS settings with execution enrollment or silently fall back to plaintext.

The worker service version, local `worker.json` format and registration schema are independent.

| Runtime | Role | Current local format | Registration schema |
| --- | --- | --- | --- |
| `docker` | Workflow Projects and training | 4 | 5 |
| `openshell` | CPU session | 3 | 8 |
| `openshell-gpu` | GPU experiment | 4 | 9 |
| `openshell-target` | Dedicated reviewed target | 5 | 10 |
| `openshell` or `openshell-gpu` with `target_images` | Reviewed targets, with optional sessions | 6 | 11 |

### OpenShell CPU transport

`worker.cpu_stream` exchanges command, input, workspace and output chunks for the active Job.
The gateway accepts a working copy only after confirmed cleanup. `worker.target_stream` carries
reviewed jobs and declared artifacts separately, including on a worker with both roles.

### OpenShell GPU transport

A GPU worker reports its assigned indices and physical UUIDs. A reviewed target on the same worker
requires the exact sorted set of routed image digests in `target_images`. Changing any enrollment
requires a restart and new approvals.

## Version

A worker sends the version of its worker service in its registration (`service_version`). The host compares it before it reads anything else, and from a registration in any layout, so that a worker of an earlier or later KHAI is recognized too. A worker with another version than the host's gets the retryable error `worker_outdated`, whose data name the `required_version`. It keeps trying with the usual delays, and its own watchdog for a lost host still counts. The host remembers it for five minutes after its last attempt (`HostWorkerListener.outdated_workers()`, at most 64 of them, none with the ID of a connected worker). It is never among `workers()`. What users see: [Versions of the worker service](compute.md#versions-of-the-worker-service).

## Wire messages

Use JSON-RPC 2.0 text messages, one object per WebSocket message. The `websockets` library handles frames, protocol Ping/Pong and connection handshakes. The optional `compute` dependency pins a Python 3.10-compatible library major version.

| Direction | Method | Parameters / response |
| --- | --- | --- |
| Worker → host | `worker.register` | A versioned `WorkerRegistration` ([schema by runtime](#shared-openshell-listener), version 5 for workflow workers: with the version of its worker service, `service_version`; its GPUs, `gpus`, or why it lists none, `gpu_error`; its machine, `machine_id`, a digest of its `/etc/machine-id`; and why it cannot run the scripts of agents, `sandbox_error`, null when it can; an incompatible registration is refused with `worker_outdated`); response contains the same `registration` and `lease_timeout_seconds`. |
| Worker → host | `worker.heartbeat` | `{"heartbeat_id": N}`, strictly increasing on this connection; response echoes the same integer. |
| Worker → host | `worker.resolve_object_url` | A versioned `ObjectUrlRequest` (schema version 2, defined in `compute/object_url_messages.py`) for an object a transfer of the Job the worker runs needs; the id equals its `request_id`. The host signs it only for a running Job of this worker that moves the object ([rules](README.md#what-a-worker-may-ask-for)). The response is an `ObjectUrlReply`: a presigned GET/PUT URL with its expiry, or a typed refusal such as `object_not_in_job`, `job_not_running`, `worker_binding_mismatch`, `storage_endpoint_unknown`, `storage_default_endpoint_missing`, `object_urls_unsupported` or `object_url_busy` (more than 16 pending on the connection). Malformed parameters get `-32602`. |
| Worker → host | `worker.resolve_credential` | A versioned `CredentialRequest` (the worker channel's schema version, defined in `compute/object_url_messages.py`) for the value of one credential of a Job whose operation the worker starts (`ContainerSpec.credentials`); the id equals its `request_id`. The host gives out only the names it was configured with (the gateway's: its LLM API key variable), read from its own environment when asked, and only for a running Job of this worker that names the credential ([rules](README.md#what-a-worker-may-ask-for)). The response is a `CredentialReply`: the value (never logged or persisted) or a typed refusal such as `credential_not_in_job`, `credential_not_served`, `credential_unset`, `job_not_running`, `worker_binding_mismatch` or `credential_busy` (more than 16 pending on the connection). Malformed parameters get `-32602`. |
| Host → worker | `worker.<action>` | A versioned `WorkerRequest`, currently schema version 10; response is its matching `WorkerReply`. Actions include `prepare_project`, `get_project`, `submit` (Jobs with a container operation, transfers or both), `admission`, `get`, `logs`, `progress` (how far a Job's operation says it is), `cancel` (ask a Job's operation to end), Project close/cancel, `check_mounts` (what the worker reads in each folder's mount check file) and `check_readiness` (whether it could run a Project's container now: its registry login for the image, its GPU prerequisites, whether the GPUs of a Project with `exclusive_gpus` are free, the free space of its disk) and `pull_image` (get an image, named by its tag or its digest; the answer is an `ImageState`: `pulling`, `ready` with the image by its digest in `pinned`, or `failed` with the reason in `error`). For the scripts of an agent there are `open_sandbox`, `run_code`, `get_code` and `read_file` ([how they are used](code-sandbox.md#on-a-gpu-worker)). Peers of different versions reject each other, so the host and its workers upgrade together. |

Correlated requests require a non-null string or integer ID. Requests contain `jsonrpc: "2.0"`, `method`, `params` and `id`. Responses contain the same `id` and exactly one of `result` or `error`. Command IDs must also match `WorkerRequest.request_id`; method/action, scope and target must agree. Domain errors live in typed `WorkerReply.error` inside a JSON-RPC `result`. JSON-RPC errors represent protocol failures, never durable execution rejection.

Malformed JSON returns `-32700`; invalid envelopes `-32600`; unknown methods `-32601`; invalid parameters `-32602`. Temporarily occupied registration/capacity returns `-32001` with a safe `data.code` and `data.retryable`; permanent binding/schema rejection remains `-32602`. Protocol violations flush their error before a WebSocket protocol close (1002), and temporary admission closes use 1013. Messages reject duplicate JSON keys, non-finite values, binary payloads, oversized content and unsupported schema versions. This profile does not support batches. Notifications receive no response and never execute compute operations; every operation needs an explicit correlation ID.

## Worker Rx and Tx tasks

After its registration request and reply, a worker serves the connection with two parallel tasks. The Rx task reads every host message and routes it: a command is validated and dispatched as its own task, a reply settles the heartbeat, object URL or credential request it answers. The Tx task is the channel's only writer: it sends, in order, everything the other tasks queue on the connection, namely command replies and refusals, heartbeats, object URL and credential requests. Queuing never waits, so a slow write cannot stop the Rx task from reading. A message is validated when it is queued, so an invalid one fails only its producer. The queue holds one reply per in-flight command plus 64 more messages; a full queue means the host stopped reading, and the worker aborts the connection (`worker_send_backlog`) and reconnects. A reply goes back only on the connection its command arrived on, and messages still queued when a connection ends are dropped, never sent on the next one. The host side keeps writing directly, because a host call must know whether its request was sent.

## Recovery and bounds

- Messages are limited to 1 MiB of encoded JSON. Compression is disabled. Local encoding failures happen before admission; oversized replies become bounded, correlated errors without pretending an operation was rejected.
- Registration has a separate capacity and timeout. Duplicate live identities cannot replace active connections (`worker_already_connected`), nor can a worker with another ID for the same scope and target (`worker_target_in_use`). Stale registrations expire from missing application heartbeats.
- Host calls and worker dispatches default to 64 in-flight commands. A valid JSON-RPC error resolves only its matching RPC; it does not close the channel or fail unrelated requests. It is not durable Job-admission evidence.
- A worker capacity refusal proves only that this correlated attempt was not dispatched. It is retryable and creates no permanent rejection of the Job identity. The transport plugin exposes `RequestNotAdmittedError` only for a correlated retryable SUBMIT reply carrying `request_admission: not_dispatched`; the controller resets only the matching attempt. Missing receipts, lost replies and generic protocol errors remain UNKNOWN. In particular, a generic `worker_rpc_rejected` SUBMIT response carries no admission proof: reconnect or a configuration correction does not unlock that Job identity. Reconcile worker execution and durable admission evidence before an operator chooses a replacement submission; changing a submission key blindly can duplicate an operation.
- Host calls and worker dispatches are bounded. A caller timeout/cancellation retains a bounded correlation until its late reply or connection loss; it does not cancel accepted execution. A command sent without a reply within the request timeout fails with `worker_reply_timeout` (`outcome: unknown`) and the connection stays up. While any command abandoned less than 300 seconds ago is still unanswered, the host sends no new command to that worker and refuses it as `worker_busy` (not sent), so a slow worker is not handed more copies of work it is still doing; an older abandoned command no longer holds commands back. If abandoned correlations alone fill the connection limit, the host disconnects so a worker can reconnect with fresh correlation capacity. Outstanding operations remain UNKNOWN and are never replayed automatically.
- Both sides log what used to be silent. The host logs `Worker <id> disconnected: <reason> (connected <n> s, <m> commands without a reply)` for every registered connection that ends; the reason names a missed heartbeat lease (`worker_heartbeat_timeout`), an invalid heartbeat (`worker_heartbeat_invalid`), a protocol error, the worker closing the WebSocket, the host aborting it or the listener closing. A reply that arrives after the host stopped waiting is dropped with `Worker <id> answered <action> <n> s after the host stopped waiting`. The worker logs `Host request <id> (<action>) took <n> s` for any command that took longer than 10 seconds, with its error code when it failed.
- A connection loss fails unresolved RPCs with unknown delivery. Accepted commands continue. Reconnection never resends commands automatically: use durable Project/Job identities and admission/status lookup to reconcile.
- A correlated registration rejection preserves the safe `data.code` and retryability in a typed error and a warning once per repeated rejection episode; remote text is not logged. It closes normally instead of being treated as a malformed acknowledgement.
- Worker reconnect uses exponential delay capped at 30 seconds (or a larger configured base), continuing until service shutdown. Network unavailability does not terminate the service before its safety watchdog can act.

## Two distinct health checks

Library Ping/Pong detects a broken WebSocket. It does not refresh the Project safety deadline. Configure a heartbeat lease with headroom for network jitter (at least twice the heartbeat interval is recommended); the protocol requires the interval to remain below the negotiated lease.

Only a validated application registration/heartbeat acknowledgement queues `ExecutionWorker.record_host_contact(observed_at)`. The configured contact clock matches the worker accounting clock; `observed_at` is captured when the acknowledgement arrives, not when persistence finishes. The reader signals the heartbeat pong immediately and uses the negotiated lease for its acknowledgement timeout. One serialized contact updater consumes a bounded FIFO of 64 observations outside the read loop, so a slow Docker stop cannot block command replies or heartbeat traffic. The FIFO preserves intermediate contact times rather than manufacturing a gap by coalescing them; if persistence cannot keep up and fills it, the channel closes conservatively. Contact persistence does not acquire the container lifecycle lock or retry Docker stops. `WorkerService` independently calls `ExecutionWorker.enforce_safeguards()` every second by default, including while disconnected. ExecutionWorker persists the 900-second host-contact deadline and Project budget; restart must reconcile and enforce an overdue deadline before a new acknowledgement can renew it. Once stopping is committed, reconnect cannot undo it.

A transient Docker-enforcement failure keeps the committed stop intent and is retried on the next safeguard tick, without restarting WorkerService or its connection. An unresolved failure emits a safe warning on the first attempt and at most once per 60 seconds afterward, with attempt count and elapsed monotonic time; raw engine errors are excluded. This is observability, not a promise of forced removal or an additional stop-escalation policy. Only the explicit retryable safeguard error is handled this way; a failed safety-persistence check stops new channel admission and surfaces the failure for service recovery. Accepted effects are drained before dependencies close. A stopped WorkerService cannot enforce a deadline until restarted; systemd restart and startup reconciliation are the recovery mechanism, not an independent machine-level watchdog.
