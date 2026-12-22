# Compute and worker contracts

These contracts describe a Project's persistent container and the operation Jobs executed inside it. They are passive schema-one records; lifecycle implementation, SSH, databases and storage providers belong in integrations. Scientific operation payloads and the DEFT loop are outside these contracts.

[Enrolled worker channels](../integrations/worker-protocol.md#shared-openshell-listener) distinguish
script and target workers from managed workflow workers. The gateway selects the permitted role before
dispatch. Only the workflow worker can request the files and credentials of its own managed jobs.

## Project container lifecycle

- `ProjectKey` contains owner/workspace `AccessScope`, configured `target_id`, `plan_id` and `project_id`. `project_key(JobKey)` preserves these fields while leaving out Run and Job identifiers. Multiple Runs and Jobs in the same Project share its container; different Projects do not.
- `ProjectSpec.container` is the complete startup profile: digest-pinned image, explicit long-lived startup `argv`, environment, mounts, resources and workdir. The caller supplies a command supported by the image that stays alive between Jobs. The framework never invents a shell or keepalive command. Preparation may pull the exact approved digest through the selected provider before starting the container; a cached digest can skip retrieval.
- `project_handle(spec)` binds the full versioned startup request to a lowercase SHA-256 digest using sorted-key, compact, JSON-escaped UTF-8 JSON. Same Project key and content is idempotent; changed startup content conflicts with the accepted identity. A handle alone is not evidence that the container is ready.
- `ProjectSnapshot` records a persisted version, explicit UTC timestamps, container identity and optional diagnostic. `READY` requires a container identity. `FAILED` requires a typed error and may occur before a container exists. `UNKNOWN` and `STOP_REQUESTED` are nonterminal; neither proves that work stopped.
- Only one Job may be active in a Project. Job completion leaves the same container alive for the next Job, including Jobs in subsequent Runs. After restart, providers reconcile the existing container and persisted evidence; submitting a Job must not silently recreate or restart a missing/stopped Project container.
- `close_project` stops an idle Project container. An active or uncertain Job blocks close. `cancel_project` first persists Project stop intent, blocks new Jobs, then stops the container and confirms it is no longer running. If operation completion evidence is missing, its Job stays `UNKNOWN` even when the Project is `CANCELLED`; stopping a container does not reconstruct a lost Job outcome. A stop acknowledgement alone is not terminal confirmation. These operations preserve other Projects and their Jobs.
- The first local/remote providers support Project cancellation only. Calling Job-level `cancel` raises `CapabilityError` without changing state or stopping the shared container. Terminal Projects cannot silently reopen; providers enforce lifecycle transitions and retain stop intent in their durable journal.

## Job identity and request

- `JobKey` contains owner/workspace `AccessScope`, configured `target_id`, and a complete Plan → Project → Run → Job `ExecutionRef`. Scope labels partition records; providers must validate configured scope and target before external actions.
- `JobSpec` adds a stable `submission_key`, a `ContainerSpec` and optional published input `ArtifactRef`s. Changed content cannot reuse the same accepted job/submission identity.
- `ContainerSpec` requires a digest-pinned image and explicit operation `argv`. The first argument is the operation entrypoint; all arguments remain literal. Environment values are nonsecret strings. Mount sources are paths on the execution target; data transfer and artifact publication remain storage responsibilities.
- `ContainerSpec.credentials` names the environment variables that hold an operation's secrets (an API key): distinct environment variable names, none also given a value in `environment` (`invalid_job_credentials`). The provider resolves each value when it starts the operation and puts it only in that operation's environment, so no value is part of the record, its request digest or a journal. A Project's startup container declares none (`invalid_project_credentials`).
- `ContainerSpec.progress_file` and `ContainerSpec.cancel_file` are two files that an operation shares with its provider. The operation adds a line to the first one now and then to say how far it is, and the provider hands out the newest line (`ComputePort.progress`). It looks for the second one and ends at its next safe point once the file is there; the provider creates it to ask for that (`ComputePort.cancel`). Both are container paths directly in a folder that the container mounts read-write (`invalid_job_path`). Like `argv`, they belong to the operation and not to the Project's profile.
- `ContainerSpec.docker_options` carries immutable finite JSON options for the configured Docker provider, for example `shm_size`, `ipc_mode`, `ulimits`, `network_mode` or `cap_drop`. The provider validates support, converts values to SDK types and rejects options that override framework-owned lifecycle, identity, mounts or resources. These options participate in the request digest; unsupported providers must reject them. Values must be nonsecret.
- Resource requests specify optional CPU/memory limits and explicit GPU devices. Empty GPU devices means no GPU request; `all` must stand alone. Providers must reject unsupported capabilities rather than silently change requirements.
- `ProjectSpec.exclusive_gpus` asks that the Project is alone on its GPUs. The provider refuses to prepare it while another active Project, or a program it does not know, uses one of them, and refuses other Projects those GPUs until it ends. Without it, Projects may share a GPU as before.
- `ContainerSpec.data_mounts` names folders of the worker's data directory, each with a container path. The provider creates a missing folder and mounts nothing else of that directory. `JobSpec.links` makes the names a Job reads its downloaded objects by: a listing that the Job downloads first, the prefix that holds the objects by SHA-256 and the prefix of the Job's own folder.
- A Job must match its prepared Project's immutable image/mount/resource/Docker-option profile. Its `argv`, environment and workdir describe that operation; they are distinct from the Project's startup command. Per-Job resource, mount or Docker-option changes require an explicit compatible Project configuration, not silent mutation of the running container.
- `job_spec_digest(spec)` hashes the full versioned request as sorted-key, compact JSON with JSON-escaped non-ASCII text, encoded as UTF-8. Fields added later are left out while unset (empty transfer lists, unset `links`, `data_dir_mount`, `progress_file` and `cancel_file`, empty `data_mounts` and `credentials`), so a Job keeps the digest it had before they existed. `job_handle(spec)` derives its immutable `JobHandle`; neither helper accepts or launches work.

## State and evidence

- `SUBMITTED`, `STARTING`, `RUNNING` and `UNKNOWN` are nonterminal. Lost acknowledgement or inaccessible target state is not success, failure or cancellation.
- `JobAdmission` records durable `ACCEPTED` or `REJECTED` evidence bound to the full `JobHandle`. A rejected receipt requires a typed error and prevents that same identity from later launching; an accepted receipt does not prove execution. Providers persist rejection before replying with `ErrorInfo.details.job_admission = "rejected"`. An absent receipt cannot fence an in-flight request or authorize replay. Only local transport proof that no request entered its outbound channel permits a safe explicit retry.
- `JobSnapshot` carries persisted version/timestamps, optional container identity and stop intent. `cancel_requested=True` does not imply the workload stopped.
- `SUCCEEDED` requires exit code zero and no error. It describes operation completion, not model quality or benchmark success.
- `FAILED` requires a typed error; failures before execution may have no exit code. Confirmed `CANCELLED` snapshots require persisted stop intent. Providers must establish terminal evidence before constructing these records.
- `JobResult` exists only for a terminal outcome. Published artifacts may be retained for failed or cancelled work, including diagnostic evidence. An unverified target path is not an `ArtifactRef`.
- `JobLogs` distinguishes `truncated` output from `incomplete` output that could not be recovered, for example after worker restart. Log text and operation arguments/environment are omitted from `repr`; explicit wire serialization is not a redaction API.

## ComputePort

| Operation | Result and obligation |
| --- | --- |
| `prepare_project(spec)` | Persist the exact startup request, prepare its Project container and return a stable `ProjectHandle`. Never duplicate startup after an uncertain acknowledgement. |
| `lookup_project(key)` | Find an accepted Project handle without creating work; only confirmed absence permits `None`. |
| `get_project(handle)` | Reconcile persisted identity and current container evidence into a `ProjectSnapshot`. |
| `close_project(handle)` | Stop only an idle Project container; active/uncertain Jobs prevent close. Confirm termination before reporting `CLOSED`. |
| `cancel_project(handle)` | Persist stop intent, block new Jobs, stop the Project container and confirm it stopped before reporting Project `CANCELLED`. Preserve `UNKNOWN` Jobs when their completion evidence is missing. |
| `submit(spec)` | Persist intent before effects and return a stable `JobHandle`. Identical retries find the same work; conflicting payloads fail. Reconcile uncertain submission before further action. |
| `admission(handle)` | Read durable admission evidence without submitting work. `None` means no receipt is available, not a proven rejection. |
| `lookup(key, submission_key)` | Find an accepted handle without creating work. Only confirmed absence permits `None`; transport failure is an error. |
| `get(handle)` | Return a validated `JobSnapshot`; preserve committed terminal evidence and represent uncertainty honestly. |
| `result(handle)` | Return a terminal `JobResult`, or `None` for known nonterminal work. Unknown jobs are explicit errors. |
| `cancel(handle)` | Persist stop intent and ask the Job's operation to end at its next safe point (`ContainerSpec.cancel_file`). The snapshot may still say that it runs. Reject a Job whose container names no such file with `CapabilityError`, without mutation; never stop the shared container for one Job (that is `cancel_project`). |
| `logs(handle, tail=100, max_bytes=65536)` | Return bounded `JobLogs`; tail is 0–10000 and byte limit is 1–262144. |
| `progress(handle)` | Return the newest whole line of `ContainerSpec.progress_file`, or `None` when the container names no such file or there is no line yet. It is what the operation says about itself, never evidence of its state. |

All methods are asynchronous. Persisted identities and request digests must be verified before using a handle. A caller cancellation must not be reported as remote job termination without execution evidence.

## Worker messages

- `WorkerRequest` carries a nonempty RPC `request_id` of at most 256 characters (so a correlated error stays bounded), `WorkerAction` and exactly its action-specific payload. Project actions use `project_spec` for prepare, `project_key` for lookup, or `project_handle` for get/close/cancel. Job actions use `spec` for submit, `key` + `submission_key` for lookup, or `handle` for admission/get/result/cancel/logs/progress. Only logs accepts nondefault log limits.
- `WorkerReply` echoes request ID and action. Project prepare/lookup returns `project_handle`; Project get/close/cancel returns `project_snapshot`. Job actions return the corresponding handle, snapshot, admission receipt, result, logs or progress (one line of at most 8192 characters). The mount check returns `mount_tokens` and `mount_errors`; the readiness check returns `readiness_errors` (each failed check of `READINESS_CHECKS`, `image`, `gpu` and, for a Project with `exclusive_gpus`, `gpu_free`, with its reason) and `free_bytes`; the pull of an image returns `image_state`. Errors carry sanitized `ErrorInfo` and no success payload.
- Successful Project lookup, Job lookup, Job admission, Job result and Job progress replies may carry `None`. Every other successful action requires its evidence record. An unavailable target or failed command must never masquerade as a successful missing record/result.
- RPC request IDs correlate attempts; Project identity or Job/submission identity supplies durable deduplication. Transport implementations enforce payload bounds, match reply correlation and keep protocol data separate from operational diagnostics.
- WorkerService receives commands outside the CV container; the ExecutionWorker controls container execution. These envelopes do not implement either component or prescribe an in-container helper.

## Worker-initiated connections

- `WorkerRegistration` carries configured `worker_id`, `scope`, `target_id` and a fresh process `instance_id`. Hosts match these claims against enrollment. This routing check is not authentication.
- Since registration version 2 it also carries the worker's GPUs, as it listed them when it started: `gpus` (`GpuInfo`: `index`, `name`, `memory_mib` or None, and `shared_memory` for a GPU that uses the system memory) or, when it could list none, `gpu_error` (an error code). Peers of different versions reject each other's registration. `gpu_matches(name, gpu_type)` says whether a GPU is of a type (each word of the type a whole word of the name, or several consecutive ones written together, such as `PRO4500` for `PRO 4500`; in order, ignoring case), `has_gpu_type(registration, gpu_type)` whether one of the worker's GPUs is, `has_gpu_devices(registration, devices, gpu_type=None)` whether it lists a GPU (of the type, when given) at each of the host indexes `devices` (a plan's `gpu_devices`), `gpu_indexes(registration, gpu_type=None)` lists the host indexes of its GPUs (of the type, when given), `has_gpu_count(registration, count, gpu_type=None)` whether it has at least `count` of them (a plan's `gpu_count`), and `gpu_types(registration)` lists its GPU names once each, by index.
- Since registration version 3 it also names the worker's machine, `machine_id`: `machine_identity()`, the SHA-256 of `khai-machine:` and systemd's `/etc/machine-id` (the ID itself is not sent), or None when the worker cannot read it. `same_machine(registration, machine_id)` says whether the worker runs on the machine the host's own `machine_identity()` names (False when either is unknown).
- `HOST_GATEWAY_ALIAS` (`host.docker.internal`): every container the worker creates with a network resolves it to the worker's own machine (`ContainerSpec`), so an operation reaches a server there that listens on the machine's interfaces.
- The target initiates a persistent WebSocket connection to the host listener. JSON-RPC 2.0 envelopes carry registration, application heartbeat and typed WorkerRequest/WorkerReply payloads. The transport belongs in integrations; core retains only domain records.
- WebSocket Ping/Pong checks connection liveness. A separate acknowledged application heartbeat renews worker-side host contact. The worker persists its deadline and, after 900 seconds without contact by default, requests Project termination and confirms the container stopped. Restart and late reconnect cannot erase an expired stop intent.
- A dropped channel makes pending command delivery uncertain. Providers preserve accepted work and reconcile Project/Job state after reconnect without automatically replaying commands. Request IDs correlate attempts, not durable execution identity.
- The current provider uses INET WebSockets for both local and remote workers: plain `ws://` in a trusted environment, or `wss://` when the host has a certificate ([encrypted channel](../integrations/compute.md#encrypted-channel)). Local listeners use loopback; remote listeners require an explicit reachable interface. There is no login: every peer that reaches the listener can register, if it has the host's [version of the worker service](../integrations/worker-protocol.md#version).
- Core contains no network listener, installer, database or Docker client. Integrations implements transport and enforcement; the application supplies endpoint, enrollment and deployment configuration.

## Project execution budget and recovery

- `ProjectSpec.execution_budget_seconds` optionally sets a positive finite duration. Integer and decimal JSON numbers are accepted and normalized consistently (`600` and `600.0` have the same request digest). It is part of the immutable Project request. The provider accumulates GPU Job execution duration across all Runs of the Project, without multiplying by GPU count. Ten minutes using two GPUs consumes ten minutes. CPU/I/O waits inside a GPU Job count; CPU-only Jobs, image preparation, startup and between-Job idle time do not.
- `ProjectSpec.execution_budget_group` optionally shares that immutable allowance across all Projects and generations with the same access scope, target, Plan and group. Members must declare the same duration; closing or cancelling one retains its charge. The optional schema-one addition defaults to no group and is omitted from request hashing when unset, preserving existing Project identities. Workers running the prior contract reject the added grouped profile; upgrade the host and worker together.
- `ProjectSnapshot.execution_seconds` reports accumulated duration; `accounting_uncertain` identifies an estimate/reservation when exact timing cannot be recovered. Providers preserve accounting across restarts and cannot reset usage or invent a completion timestamp after losing execution evidence.
- `PULLING` identifies image retrieval, `STARTING` container startup, `READY` an idle usable container and `RUNNING` an active Job. Pulling may be skipped for a cached approved digest. `READY`/`RUNNING` require a container ID; `PULLING` cannot carry one. A failed precreation image retrieval can remain `PULLING` with typed diagnostics while awaiting explicit retry.
- `stop_reason` records the reason for a persisted stop, for example `budget_exhausted`, `host_contact_expired`, `container_failed` or `requested`. A stop reason is not terminal confirmation; it is valid only in `STOP_REQUESTED`, `UNKNOWN` or a terminal state.
- `STOP_REQUESTED` may include typed `error` diagnostics while termination is unconfirmed, such as retryable `stop_confirmation_pending` with a safe `cause_code`. This remains nonterminal; providers clear transient diagnostics after confirming `CLOSED`/`CANCELLED` and never expose raw engine logs through this field.
- Worker-side enforcement persists stop intent before effects, blocks new Jobs and confirms container termination. On restart it reconciles stored container/exec IDs, pending effects and accounting with Docker. Missing Job completion evidence stays `UNKNOWN` even when container termination is confirmed.

## Provider transition obligations

Core validates individual snapshots; the provider serializes and persists transitions with external evidence.

| Situation | Permitted observation / next action |
| --- | --- |
| Prepare new Project | `PULLING` when image retrieval is needed, then `STARTING` → `READY`; cached images may skip pulling. |
| Image retrieval fails before creation | Preserve nonterminal `PULLING` diagnostics; an explicit identical prepare may retry after confirming no create intent or container exists. |
| Admit / complete Job | `READY` → `RUNNING` → `READY`; keep the same Project container. |
| Request close/cancel or enforce a limit | Persist stop intent and `STOP_REQUESTED` before stopping; confirm termination before `CLOSED`/`CANCELLED`. |
| Lose external-effect evidence | Preserve `UNKNOWN`; reconcile IDs and durable intent before any retry. |
| Observe container failure | Persist `FAILED` evidence before cleanup; missing Job completion evidence remains `UNKNOWN`. |
| Reach terminal state | Never reopen the Project or launch another Job under its identity. |
