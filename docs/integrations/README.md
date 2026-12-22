# khai.integrations

Own concrete LLM, storage, credentials, telemetry, transfer, compute and worker providers. Consume core contracts. Launch a specified CV container/entry point without importing scientific CV logic. WorkerService infrastructure lives here.


**Status:** scoped SQLite agent persistence, separate memory/knowledge retrieval, an optional OpenAI-compatible model provider, optional S3-compatible object storage, explicit local tokenizer adapter and Project-based local/remote compute are implemented. Other reserved components remain scaffolds. Importing the package does not open databases, start services or access GPUs.


- [SQLite agent stores](sqlite-agent-store.md): conversation, immutable user submissions, private invocation state, internal exchanges and atomic publication/replay.
- [Document RAG](rag.md): bounded ingestion, CPU/endpoint embeddings, SQLite FTS5 + sqlite-vec retrieval, citations and atomic collection publication. Model dependencies are optional; no extra database server is required.
- The same SQLite file exposes separate `memory` and `knowledge` ports with
  explicit sharing/version filters and literal metadata/keyword retrieval.
  Prepared-record writes do not parse sources or publish snapshots atomically.
- [OpenAI-compatible provider](openai-provider.md): explicit configuration and capability checks through the optional `openai` extra. SQLite requires only the Python standard library.
- [Tracing model calls through NeMo Relay](nemo-relay.md): point `KHAI_LLM_BASE_URL` and `KHAI_DEFT_BASE_URL` at a NeMo Relay gateway to record the agents' and the gap-analysis VLM's model calls; `KHAI_LLM_TRACE_HEADERS=true` adds KHAI's correlation headers.
- [S3-compatible object storage](s3-storage.md): `S3StorageController`/`S3Storage` implement core's `StorageController`/`Storage` over boto3 with explicit endpoint, bucket and credentials, through the optional `s3` extra. Transport only: size-checked upload/download/list, no ArtifactRef publication or delete.
- [Code sandbox](code-sandbox.md): where agents run their scripts (`exec_bash`, `exec_python`). `OpenShellSandbox`, for a gateway on the host, creates OpenShell sandboxes through the OpenShell Python SDK (the optional extra `khai[sandbox]`; without it a gateway on the host runs no scripts); `LocalSandbox`, for a gateway in an OpenShell sandbox, runs each script in place. A GPU worker that was [set up for it](code-sandbox.md#turn-it-on-for-a-gpu-worker) runs the scripts of workflow steps in OpenShell sandboxes with GPUs. In these workflows, each script is narrowed by Landlock and a seccomp filter (`confine.py`), one working folder per owner, no network, the datasets read-only, the start and end of each output, scripts that pass their timeout or print too much stopped, and nothing left running after a script.
- [Code execution for Intake](code-sandbox.md#choose-an-execution-mode) adds private scratch sessions, managed commands and reviewed project edits. The [unified gateway](openshell-unified.md) selects CPU, GPU and named target workers from an inventory.
- [Project compute](compute.md): ComputeController, RegisteredComputePlugin, persistent WorkerService and Docker ExecutionWorker. Install workers on their target machines; they connect to the host's [WebSocket listener](worker-protocol.md#worker-transport). A Project retains one container across its Runs and Jobs; cancellation is Project-level.
- The additive RAG contracts are in khai.core, which is in this source tree and installs with this package as one `khai` distribution.

## Layout

- `khai/integrations/`: framework modules; see [component map](components.md).
- `tests/integrations/`: provider behavior, real SQLite contract checks and import/layer checks.
- `docs/integrations/decisions.md`: open contracts and integration decisions.
- `AGENTS.md`: package and cross-package implementation rules.
- `khai/core/`: the khai.core package it consumes, in the same source tree and the same `khai` distribution (no submodules). Besides development, it is part of the worker deployment contract: the installer installs `khai[compute]`, khai.core included, from the checkout's `khai/` folder.

## Development

Python >=3.10; setuptools packaging matches the existing CV packages. From the `khai/` folder:

```sh
python -m venv .venv
# Activate .venv using your shell (Windows: .venv\Scripts; Linux: .venv/bin).
python -m pip install -e '.[test,openai,compute,s3]'
python -m pytest tests/integrations
git diff --check
```

Editable install needs the configured package index for dependencies. The `compute` extra supplies the host WebSocket transport and target Docker worker dependencies; the `s3` extra supplies boto3 for S3-compatible storage (`test` also includes it). Tests use temporary SQLite files, real INET WebSocket connections, controlled provisioning/SSH subprocesses and fake Docker/HTTP boundaries; they do not call a live model or require GPUs. They establish provider behavior, not complete DEFT execution, GPU correctness or live SSH/Docker qualification. Transport tests need permission to bind local sockets. Build artifacts with `python -m pip wheel --no-deps .` when packaging changes.

The four packages (khai.core, khai.harness, khai.integrations, khai.apps) are one source tree and install together as one `khai` distribution; extras select the optional dependencies.

## Worker installation

Install a worker by hand on the machine that will run it; nothing is provisioned from the host. The installer fetches nothing and installs the checkout it lives in (its `khai/` folder), so clone the tao-khai repository:

```sh
git clone <tao-khai url>
cd tao-khai
export KHAI_TARGET_ROOT=$HOME/khai-worker
export KHAI_HOST=<host address> KHAI_HOST_PORT=<host port>
bash khai/integrations/compute/scripts/setup_worker.sh
```

Run it as a non-root user on Ubuntu 22.04/24.04 with systemd, passwordless sudo, a running Docker daemon and an active `docker` group membership (log in again after being added). Docker is checked, not installed. The script installs `khai-worker-<username>.service`, which runs as that user and connects to the host listener. Diagnostics go to `$KHAI_TARGET_ROOT/setup.log`. To update, pull the checkout and re-run the script. On a network that you do not trust, set up an [encrypted channel](compute.md#encrypted-channel) instead. See [components](components.md) and [worker protocol](worker-protocol.md).

## Host-to-worker commands

Every operation the host asks of a worker is one `WorkerRequest`, a versioned contract in `khai.core.contracts.workers` that host and worker code share without importing each other. A request carries a `request_id`, one `WorkerAction` and exactly that action's payload; missing or unrelated fields are rejected. The worker answers with a `WorkerReply` holding the same `request_id` and `action`, plus either the action's result field or an `error`.

`request_id` correlates one RPC attempt; it is not the identity of the work. The transport plugin generates a fresh one for every call, and the worker deduplicates by the Project or Job identity inside the payload, so a retried command never starts the same work twice.

| Action | Payload | Worker effect | Reply field |
| --- | --- | --- | --- |
| `prepare_project` | `project_spec` | Create, or attach to, the Project's container | `project_handle` |
| `lookup_project` | `project_key` | Find an accepted Project | `project_handle`, or none |
| `get_project` | `project_handle` | Observe the Project | `project_snapshot` |
| `close_project` | `project_handle` | Stop a Project that has no active Job | `project_snapshot` |
| `cancel_project` | `project_handle` | Persist stop intent, then stop the container and its Jobs | `project_snapshot` |
| `submit` | `spec` | Admit a Job once; its container operation runs as an exec inside the Project's container, its transfers move objects in the worker service before and after it (see below) | `handle` |
| `lookup` | `key`, `submission_key` | Find an already submitted Job | `handle`, or none |
| `admission` | `handle` | Read the Job's admission receipt | `admission`, or none |
| `get` | `handle` | Observe the Job | `snapshot` |
| `result` | `handle` | Read the Job's terminal result | `result`, or none while it runs |
| `cancel` | `handle` | Persist stop intent, then create the file that the Job's operation looks for (`ContainerSpec.cancel_file`), so that it ends at its next safe point. The container goes on. Refused with `job_cancel_unsupported` for a Job that names no such file: stop it by cancelling its Project | `snapshot` |
| `logs` | `handle`, `tail`, `max_bytes` | Read bounded Job output | `logs` |
| `progress` | `handle` | Read the newest whole line of the file in which the Job's operation says how far it is (`ContainerSpec.progress_file`), at most 8192 characters | `progress`, or none |
| `check_mounts` | `project_spec` | Read the `.khai-mount-check` file (`MOUNT_CHECK_FILE`) of each mount source the Project names, where the worker's launch policy would mount it (`LaunchPolicy.check_source`, the check a Project's mounts pass), as a regular file without following a symlink or waiting on a FIFO; the Project is not prepared and need not exist, nothing is created, and its data directory mount (the worker's own folder) is not checked | `mount_tokens` (source -> text read) and `mount_errors` (source -> code: `mount_root_unavailable`, `invalid_mount_root`, `mount_source_unavailable`, `unsafe_mount_source`, `mount_source_not_allowed`, `mount_token_missing`, `mount_token_unreadable`) |
| `check_readiness` | `project_spec` | Check the worker could run the Project's container now, every check again on each call: `image`, its Docker holds the pinned image (then the registry is not asked: nothing to pull, no login needed) or can pull it with the registry login of the account the worker runs as (`DockerRuntime.check_pull_access`: the account's Docker login file read again, then the registry asked for the image's manifest; nothing is pulled, and only the user logs in: `registry_login_required`, `image_not_in_registry`, `registry_unreachable`, `docker_login_unreadable`); `gpu`, the NVIDIA driver, the GPUs the container asks for and the NVIDIA Container Toolkit with Docker's nvidia runtime (`DockerRuntime.check_prerequisites`); `gpu_free`, only for a Project with `exclusive_gpus`, whether anything else uses those GPUs now (`worker_gpu_busy`: another Project of this worker; `gpu_in_use`: a program KHAI did not start); and the bytes free on the disk of the worker's state directory. The Project is not prepared and need not exist | `readiness_errors` (check -> its error code and message, at most 2048 characters; empty when every check passed) and `free_bytes` |
| `pull_image` | `image` | Get an image, named by its tag, its digest or neither (`latest`), and say how far that is. It does not wait for the pull: the host asks again until the state is no longer `pulling`, and a pull is started once however often it is asked for. The result is kept for 30 s, then a tag is asked anew from the registry. When 8 pulls are running, another image is refused with the retryable `image_pull_busy` | `image_state` (`ImageState`: `image`, `state` `pulling`, `ready` or `failed`, `pinned` `repository@sha256:<digest>` when ready, `error` in words when failed) |

Schema version 2 added object transfers to Jobs and the worker's object URL request below; version 3 added `check_mounts`; version 4 added `check_readiness`; version 5 added a Job's credentials (`ContainerSpec.credentials`), whose values the worker asks its host for when it starts the Job's operation (`worker.resolve_credential`); version 6 added what a container for one workflow step needs: GPUs of its own (`ProjectSpec.exclusive_gpus`, the check `gpu_free`) and, over object storage, only its own files (`ContainerSpec.data_mounts`, `JobSpec.links`); version 7 added `progress` and a `cancel` that asks one Job to end (`ContainerSpec.progress_file` and `cancel_file`); version 8 added a sandbox on the worker for the scripts of an agent (`open_sandbox`, `run_code`, `get_code`, `read_file`); version 9 added files over the worker's connection (`khai://gateway/` URLs and `worker.move_object_part`); version 10 added `pull_image`. Every field is always serialized, so peers of different versions reject each other's messages with `unsupported_schema_version`. It does not come to that: the host uses only workers with its own [version of the worker service](worker-protocol.md#version).

### How a worker shares files with the host

The workflow engine (khai.harness `workflow/site_containers.py`) calls the worker's plugin directly. Before each step it runs `check_readiness` for the step's image and GPUs, and compares `free_bytes` with the space that the site asks for (`min_free_gb`). Once each time a worker starts, it finds out how files reach it:

- Shared folders (`check_mounts`): the host writes a new random token (mode 0644: used once and secret to no one) into each folder that containers mount and sends the worker only their paths; a folder is shared when the worker reads back the same token. A peer that does not see the host's files cannot answer it.
- Object storage: a worker without these folders gets its files through the object URL prefix `transfers_url`, when the site has one. Its containers mount the worker's data directory (`ContainerSpec.data_dir_mount`), and transfers-only Jobs download what each step reads and upload what it made, with presigned URLs. The gateway's own copies go through `RegisteredCompute.uploads` and `downloads`, which the composition root injects (`apps/bootstrap/factory.py`: the gateway's endpoint map and one `S3StorageController` of its own per endpoint and bucket of each batch, up to 8 objects at a time; it creates a missing bucket, like every `create_storage`). No worker command is added for it.
- The worker's connection: at a site without `transfers_url`, the same transfers-only Jobs name URLs below `khai://gateway/`. The worker asks its host for one part of a file after the other, or brings it (`worker.move_object_part`, `compute/object_part_messages.py`), at most 512 KiB each, with the SHA-256 of the whole file at the end. The host answers only for a Job that it sent to this worker, that has not ended and that names this URL in this direction. Its end is `GatewayFiles` (`compute/relay.py`): it reads offered files where they are, and builds incoming ones in `<execution root>/relay` until the engine takes them. That folder is emptied when a copy ends, for whatever reason, and when the gateway starts. A file is refused when it would leave the gateway's disk with less than 1 GiB free (`gateway_disk_full`). See [the files of a step](../harness/workflow-engine.md#the-files).

### Transfers and presigned URLs

A `JobSpec` runs up to three phases in order, each optional but at least one: its `pre_transfers`, its container operation, then its `post_transfers`. A phase starts only after the previous one succeeded, so a Job can stage its input, run, and publish its result as one Job, or only move objects. A Job carries up to 256 transfers. Each moves one object, or every object under a prefix, between an object URL (`s3://<bucket>/<key>` on the host's default endpoint, or path-style `http(s)://<endpoint>/<bucket>/<key>`; parsed by `storage/s3_urls.py`) and the worker's data directory. A transfer names only the URL; the worker keeps the file at the path its key names, without the bucket or endpoint: `s3://mybucket/prefix/file.txt` is `<data dir>/prefix/file.txt`, and the prefix `s3://mybucket/prefix/` is the directory `<data dir>/prefix`. So the host never needs to know a worker's directory layout. A whole bucket (`s3://mybucket/`) would be the data directory itself and is refused, as are two downloads of one key from different buckets. A container that asks for it with `ContainerSpec.data_dir_mount` gets the data directory mounted read-write at that path, so the operation reads what the pre transfers downloaded and writes what the post transfers upload. Transfers run in the worker service, outside the container. The Job is its Project's one active Job throughout and stops with the Project. Storage credentials never reach the worker:

1. The plugin sends the Job as it is; the worker refuses it at admission when a URL is not an S3 URL (`invalid_object_url`).
2. For each object, right before moving it, the worker sends the host `worker.resolve_object_url` with an `ObjectUrlRequest` (`compute/object_url_messages.py`: its Job, the object URL, and `read`, `write` or `list`).
3. The host checks that the Job is the worker's own and names the object ([below](#what-a-worker-may-ask-for)). Then its `ObjectUrlSigner` (`compute/object_urls.py`) signs a GET, PUT or LIST URL with the credentials of the endpoint the URL names (`s3://` URLs use the default endpoint at that moment) and answers with an `ObjectUrlReply`. An endpoint without credentials is refused (`storage_endpoint_unknown`, `storage_default_endpoint_missing`), and the transfer fails.
4. The worker performs the HTTP request itself. A download goes to a private temporary file and replaces its destination once its size, and any expected SHA-256, match. An upload is hashed first and returned as an `ArtifactRef` in the Job's `JobResult`; each phase records its uploads when it ends, so a Job that fails later still reports them.

A failed pre transfer fails the Job before its container operation starts; a nonzero exit fails it before its post transfers. Stopping the Project cancels a running transfer phase, and a Job whose operation succeeded but whose post transfers did not finish is CANCELLED, not SUCCEEDED. Transfers are never resumed or started after a worker restart: a Job interrupted in a transfer phase, or whose operation ends after the restart with post transfers pending, becomes UNKNOWN (`job_transfer_uncertain`). A Job without an operation has FAILED with that code instead: its transfers can be made again, and its Project takes the next Job. While the host is unreachable, the worker waits up to 120 s for a URL and then fails the Job with `object_url_unavailable`. Presigned URLs travel over the worker channel, as plain text unless it is [encrypted](compute.md#encrypted-channel), and expire after the host's configured lifetime (900 s by default); they are never logged.

#### Files that an operation shares with the worker

A Job can name two files in a folder that its container mounts read-write: `ContainerSpec.progress_file`, to which its operation adds a line now and then, and `ContainerSpec.cancel_file`, which tells the operation to end once it is there. The worker reads the end of the first one and creates the second one, on its own side of the mount (`LaunchPolicy.last_line`, `create_file`). An operation can put anything under these names. So the worker checks the folder again like a mount source, follows no link, does not wait on a special file, reads a regular file only, and never changes a file that is there. A file that cannot be read or created is `job_file_unavailable`.

An operation that ends with an exit code other than 0 after it was asked to is `CANCELLED`; one that still ends with 0 is `SUCCEEDED`.

#### Files of a Job's own

A Job with the whole data directory mounted sees the files of every other Job. Two fields avoid that:

- `ContainerSpec.data_mounts` names single folders of the data directory (`DataMount`: `folder`, relative to it, the container path `target`, `read_only` unless it says otherwise). The worker creates a missing folder and mounts only those. A folder that leads out of the data directory through a link is refused (`unsafe_mount_source`), and a container has either these or `data_dir_mount`.
- `JobSpec.links` (`ObjectLinks`) gives the Job's files their names. The worker keeps each object once, by its SHA-256, under the prefix `source`. The Job first downloads a listing, a JSON object that maps each name to the SHA-256 behind it; after the downloads the worker makes every name in the prefix `destination` a hard link to its object (a copy where hard links are not possible). A name that leaves the folder is refused (`object_links_invalid`). When an object is not there, the Job fails with `linked_object_missing` before anything is linked; the host sends all of them again.

- `ContainerSpec.data_scratch` names the folder of the data directory that belongs to this container alone. Once the container is gone, the worker moves that folder out of the way (to `.khai-deleted/`, a rename) and deletes it in the background, as far as its account may: a container that runs as another user can leave files behind that only that user can delete.

A download with an expected SHA-256 is skipped when its destination already holds that content, so the objects that many Jobs read are fetched once per worker. Nothing deletes them: an administrator may empty the folder while no plan runs.

### A Job's credentials

A container operation that needs a secret, such as the API key of the LLM the Astra gap analysis calls, names the environment variable it reads it from in `ContainerSpec.credentials`. The request carries only the name, so the value is in no Job record, request digest or journal, on the host or the worker:

1. The worker refuses the Job at admission when it cannot ask its host for values (`credentials_unsupported`; the service always can).
2. When it starts the Job's operation, and only then, the worker sends the host `worker.resolve_credential` with a `CredentialRequest` (`compute/object_url_messages.py`: the Job and the variable's name) for each credential.
3. The host's `HostWorkerListener` answers with the variable's value from its own environment, when the Job is the worker's own and names it ([below](#what-a-worker-may-ask-for)) and the name is one the host gives out (`credentials`; the gateway serves only the configured DEFT key when the profile requires authentication).
4. The worker passes the values to `DockerRuntime.create_exec` apart from the spec, and they join only that operation's `docker exec` environment. Where the operation prints such a value, the worker keeps `[masked]` instead. A refusal (`credential_not_in_job`, `credential_not_served`, `credential_unset`, `job_not_running`, `worker_binding_mismatch`) or no answer within 120 s (`credential_unavailable`) fails the Job before its operation starts, its error naming the credential.

Values travel over the worker channel, like presigned URLs: as plain text unless the channel is [encrypted](compute.md#encrypted-channel). They are never logged. The startup container of a Project declares none (`invalid_project_credentials`).

### What a worker may ask for

A worker asks its host for two things while it runs a Job: signed object URLs and the values of credentials. The host does not take the worker's word for the Job. It looks the Job up in its own journals (`compute/job_access.py`: `JournaledJobs`) and refuses everything that the Job does not need:

| The worker asks for | The host refuses it with |
|---|---|
| anything for a Job of another scope or target | `worker_binding_mismatch` |
| anything for a Job that this host never sent, that its worker refused, or that has ended | `job_not_running` |
| an object that no transfer of the Job moves in that direction, or the list of a prefix that the Job does not download | `object_not_in_job` |
| a credential that the Job's container does not name | `credential_not_in_job` |

- A transfer of a prefix stands for every object below it. A Job that reads a data set by its prefix can read all of that data set, and nothing beside it.
- A Job counts from the moment it is sent, before its answer arrives, until the host has seen it end. A Job that was asked to stop still counts: it uploads what it has made.
- The journals are files, so the check also works right after a restart of the host, for Jobs that ran meanwhile.
- A Job names its worker by scope and target. So the listener refuses a second worker with the same ones while the first is connected (`worker_target_in_use`); it may try again. All workers of a site have the same token: a worker that claims another one's target while that one is away still gets its place.
- Each refusal is a warning in the host's log with the worker, the Job and the code, never the object or a value.

### Flow

```
HOST                                                    WORKER
ComputeController
  │ ComputePort call, e.g. submit(spec)
  ▼
TransportComputePlugin
  │ checks the key matches its configured scope and target,
  │ builds WorkerRequest(request_id=uuid4, action=SUBMIT, spec=…)
  ▼
HostWorkerListener
  │ with a worker allowlist, checks that worker's binding;
  │ sends JSON-RPC "worker.submit", id=request_id  ───►  WorkerConnection
  │ and waits for the reply, with a timeout              │ validates method, payload, id and binding
  │                                                      │ refuses a duplicate or over-limit request
  │                                                      ▼
  │                                                    WorkerService.dispatch → ExecutionWorker.submit
  │                                                      │ writes the journals, drives Docker
  │ ◄────────── JSON-RPC result carrying the WorkerReply ┘
  ▼
HostWorkerListener matches the reply to the pending request_id
  ▼
TransportComputePlugin checks request_id and action;
an error becomes a typed exception, a result is returned to the controller
```

Each accepted request runs as its own task on the worker, so a slow command does not hold up the others. At most 64 run at once on each connection.

### When a request does not complete

| Where it stops | What the caller gets | What to do |
| --- | --- | --- |
| In the plugin: key outside its configured scope or target | `compute_binding_mismatch` | Fix the caller; nothing was sent. |
| On the host, before sending: worker not connected, oversized message, pending limit, send timeout, request outside an allowlisted worker's binding | `RequestNotSentError` | Retry: the worker never saw it. |
| On the host, before sending: the worker is still running commands the host stopped waiting for (abandoned less than 300 s ago and not answered yet) | `RequestNotSentError` with code `worker_busy` and the number in `abandoned` | Retry later: the worker never saw it. Holding new commands back lets a slow worker drain its queue instead of receiving more copies. |
| After sending, no reply within the request timeout, connection still up | `worker_reply_timeout` with `outcome: unknown`, the `action` and `timeout_seconds` | The worker may still be running it. Reconcile with `lookup`, `admission` or `get`. Never resend `submit` blindly. |
| After sending, the connection is lost | `worker_connection_unavailable` with `outcome: unknown` | Reconcile with `lookup`, `admission` or `get` once the worker registers again. Never resend `submit` blindly. |
| Refused by the worker with a JSON-RPC error: unknown method (`-32601`), invalid payload, identity or binding (`-32602`) | `worker_rpc_rejected` with the `rpc_code` and `outcome: unknown` | Fix the request. A rejected `submit` is not admission evidence, so reconcile before resubmitting. |
| Refused by the worker before dispatch: duplicate of a running request (`worker_request_pending`), in-flight limit (`worker_request_limit`) | `WorkerReply.error` | Retry later. A `submit` refused at the limit is marked `not_dispatched` and raised as `RequestNotAdmittedError`. |
| Failed inside the worker | `WorkerReply.error` with the operation's code, raised as the matching `KhaiError`; anything unexpected becomes `worker_internal_error` | Act on the code. Raw engine messages never leave the worker. |

`RegisteredCompute.call` treats a lost connection and a slow worker differently. After `worker_connection_unavailable` it logs `Worker connection lost (...); waiting for the worker to register again` and calls again every `poll_seconds`. After `worker_reply_timeout` or `worker_busy` it logs the error's message with the attempt number and calls again after a pause that starts at `poll_seconds` and doubles up to `slow_worker_max_delay_seconds` (60 s). The first attempt always has the call's whole timeout; the retry window, `reconnect_seconds` (900 s), starts when it fails, so a long first attempt (a first image pull, a Job start) does not use it up. No pause or retry runs past the window: a retry gets the time left, and once the window is spent the error being retried is the call's.

If the connection drops mid-request, accepted work keeps running on the worker. Its reply is not sent and the request is never replayed; the host learns the outcome after reconnection through `get`, `admission` or `lookup`.

Message format, JSON-RPC error codes and recovery bounds are in [worker protocol](worker-protocol.md); worker setup, logging and safeguards are in [compute](compute.md).

## CI

Run the same checks locally from `khai/`: `python -m pytest tests/integrations` (`make test` runs every suite). GPU tests require qualified workers and remain separate from these import/layer checks.

MR titles: `[KHAI-<id>][<type>] <title>` with an actual issue ID.

## Implementation guidance

See [AGENTS.md](../../khai/AGENTS.md), the [component map](components.md), and [implementation considerations](decisions.md).
