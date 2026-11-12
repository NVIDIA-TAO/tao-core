# KHAI

This folder holds KHAI as one Python distribution, `khai` (`pyproject.toml`), and it is also the
import package `khai`. KHAI is independent of the TAO code elsewhere in this repository.

| Package | Folder | What it holds | Docs | Tests |
|---|---|---|---|---|
| `khai.core` | `core/` | shared contracts, ports and validation, and the CV contracts (`khai.core.cv`) | [docs/core](docs/core/README.md) | `tests/core/` |
| `khai.harness` | `harness/` | agent runtime, the KHAI agents, host-side CV planning and the DEFT loop | [docs/harness](docs/harness/README.md) | `tests/harness/` |
| `khai.integrations` | `integrations/` | model, store, storage, knowledge and compute providers; the GPU worker service | [docs/integrations](docs/integrations/README.md) | `tests/integrations/` |
| `khai.apps` | `apps/` | the `khai` CLI, the gateway service and the application composition (this README) | [docs/apps](docs/apps/components.md) | `tests/apps/` |

Install for development with `uv sync` (every suite's dependencies) and run every suite with
`python -m pytest` from this folder. Each deployment installs its own extras: `apps` for the
gateway and CLI ([Dockerfile](Dockerfile), `scripts/build_image.sh`) and `compute` for a GPU worker
service ([worker setup](docs/integrations/compute.md)). The CV operation package (`khai-op`) and its
GPU operation image are no longer in this folder: they are moving to the TAO repositories. Rules for
changing the code are in [AGENTS.md](AGENTS.md).

## khai.apps

Own CLI, application configuration, request validation, composition and execution host. This is the only production composition root that imports all implementation packages. Domain algorithms stay outside this package.

**Status:** initialization scaffold plus session management. The gateway REST service and the `khai` CLI manage SQLite-backed conversation sessions for a single placeholder user, with no authentication. Plans are not implemented (plan routes and commands report `plans_not_implemented`), a simple chat agent answers messages through an OpenAI-compatible model, and no planning or execution workflow exists. With the `KHAI_CV_*` settings, the chat agent (the khai.harness Intake) makes the user's intent clear and hands its request to the khai.harness CV agent, which checks it and proposes the plan; Intake shows the proposal and creates the plan once the user approves it; the gateway runs the harness plan scheduler and executor threads, which execute the plan with the plan supervisor against the backends in the khai-cv config (it also replans or stops a plan when the user commands it through Intake) and tell the chat when the plan is submitted, when a gear stage ends, when a decision waits longer than expected, when it ends and when a plan command was handled (see the [component map](docs/apps/components.md)).

## Layout

- `apps/`: framework modules; see [component map](docs/apps/components.md).
- `tests/apps/`: import/layer checks plus behavioral tests for configuration, sessions, chat, the gateway and the CLI (SQLite-backed, with a scripted model and a local fake endpoint; no real model is called).
- `docs/apps/decisions.md`: open contracts and integration decisions.
- `AGENTS.md`: package and cross-package implementation rules.
- `core/`, `harness/`, `integrations/`: the packages it composes, in the same source tree and the same `khai` distribution (no submodules).

## Onboarding

On the machine that will run the gateway, from the `khai/` folder of a fresh clone:

If the model endpoint does not report both token limits, first create `.env` with the
missing `KHAI_LLM_MAX_CONTEXT_TOKENS` and/or `KHAI_LLM_MAX_OUTPUT_TOKENS` values from its
deployment configuration (see [model token limits](#model-token-limits)). Onboarding preserves
these manual limits; otherwise startup attempts discovery and stops if a limit remains unknown.

```sh
./onboarding.sh
```

It is interactive. It asks whether the gateway runs in an NVIDIA OpenShell sandbox or in a plain Docker container, offers to install OpenShell when it is missing, writes `.env` from `.env.example` with your answers, builds the gateway image, starts the gateway, installs the `khai` CLI into `.venv` and prints the next commands. It asks for `KHAI_LLM_API_KEY` (hidden), `KHAI_LLM_MODEL`, `KHAI_LLM_BASE_URL`, `KHAI_GATEWAY_PORT` (8650), `KHAI_WORKER_LISTENER_ADDRESS` (0.0.0.0), `KHAI_WORKER_LISTENER_PORT` (2333) and, for OpenShell, `KHAI_SANDBOX_NAME` (khai-sandbox) and `KHAI_SANDBOX_POLICY_FILE` (deploy/openshell/policy.yaml). Running it again offers the current `.env` values as defaults and saves the previous file as `.env.backup-<timestamp>`.

Requirements: Docker usable without sudo, `uv` for the CLI, `curl` to wait for the gateway, and for OpenShell what `scripts/install_openshell.sh` checks. Both modes are Linux-only as written: the plain container uses `docker run --network host`.

Each step is a script in `scripts/` that reads `.env` and can be run on its own:

| Script | Does |
| --- | --- |
| `scripts/configure_env.sh openshell\|docker` | Ask the settings again and rewrite `.env`. |
| `scripts/install_openshell.sh` | Install OpenShell 0.1.6, pinned by the SHA-256 of its installer (see "GPU smoke test in an OpenShell sandbox"). |
| `scripts/build_image.sh` | Build `khai-gateway:v1.0` from the `Dockerfile`, with this folder (`khai/`) as the build context. The same image serves both modes. |
| `scripts/sandbox.sh create\|start\|stop\|status\|delete` | OpenShell: create the sandbox with every gateway setting as `--env`, forward `127.0.0.1:KHAI_GATEWAY_PORT` and `KHAI_WORKER_LISTENER_ADDRESS:KHAI_WORKER_LISTENER_PORT` into it. Inside, the listener binds `0.0.0.0`, because a host address does not exist there. `create` replaces an existing sandbox and its database. |
| `scripts/container.sh run\|start\|stop\|status\|logs\|delete` | Docker: run the container on the host network with the gateway settings in a private `--env-file` that is removed after start. `run` replaces an existing container and its database; `logs` follows the gateway output. |
| `scripts/install_cli.sh` | `uv sync --locked --inexact --extra apps` into `.venv`; `--inexact` keeps extra packages such as test tools. |
| `scripts/rerun_gpu_smoke.sh [all\|worker\|gateway\|test]` | Redeploy `khai-worker.service` on this machine from this checkout's `khai/integrations/compute/scripts/` (`setup_worker.sh`, passwordless sudo), rebuild and recreate the gateway the way `KHAI_DEPLOY_MODE` deploys it (plain Docker preserves its named state volume; configure OpenShell persistence separately), then run `khai smoke-test gpu`. S3 settings come from `KHAI_SMOKE_S3_ENDPOINT`, `_BUCKET`, `_ACCESS_KEY_ID`, `_SECRET_ACCESS_KEY` or are asked for; `KHAI_WORKER_ROOT` (default `$HOME/khai-worker`) and `KHAI_WORKER_HOST` (default `127.0.0.1`) locate the worker. |

The deployment settings (`KHAI_DEPLOY_MODE`, `KHAI_SANDBOX_*`, `KHAI_CONTAINER_*`) configure these scripts and are not passed to the gateway. S3 settings are not part of `.env`; they are given per command (see below).

Verified only with stub `docker`, `openshell`, `uv` and `curl` (`tests/apps/test_onboarding.py`): the answers, the written `.env` and the commands the scripts issue. Onboarding has not been run end to end against real Docker and OpenShell.

## Development

Optional context summarization using rough token estimation is described in
[context compaction](docs/apps/context-compaction.md).

Python >=3.10; setuptools packaging matches the existing CV packages.

```sh
python -m venv .venv
# Activate .venv using your shell (Windows: .venv\Scripts; Linux: .venv/bin).
python -m pip install -e '.[apps,cv,test]'   # or: uv sync (the dev group), or: make install
python -m pytest tests/apps
git diff --check
```

Editable install needs the configured package index for build dependencies. Tests run on loopback only and do not require GPU or external network access. Passing them proves the session and chat behavior against a scripted model and a local fake endpoint, not a real model, GPU execution or planning. Build artifacts with `python -m pip wheel --no-deps .` when packaging changes.

The four packages (khai.core, khai.harness, khai.integrations, khai.apps) are one source tree and install together as one `khai` distribution; extras select the optional dependencies.

## Sessions and chat quick start

Requires the `apps` extra (already in the development install above).

```sh
cp .env.example .env     # fill in model/key and manual limits when metadata lacks them; .env is git-ignored
khai gateway serve &     # 127.0.0.1:8650, database ~/.khai/khai.db, reads ./.env (client commands read only KHAI_GATEWAY_HOST/PORT from it)
khai session new         # prints the session ID, then opens an interactive chat (/help, /history; /exit or Ctrl-D leaves)
khai session list
khai session resume <id-or-prefix>   # shows history, then continues the chat
khai session new --no-chat           # create only
```

The model key is read from `KHAI_LLM_API_KEY` (or the variable named by `KHAI_LLM_API_KEY_ENV`); `OPENAI_API_KEY` is no longer read, and `gateway serve` warns when only that one is set. Without `KHAI_LLM_MODEL` the gateway still manages sessions, and chat reports `chat_not_configured`. The CLI chats over server-sent events (`POST /v1/sessions/{id}/chat/stream`); `POST /v1/sessions/{id}/chat` is the plain REST equivalent. Every turn is saved to the session's SQLite records. Required with `KHAI_LLM_MODEL`: `KHAI_LLM_BASE_URL` and `KHAI_CHAT_SYSTEM_PROMPT`; token limits can be supplied manually or discovered at startup as described below. Other settings: `KHAI_GATEWAY_AGENT_NAME` and `KHAI_GATEWAY_AGENT_VERSION` (required, no default), `KHAI_DATABASE_PATH`, `KHAI_WORKSPACE_ID`, `KHAI_GATEWAY_HOST` (loopback only), `KHAI_GATEWAY_PORT`, `KHAI_ENV_FILE`, `KHAI_CHAT_WATCH_SECONDS` (how often the open chat shows plan updates, default 3; 0 turns it off; read by the CLI from the shell environment, not from `.env`), and the `KHAI_LLM_*` and `KHAI_CHAT_*` variables listed in `.env.example`. There is no authentication and one placeholder user (`dummy-user`); see the REST API and limitations in the [component map](docs/apps/components.md).

## Model token limits

`KHAI_LLM_MAX_CONTEXT_TOKENS` and `KHAI_LLM_MAX_OUTPUT_TOKENS` are optional manual
overrides. Omit or comment out either setting to discover that limit during gateway startup;
an explicit blank, zero, negative or non-integer value is an error. With both supplied,
startup makes no discovery request and does not need the API key until the first model call.

Discovery reads `GET <KHAI_LLM_BASE_URL>/models`, matches the exact `KHAI_LLM_MODEL` ID,
and uses the configured API-key variable, timeout, response-size bound and HTTP opt-in.
It needs credentials at startup. Supported metadata inside the matching `data` entry:

| Catalog format | Context limit | Output limit |
| --- | --- | --- |
| vLLM / NVIDIA NIM | `max_model_len` | Usually absent; supply a manual output cap |
| OpenRouter | `context_length` or `top_provider.context_length` (smallest reported bound) | `top_provider.max_completion_tokens` |
| Standard OpenAI-compatible `/models` | Not reported | Not reported |

Manual values always win, including when discovery reports a different ceiling. Partial
metadata fills only the limits it provides; startup names any still-missing settings to
configure manually. An unknown model, invalid metadata, authentication or transport failure
stops startup with a typed error. There is no fallback model, completion probe or inferred
output limit. The reserve remains `KHAI_LLM_CONTEXT_RESERVE_TOKENS=4096` unless explicitly
changed; output plus reserve must be smaller than context. [Context compaction](docs/apps/context-compaction.md)
also checks its summary output cap against the effective model output cap.

For a vLLM/NIM endpoint reporting `max_model_len`, for example, omit
`KHAI_LLM_MAX_CONTEXT_TOKENS` and set `KHAI_LLM_MAX_OUTPUT_TOKENS=1024`. For an endpoint
without limit metadata, set both values from its deployment configuration.

## Object storage check

`khai storage check` verifies an S3-compatible bucket from this machine: it creates the storage through khai.integrations' `S3StorageController`, which creates the bucket if it is missing, uploads a small dummy file under `khai-storage-check/`, downloads it and compares the bytes. The bucket is given on the command line, never read from the environment or `.env`:

```sh
khai storage check --s3-endpoint https://s3.example.com --s3-bucket my-bucket \
  --s3-access-key-id <id> --s3-secret-access-key <secret> [--s3-region us-east-1] [--s3-addressing-style path]
```

The secret is visible in shell history and the process list; use a key limited to the bucket. It prints `ok: ...` and exits 0, or prints the error code and exits 1; when the storage cannot be created, the logged line carries the reason code (for example `storage_access_denied`) and never a credential. Invalid settings name the field, never its value. The dummy object is left in the bucket.

The S3 provider (khai.integrations) and the storage contracts (khai.core) are in this source tree; no `PYTHONPATH` override is needed.

## S3 endpoints and transfer Jobs

Workers never receive S3 credentials. The gateway keeps a map of S3 endpoints and their credentials **in memory only** (gone when it restarts), managed with:

```sh
khai storage endpoint add --endpoint http://10.86.83.44:8333 --access-key-id <id> --secret-access-key <secret> [--region us-east-1] [--default]
khai storage endpoint list      # endpoint, region, last 4 characters of the key ID, default; never the secret
khai storage endpoint remove --endpoint http://10.86.83.44:8333
```

These call `PUT`, `GET` and `DELETE /v1/storage/endpoints` (`DELETE` takes `?endpoint_url=`). The first endpoint added becomes the default, and `--default` moves it; `s3://<bucket>/<key>` object URLs resolve to the default endpoint, while `http(s)://<endpoint>/<bucket>/<key>` (path style) names its endpoint directly. Endpoints are normalized to `scheme://host[:port]`. Invalid settings are refused with `invalid_storage_config` naming the field, never its value.

A Job can move objects before and after its container operation, or only move them (`JobSpec.pre_transfers` and `post_transfers`, see khai.integrations). A transfer names only its object URL; each worker keeps the file in its own data directory at the path the object key names, so the gateway never needs a worker's directory layout. While the Job runs, the worker asks the gateway over the worker channel (`worker.resolve_object_url`) for a presigned URL for each object, and the gateway signs it with the credentials of the endpoint the URL names (`s3://` URLs use the default endpoint at that moment). The gateway does not check the object against the Job's transfers: **any registered worker can get a URL to read, list or write any object the gateway's credentials reach**, and with open enrollment any machine that reaches the listener port can register. An object whose endpoint has no credentials is refused, and that transfer fails. Signing is local: the gateway contacts no S3 endpoint to sign, also under OpenShell. The URLs expire after `KHAI_OBJECT_URL_EXPIRY_SECONDS` (default 900, 60 to 604800). They travel over the plaintext worker channel, so keep it on a trusted network; anyone holding one can use it until it expires.

## Worker listener

`khai gateway serve` also starts a worker listener (khai.integrations `HostWorkerListener`) with **open enrollment**: it accepts the registration of any worker that connects, without configuring worker names, scopes or targets first. It listens on `0.0.0.0:2333` by default, so local and remote workers alike connect out to `ws://<this host's address>:2333`. It is a second socket that serves no HTTP route; the REST gateway stays on loopback, and only this listener uses the wildcard address.

- Settings: `KHAI_WORKER_LISTENER_ADDRESS` (an IP address, never a name; it replaced `KHAI_WORKER_LISTENER_HOST`, which is now refused with `retired_setting`), `KHAI_WORKER_LISTENER_PORT` (0 picks a free port) and `KHAI_WORKER_LISTENER_ENABLED` (`false` turns the listener off). `gateway serve` prints the configured address before starting; the real port, which differs when the port is 0, appears in the startup log.
- The two wildcard addresses are single-stack, not dual-stack: `0.0.0.0` accepts IPv4 workers only and `::` accepts IPv6 workers only (verified on Linux against both loopback families). Choose the one your workers dial, and run two hosts if you need both.
- The channel is plaintext and unauthenticated. Anything that can reach the port can register as any worker, take a worker name away from a legitimate worker, or fill the connection limit. Expose it only on a trusted network.
- A port that cannot be bound stops startup rather than running without the listener.
- Worker side: a person prepares each worker machine by cloning the tao-khai repository onto it and running, from inside that checkout, `bash khai/integrations/compute/scripts/setup_worker.sh` with `KHAI_TARGET_ROOT`, `KHAI_HOST` and `KHAI_HOST_PORT` exported. The script installs the worker service on that machine from the checkout; this application does not provision workers remotely. **`KHAI_HOST` and `KHAI_HOST_PORT` on the worker must equal the address this application is reachable at and `KHAI_WORKER_LISTENER_PORT`.** This is the most common misconfiguration and nothing validates it at install time: a mismatched worker installs successfully and then reconnects in a loop without registering. See `.env.example` for the commands and the khai.integrations documentation for the installer's prerequisites.
- Registering a worker does not start any work. Only the GPU smoke test below, run on request, sends execution requests to a registered worker.
- The listener needs `websockets`, so `pyproject.toml` now requires `khai[compute]` (in the `apps` extra) and `uv.lock` carries it. Verified by building a fresh environment with `uv sync --locked --no-dev --extra apps` and starting `khai gateway serve` in it. In an environment that predates this change, reinstall or set `KHAI_WORKER_LISTENER_ENABLED=false`; otherwise startup fails with `missing_compute_dependency`.
- Deployment: under OpenShell, `scripts/sandbox.sh` forwards `KHAI_WORKER_LISTENER_ADDRESS:KHAI_WORKER_LISTENER_PORT` (default `0.0.0.0:2333`) into the sandbox, so workers on this machine dial `127.0.0.1:2333` and workers on other machines dial `<this host's address>:2333`; the gateway forward stays on loopback. With Docker, `scripts/container.sh` uses the host network, so the listener binds that address on this machine directly. Open enrollment has no worker authentication, so restrict the port to trusted networks with a firewall.
- The gateway installs no GPU operation code or dependencies: GPU operations run in the worker image and the host reads only the shared contracts in `khai.core`.

## Gear-session Jobs on a worker

Every gear-session Job runs in a compute Project on a registered worker, through ComputeController;
the harness never starts a process for a Job. The khai-cv config's `data_gear.execution` names the
images and which one each operation uses (khai.harness `cv/loop/session.py`). It may also name
the worker (`worker_id`; default: the first to register) and the operation containers' `container_user`
(`user[:group]`, able to write the Job folders) and `shm_size`. The gateway runs the gear sessions' Jobs
through its worker listener when that section is present:

- One Project (a long-lived container of one pinned image, started with `khai-op idle`) per plan
  Project and image, prepared on its first Job, closed when the gear stage ends and cancelled when
  the plan is stopped.
- The worker runs on this machine: every Project mounts `<data_gear.root>/compute/jobs` read-write at
  `/khai/jobs` and the site's data and models stores read-only at `/khai/data` and `/khai/models`;
  inputs are hard-linked into the Job's folder and outputs are read where the Job wrote them. The
  worker's `allowed_mount_roots` must cover those folders.
- A remote worker (files through an S3 bucket) is not supported yet.

See the limits in khai.harness `cv/runner/operations.py` (`ComputeSite`) and [components](docs/components.md).

### Gear-session Jobs under OpenShell

Mounts mode needs the gateway and the worker to see the same folders, and an OpenShell sandbox has its
own filesystem. Verified on OpenShell 0.1.6 (Docker driver) with the worker running natively on the same
machine and a PAS plan run from the sandboxed gateway:

1. Let the OpenShell gateway bind host folders into sandboxes. In `~/.config/openshell/gateway.toml`
   (and `OPENSHELL_GATEWAY_CONFIG=<that file>` in `~/.config/openshell/gateway.env`, then
   `systemctl --user restart openshell-gateway`):

   ```toml
   [openshell]
   version = 2

   [openshell.gateway]
   compute_driver = "docker"

   [openshell.drivers.docker]
   socket_path = "/var/run/docker.sock"
   allow_driver_config = true
   enable_bind_mounts = true

   [openshell.drivers.docker.resource_admission]
   enabled = false
   ```

   OpenShell calls host bind mounts an unsafe operator override: every sandbox of that gateway may then
   mount host folders.
2. In `.env`, set `KHAI_SANDBOX_MOUNTS` to the folders the CV config, the site's stores and
   the gear sessions' folder (`data_gear.root`) live in (comma-separated absolute paths, `:ro` for read-only);
   `scripts/sandbox.sh create` mounts each at its own path.
3. Use a copy of the sandbox policy that allows those folders (`filesystem_policy.read_write` or
   `read_only`) and runs the gateway as a user that can write them (`process.run_as_user` and
   `run_as_group`, numeric IDs allowed), and point `KHAI_SANDBOX_POLICY_FILE` at it.
4. Model downloads: `NGC_API_KEY` / `HF_TOKEN` in `.env`; the policy's `model_sources` rule allows the
   NGC and Hugging Face hosts. `scripts/sandbox.sh` passes them with `--env`, so code in the sandbox can
   read them; moving them to an OpenShell provider is not done yet.

## GPU smoke test

A check of the whole host→worker path on real hardware, run on request through the gateway:

```sh
khai smoke-test gpu \
  --s3-endpoint https://s3.example.com --s3-bucket my-bucket \
  --s3-access-key-id <id> --s3-secret-access-key <secret> \
  [--worker <worker id>] [--wait-seconds 60] [--s3-region ...] [--s3-addressing-style ...]
```

The CLI sends `POST /v1/smoke-tests/gpu` and prints each step as the gateway streams it. The gateway:

1. Waits up to `--wait-seconds` (default 60, at most 3600) for the worker named by `--worker` to be registered, or for any worker without it (the first registered one is used).
2. Prepares a GPU Project on that worker from `pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime`, pinned by digest (CUDA 12.8 also covers Blackwell GPUs). The worker pulls the image, about 4.5 GB the first time, and starts the container with every GPU and its own data directory mounted at `/khai/data` (`ContainerSpec.data_dir_mount`).
3. Submits a Job that renders a 1536x1024 Mandelbrot PNG with PyTorch on CUDA into `/khai/data/khai-gpu-smoke/<run>/fractal.png`, and reports its state, exit code and output.
4. Submits a transfer Job that uploads the PNG to `<endpoint>/<bucket>/khai-gpu-smoke/<run>/fractal.png`. The transfer names only that URL: the worker reads the file at the path its object key names in its data directory, which is where step 3 wrote it. The worker service, outside the container, computes the file's SHA-256, asks the gateway for a presigned PUT URL, uploads, and returns the SHA-256 and size in the Job result.
5. Downloads the object with the gateway's own S3 client to `<KHAI_GPU_SMOKE_DIR>/downloads/<run>/fractal.png` and checks that its SHA-256 and size match what the worker uploaded.
6. Closes the Project, or cancels it if any step failed or the run was cancelled.

Before step 1 the command adds (or replaces) the `--s3-*` endpoint's credentials in the gateway's endpoint map, so `khai storage endpoint add` is not needed for it.

The command prints `passed: ...` and exits 0, or prints `error [<code>]: ...` and exits 1. Ctrl-C closes the stream, and the gateway then cancels the run and its Project (exit 130). The gateway logs every step with the prefix `GPU smoke test <run>:`. Nothing is retried.

- The gateway needs no path on the worker. Each worker has its own data directory (`data_dir` in its `worker.json`; setup sets it to `<KHAI_TARGET_ROOT>/data` by default, or `KHAI_DATA_DIR`). A worker whose `worker.json` predates `data_dir` refuses the test until it is added or setup is re-run. The `--worker-data-root` flag and the request's `worker_data_root` field are gone.
- One test runs at a time; another request gets 409 `smoke_test_in_progress`. Without the worker listener the route answers 409 `worker_listener_disabled`.
- `KHAI_GPU_SMOKE_DIR` (gateway setting) is where the gateway keeps the Job and Project journals and downloaded images; default `~/.khai/gpu-smoke`, and `/var/lib/khai/gpu-smoke` in the image.
- The stream sends a `: keepalive` comment every 15 s, so a long image pull does not trip the CLI's read timeout.
- `KHAI_GPU_SMOKE_TEST` and `KHAI_GPU_SMOKE_WORKER_DATA_ROOT` are gone; the gateway refuses to start with them set (`retired_setting`).

Limits:
- **The secret stays on the gateway.** The S3 access key and secret travel in the request to the gateway (loopback) and stay in its memory; the worker only gets a presigned URL for the one object, over the plaintext worker channel. The secret is visible in the CLI's shell history and process list, so prefer a key limited to the test bucket.
- **Host and workers upgrade together.** Transfer Jobs and object URL requests need worker messages at schema version 2; a worker running the previous version rejects every request. Transfers that named a worker path are no longer accepted, so a worker or gateway journal written before this change must be cleared. Workers no longer need the `s3` extra.
- **Images stay on the worker.** Each run leaves its PNG under the worker's data directory and its object under `khai-gpu-smoke/` in the bucket; nothing deletes them.

### GPU smoke test in an OpenShell sandbox

The previous, startup-flag version of this test was verified on OpenShell 0.1.6 (Docker driver, Linux) with the gateway in the sandbox and the worker running natively on the same machine. The on-demand version has not been run against a real sandbox or worker yet.

1. Install OpenShell: `./onboarding.sh` offers it, or run `scripts/install_openshell.sh`. It pins the release and the SHA-256 of its installer, checks Docker, and on Linux pins the Docker compute driver in `~/.config/openshell/gateway.env`. The OpenShell gateway runs as a systemd **user** service: if your user manager started before your account joined the `docker` group (likely with lingering enabled), the service cannot reach Docker and the script tells you to run `sudo systemctl restart user@$(id -u).service`. `openshell status` must report `Connected`.
2. The gateway downloads the image from S3 in step 5, so the sandbox policy must allow the endpoint you pass with `--s3-endpoint`. Uncomment the `s3_endpoint` rule in `deploy/openshell/policy.yaml` (or your `KHAI_SANDBOX_POLICY_FILE`), set `host`, `port` and `allowed_ips`, and apply it to the running sandbox with `openshell policy set --policy <file> <sandbox name>`. OpenShell refuses private (RFC 1918) addresses unless `allowed_ips` covers them. A blocked download fails the test with `gpu_smoke_storage_unavailable`.
3. Stop any gateway running natively (it would hold the worker listener port), then run `./onboarding.sh` and choose OpenShell, or `scripts/sandbox.sh create` with an existing `.env`. Workers on this machine keep `KHAI_HOST=127.0.0.1`, `KHAI_HOST_PORT=2333`.
4. Run `khai smoke-test gpu ...` on this machine.

Observing it:
- The CLI prints every step. `openshell sandbox connect <sandbox name>` also attaches to the gateway's console; detach with Ctrl-P Ctrl-Q. `openshell logs <sandbox name>` shows only OpenShell's own records, including the allowed S3 requests, not the gateway's output.
- The downloaded image is at `/var/lib/khai/gpu-smoke/downloads/<run>/fractal.png` inside the sandbox. `openshell sandbox download` reads only the workspace, so copy it there first: `openshell sandbox exec <sandbox name> -- cp <that path> /sandbox/` and then `openshell sandbox download <sandbox name> /sandbox/fractal.png .`.
- `scripts/sandbox.sh` passes every gateway setting with `--env`, which OpenShell intends for non-secret values; the model key ends up in the sandbox definition. Moving it to an OpenShell provider is not done yet.

## Optional document knowledge

Document RAG is opt-in and separate from conversation memory and the existing CV catalog.
`khai knowledge build/publish/query/head/retire/rebuild-index` administers explicit local
collections without a running gateway. With RAG enabled, Intake retrieves against its current
user text and the CV agent against its structured intent. See [knowledge setup and commands](docs/apps/knowledge.md)
for CPU model provisioning, endpoint configuration, publication and evidence behavior.

The core, harness and integrations packages are in this source tree and install with the
application as one `khai` distribution:

```sh
uv sync --locked
uv run --locked pytest tests/apps
```

The default development group includes test tools and the lightweight `rag-index` provider
needed by the retrieval tests. It does not load/download an embedding model. Production
builds use `uv sync --locked --no-dev --extra apps`; RAG remains an explicit production extra.

GPU-operation packages are not host dependencies. The focused RAG tests inject embeddings;
they do not establish real model quality or GPU coverage. For the image with a bundled CPU
embedding model and a persistent knowledge database, see [RAG container setup](docs/apps/knowledge-container.md).

## CI

Run the same checks locally from `khai/`: `uv sync --locked`, then `uv run --locked pytest` over every suite (or `make test`). GPU qualification requires configured workers.

MR titles: `[KHAI-<id>][<type>] <title>` with an actual issue ID.

## Implementation guidance

See [AGENTS.md](AGENTS.md), the [component map](docs/apps/components.md), and [implementation considerations](docs/apps/decisions.md).
