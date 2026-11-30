# KHAI

- [Introduction](#introduction)
- [Repository structure](#repository-structure)
- [Dependencies](#dependencies)
- [Docker images](#docker-images)
- [Architecture](#architecture)
- [OpenShell support](#openshell-support)
- [Onboarding](#onboarding): deploy from a fresh clone, with a local GPU worker, with or without OpenShell
- Reference: [working folder](#working-folder), [model sources](#model-sources),
  [development](#development), [sessions and chat](#sessions-and-chat-quick-start),
  [model token limits](#model-token-limits), [object storage](#object-storage-check),
  [S3 endpoints](#s3-endpoints-and-transfer-jobs), [worker listener](#worker-listener),
  [gear-session Jobs](#gear-session-jobs-on-a-worker), [GPU smoke test](#gpu-smoke-test),
  [document knowledge](#optional-document-knowledge), [CI](#ci), [telemetry](#telemetry)

## Introduction

KHAI is an agentic system that takes your request for a computer-vision model and works it through
to a result. You describe what you need in a chat, through the `khai` CLI: the data, the accuracy
KPI and how many loops to run. KHAI's agents then:

1. make the request clear (**Intake**, the only agent that talks with you);
2. propose a plan for it (the **CV agent**), which Intake shows you;
3. once you approve the plan, run it stage by stage and judge each stage (the **plan supervisor**),
   reporting progress and the end in the chat.

A plan runs in gear stages. The **Data Gear** improves a teacher model on your data with the DEFT
loop: a baseline evaluation, then rounds of mining, training and evaluation. Each round trains the
teacher's starting weights on every sample mined so far (not the previous round's model) and keeps the
better of that model and the best one so far. The **Model Gear** makes
the result deployable (export, quantization, compilation and measurement); it runs when the accuracy
target is met but the performance target is not. Every operation runs as a Job in a pinned GPU
container on a worker machine, never on the machine that runs the agents.

The model catalog is built in: today `siglip2-pas`, SigLIP 2 image/text encoders trained for person
attribute search (PAS), for the task `embedding.retrieval.v1`. Its weights come from Hugging Face and
its starting checkpoint from NGC.

Current limits: there is one placeholder user and no authentication; the worker channel is plaintext
and unauthenticated, so keep it on a trusted network. Plans are made and followed in the chat: the
REST plan routes and `khai plan` commands answer `plans_not_implemented`.

## Repository structure

```text
tao-khai/
├── README.md           this file: deployment, architecture and reference
├── docs/               design and component docs, one folder per package
│   ├── core/  harness/  integrations/  apps/  op/
│   └── migration.md
├── khai/               the khai Python distribution (pyproject.toml) and import package
│   ├── core/           khai.core: shared contracts, ports, validation; the CV schemas and model configs
│   ├── harness/        khai.harness: agent runtime, the agents and their tools, CV planning, the DEFT runner, gear sessions
│   ├── integrations/   khai.integrations: LLM, stores, S3, model sources, compute controller, the GPU worker service
│   ├── apps/           khai.apps: the khai CLI, the gateway service and the application composition
│   ├── op/             khai.op: the CV operation package (khai-op), which runs inside the gear images
│   ├── deploy/openshell/policy.yaml   the OpenShell sandbox policy
│   ├── scripts/        the onboarding steps (configure, install OpenShell, build, run, install the CLI)
│   ├── onboarding.sh   interactive deployment
│   ├── Dockerfile      the gateway image
│   ├── tests/          one suite per package
│   ├── examples/  benchmarks/
│   └── AGENTS.md       rules for changing the code
├── LICENSE
└── SECURITY.md
```

| Package | Folder | What it holds | Docs | Tests |
|---|---|---|---|---|
| `khai.core` | `khai/core/` | shared contracts, ports and validation, and the CV contracts (`khai.core.cv`) | [docs/core](docs/core/README.md) | `khai/tests/core/` |
| `khai.harness` | `khai/harness/` | agent runtime, the KHAI agents, host-side CV planning and the DEFT loop | [docs/harness](docs/harness/README.md) | `khai/tests/harness/` |
| `khai.integrations` | `khai/integrations/` | model, store, storage, knowledge and compute providers; the GPU worker service | [docs/integrations](docs/integrations/README.md) | `khai/tests/integrations/` |
| `khai.apps` | `khai/apps/` | the `khai` CLI, the gateway service and the application composition | [docs/apps](docs/apps/components.md) | `khai/tests/apps/` |

The four packages are one source tree and install together as one `khai` distribution; extras select
what each deployment installs. KHAI is independent of the TAO code: neither imports the other. Rules
for changing the code are in [khai/AGENTS.md](khai/AGENTS.md).

## Dependencies

**Python packages.** Python 3.10 or later. The base install needs only `jsonschema`, `referencing`,
`pydantic` and `pyyaml`; each deployment adds its extras. `khai/uv.lock` pins every version
(`uv sync --locked`).

| Extra | For | Adds |
| --- | --- | --- |
| `apps` | the gateway and the `khai` CLI | `compute`, `s3`, `fastapi`, `uvicorn`, `httpx` |
| `compute` | a GPU worker service (and the gateway's worker listener) | `docker`, `pydantic`, `requests`, `websockets` |
| `s3` | S3-compatible storage | `boto3` |
| `rag-index`, `rag-local`, `rag-endpoint`, `rag-pdf`, `rag-storage` | optional document knowledge | `sqlite-vec`; `sentence-transformers` and `torch` for a local embedding model |
| `openai`, `tokenizer` | an OpenAI-compatible provider, token counting | `httpx`; `transformers`, `jinja2` |
| `op` | the CV operation package in the gear images | `numpy` |
| `test` | the test suites | test tools |

GPU operations and their dependencies are never installed on the gateway: they live in the gear
images.

**The gateway machine** runs Linux and uses `uv` or Python 3.10+ with `venv` and pip. Host mode
needs a running systemd user manager, `ss` and `curl`. The two image-based modes need Docker usable
without `sudo`. The OpenShell installer checks for OpenShell 0.1.6 running as a systemd user
service with Docker as its compute driver.

**A GPU worker machine**: Ubuntu 22.04 or 24.04 (`amd64` or `arm64`), Python 3.10 to 3.12, systemd, a
non-root account with passwordless `sudo` whose active groups include `docker`, a running Docker
daemon, the NVIDIA driver and the NVIDIA Container Toolkit (Docker's `nvidia` runtime), a registry
login to `nvcr.io` for that account, and at least 200 GB free (`min_free_gb`). Setup checks these; from
the OS it installs at most `python3` and `python3-venv`, then builds the worker's virtual environment
with `khai[compute]` ([worker setup](docs/integrations/compute.md)).

**Outside services**:

- an OpenAI-compatible LLM endpoint and its key (`KHAI_LLM_BASE_URL`, `KHAI_LLM_API_KEY`); the Astra
  gap analysis also needs it to accept images through the Responses API, unless onboarding gave the
  gap analysis a VLM endpoint of its own (`KHAI_VLM_BASE_URL`, its key optional;
  [Gap analysis VLM](#gap-analysis-vlm));
- NGC (`NGC_API_KEY`) and Hugging Face (`HF_TOKEN`, optional) for the teacher's files
  ([model sources](#model-sources));
- `nvcr.io`, where the worker pulls the gear images;
- optionally, S3-compatible storage: for a worker that shares no folder with the gateway, and for the
  GPU smoke test's transfer check.

## Docker images

| Image | Where it comes from | What runs in it |
| --- | --- | --- |
| `khai-gateway:v1.0` | Built on the gateway machine by `khai/scripts/build_image.sh` from `khai/Dockerfile` | `khai gateway serve`, in the OpenShell sandbox or a plain Docker container. Its user, `sandbox`, gets the uid of the account that builds it. It bundles a pinned CPU embedding model for document knowledge (`--without-rag` leaves it out). |
| `nvcr.io/nvstaging/khai/khai-pytorch` | Pulled by the worker, pinned by digest | The default gear image: train, evaluate, predict, mine, distill, quantize, export, pseudo_label. |
| `nvcr.io/nvstaging/khai/khai-deploy` | Pulled by the worker, pinned by digest | compile, measure. |
| `nvcr.io/nvstaging/khai/khai-data-services` | Pulled by the worker, pinned by digest | analyze, probe, profile, snapshot, check_disjoint, check_embeddings. |

The gear images, their digests and which operation runs in which are in
[khai/apps/config/khai-cv.json](khai/apps/config/khai-cv.json) (`data_gear.execution`): changing one
is a commit and a gateway image rebuild. A gear session opens one long-lived container of each image
on the worker (`khai-op idle`) and runs each step as a `docker exec` in the container of its
operation's image. The images run `khai-op`, the CV operation package (`khai/op/`, moving to the TAO
repositories). The worker must be logged in to `nvcr.io` to pull them (`docker login nvcr.io`, user
`$oauthtoken`, your NGC API key as the password).

## Architecture

```mermaid
flowchart LR
    user(["You"])
    subgraph gatewayMachine["Gateway machine"]
        cli["khai CLI"]
        subgraph gatewayBox["Host service, OpenShell sandbox or Docker container"]
            gw["Gateway: khai gateway serve<br/>Intake, CV agent, plan supervisor<br/>plan scheduler and executor, gear sessions<br/>compute controller, worker listener :2333"]
        end
        wd[("KHAI_WORK_DIR<br/>site.json, data, models,<br/>state, gears, logs")]
    end
    subgraph workerMachine["GPU worker machine (the same one, or another)"]
        worker["khai-worker-USERNAME.service"]
        gear["gear containers<br/>khai-pytorch, khai-deploy,<br/>khai-data-services"]
    end
    llm[("LLM endpoint")]
    src[("NGC, Hugging Face")]
    reg[("nvcr.io")]
    s3[("S3 storage")]
    user --> cli
    cli -- "REST and SSE, 127.0.0.1:8650" --> gw
    gw --- wd
    worker -- "WebSocket ws://gateway:2333" --> gw
    worker -- "docker exec" --> gear
    gear -. "mounts it (worker on the same machine)" .- wd
    gw -- "HTTPS" --> llm
    gw -- "HTTPS" --> src
    worker -- "docker pull" --> reg
    worker -. "presigned URLs (transfers mode)" .-> s3
```

### Who takes part

Three KHAI programs:

1. **The `khai` CLI**, on the gateway machine, is how you talk to KHAI: sessions and chat
   (`khai session new|list|resume`), the GPU smoke test, storage and telemetry commands. It reaches the
   gateway over REST and server-sent events on loopback (`127.0.0.1:8650`).
2. **The gateway** (`khai gateway serve`, one per deployment) runs directly as a Linux user service or in
   the `khai-gateway:v1.0` image using OpenShell or Docker. It keeps the sessions (SQLite), runs the
   agents (Intake, the CV agent, the Feedback agent, the plan supervisor) against the LLM endpoint, and runs the plan
   scheduler and executor threads, which drive each plan's gear sessions on the host. It downloads
   the teacher's files into the models store and sends every Job to a worker through its compute
   controller and its worker listener (WebSocket, `0.0.0.0:2333`, open enrollment).
3. **The GPU worker service** (`khai-worker-<username>.service`, one per Linux account on a GPU machine, installed natively with
   `khai[compute]`) dials the gateway's worker listener and registers. It runs each Job in a container
   of a gear image through Docker, keeps its own journals, and enforces its safeguards (execution
   budgets, and stopping its containers when the gateway stays out of contact). A worker on the
   gateway's machine shares the working folder with the gateway (mounts mode); one on another machine
   gets the files through S3 (transfers mode).

Outside services: the LLM endpoint (from the gateway, and from the worker for the gap analysis), the
gap analysis' own VLM endpoint when onboarding set one (from the gateway for its check, from the worker
for the analysis), NGC and Hugging Face (from the gateway, for model files), `nvcr.io` (from the worker,
for the gear images) and, optionally, S3 storage (the gateway signs URLs and the worker moves objects;
the worker never holds S3 credentials).

### How a plan runs

1. You chat through the CLI. Intake makes your intent clear and writes the request; the CV agent
   checks it against the model catalog and proposes a plan; Intake shows you the proposal. It lists
   the CV methods the teacher runs (gap analysis, mining: each one yours, the model's own or khai's
   default), the VLM model and endpoint a VLM gap analysis asks (the gateway's default unless you
   chose another; see [Gap analysis VLM](#gap-analysis-vlm)) and the model settings its catalog
   entry names (`shown_config`, e.g. siglip2-pas's augmentation, batch size and optimizer). You can
   change any of them before approving: a method or its VLM model or endpoint goes in the request's
   `methods`, a setting in `model.config` (checked against the model's schema). A model's named
   presets set how it trains, for siglip2-pas `lora` (AS's TAO LoRA recipe, the default) and
   `full_finetune` (TAO's full fine-tuning). The proposal always names the plan's preset (`model_preset`): the
   one you asked for (`model.preset`) or the model's default; your own `model.config` settings win
   over it.
2. You approve it. Intake creates exactly that plan, and the plan scheduler queues and starts it.
   The plan is kept as its record, `<KHAI_WORK_DIR>/state/work/<plan id>/plan.json` (canonical JSON:
   `jq . plan.json` prints it): the proposal you approved, the whole plan, and what the plan leaves
   to the site, as resolved when you approved it: each CV method of the first teacher with every
   param (the gap analysis' VLM model, base URL and key variable, never the key), the teacher's
   whole configuration, the gateway's model endpoints (`llm_endpoint`, `vlm_endpoint`) and the CV
   defaults. The plan's revisions for
   later teachers are not added to it, and each gear Job's `job.json` still records what that Job
   ran with (`<KHAI_WORK_DIR>/gears/compute/jobs/<plan id>.*/job.json`).
3. The executor starts the Data Gear stage: a gear session checks the worker (registry login, GPUs,
   disk space, how it gets the files), opens the gear containers, downloads the model files, stages
   the data and runs the DEFT loop's Jobs on the worker.
4. When the stage ends, the plan supervisor judges it and decides the next step: another teacher, the
   Model Gear, or the end. Rules in code, not in prompts, enforce the budgets, the deadline and
   stop requests.
5. Intake tells you in the chat when the plan is submitted, when a stage ends, when a decision waits
   too long and when the plan ends. When you ask why something failed or what happened to a plan,
   or the CV agent could not propose one, Intake asks the Feedback agent. It gathers the evidence
   with read-only tools and explains the failure from it. The evidence comes from the gateway log
   (refused calls, the drafted tasks, each plan's execution facts), the plan store, the gear
   sessions' records and the Jobs' files and journal.

The component maps go further: [apps](docs/apps/components.md), [harness](docs/harness/components.md),
[integrations](docs/integrations/components.md), and the
[worker protocol](docs/integrations/worker-protocol.md).

## OpenShell support

[NVIDIA OpenShell](https://github.com/NVIDIA/OpenShell) runs the gateway in a sandbox: a filesystem
policy (Landlock), a fixed process identity and network egress that is denied by default. Onboarding
can install it (`khai/scripts/install_openshell.sh`: OpenShell 0.1.6, pinned by the SHA-256 of its
installer, run as a systemd user service with Docker as its compute driver) and
`khai/scripts/sandbox.sh` creates and runs the sandbox. The policy is
[khai/deploy/openshell/policy.yaml](khai/deploy/openshell/policy.yaml), or the file
`KHAI_SANDBOX_POLICY_FILE` names.

### Network egress allowlist

Only these endpoints are reachable from the sandbox, and only by the listed binaries; everything else
is refused.

| Rule | Endpoints (port 443 unless noted) | Binaries | For |
| --- | --- | --- | --- |
| `model_endpoint` | `api.openai.com` | the gateway's Python | The LLM endpoint: change `host` to your `KHAI_LLM_BASE_URL` host. |
| `nvidia_model_endpoint` | `inference-api.nvidia.com` | the gateway's Python | The NVIDIA inference endpoint. |
| `vlm_endpoint` (commented out) | the gap analysis' own VLM endpoint, e.g. `10.0.0.5:8000` (`allowed_ips` `10.0.0.5/32`) | the gateway's Python | Its check of a VLM a plan chooses there; uncomment it and set it to your `KHAI_VLM_BASE_URL` ([Gap analysis VLM](#gap-analysis-vlm)). |
| `model_sources` | NGC: `api.ngc.nvidia.com`, `authn.nvidia.com`, `files.ngc.nvidia.com`, `xfiles.ngc.nvidia.com`; Hugging Face: `huggingface.co`, `cdn-lfs.huggingface.co`, `cdn-lfs-us-1.hf.co`, `cas-bridge.xethub.hf.co`, `us.aws.cdn.hf.co` | the gateway's Python | The teacher's files. Downloads follow redirects to these file hosts, so a host Hugging Face or NGC moves to must be added. |
| `s3_endpoint` | `10.86.83.44:8333` (`allowed_ips` `10.86.83.44/32`) | the gateway's Python | One S3-compatible endpoint. Set it to yours (OpenShell refuses private addresses that `allowed_ips` does not cover), or remove it. |
| `allow_google_com_443` | `google.com`, `www.google.com` | `curl`, `wget` | Connectivity tests from a shell in the sandbox; remove it for real use. |

The HTTPS rules use `tls: skip` (OpenShell relays TLS untouched), because the gateway's HTTP client
does not trust OpenShell's CA; the S3 rule names no protocol, so it relays plain `http://` too. The
binaries are matched by real path: `/app/.venv/bin/python` is `/usr/local/bin/python3.12`. Network rules change live, without recreating the sandbox:
`openshell policy set --policy <policy file> <sandbox name>`. The worker channel needs no egress
rule: workers dial in through a forward.

### Ports forwarded into the sandbox

`scripts/sandbox.sh create` and `start` forward two host ports into the sandbox
(`openshell forward start`); `stop` removes them.

| Host address | Into | For |
| --- | --- | --- |
| `127.0.0.1:KHAI_GATEWAY_PORT` (8650) | the gateway's REST service | The CLI, on loopback only. |
| `KHAI_WORKER_LISTENER_ADDRESS:KHAI_WORKER_LISTENER_PORT` (`0.0.0.0:2333`) | the worker listener | Workers: one on this machine dials `127.0.0.1:2333`, one on another machine `<this machine's address>:2333`. Inside the sandbox the listener binds `0.0.0.0`, because the forward is its only way in. |

### Folders mounted from the host

- **`KHAI_WORK_DIR`**, read-write at the same path: the site (`site.json`), the `data/` and `models/`
  stores, the plan state (`state/`), the gear sessions (`gears/`) and the gateway's logs
  (`logs/gateway/`) ([working folder](#working-folder)). With a GPU worker on this machine it is the
  worker's `<KHAI_TARGET_ROOT>/data` folder, so the gateway and the worker share files directly.
- **`KHAI_SANDBOX_MOUNTS`**, optional: more comma-separated absolute host folders, each at its own path
  (`:ro` for read-only), such as a research pack folder a gear container mounts. Allow each in the
  policy file's `filesystem_policy` yourself.

Host folders need an OpenShell gateway that allows bind mounts: `allow_driver_config` and
`enable_bind_mounts` in its config (`~/.config/openshell/gateway.toml`, named by
`OPENSHELL_GATEWAY_CONFIG` in `~/.config/openshell/gateway.env`). Onboarding asks before writing that
config, and only where none exists ([gear-session Jobs under OpenShell](#gear-session-jobs-under-openshell)).
OpenShell calls this an unsafe operator override: every sandbox of that OpenShell gateway may then
mount host folders.

### Inside the sandbox

- The sandbox gets a temporary copy of the policy file, with `KHAI_WORK_DIR` added to
  `filesystem_policy.read_write` (unless listed) and `process.run_as_group` set to your group. The
  gateway runs as the image's user, `sandbox`, whose uid is yours.
- Read-only: `/usr`, `/lib`, `/bin`, `/sbin`, `/etc`, `/app` (the application and its `.venv`),
  `/opt/khai/models` (the bundled embedding model), `/proc`, `/dev`, `/var/log`. Read-write:
  `/var/lib/khai` (the conversation and knowledge databases, inside the sandbox) and `/tmp`.
- The filesystem and process settings are fixed when the sandbox is created: recreate it to change
  them (`scripts/sandbox.sh create`, which replaces the sandbox and its database).
- Every gateway setting reaches the sandbox as `--env`, the model keys included, so code in the
  sandbox can read them; moving the keys to an OpenShell provider is not done yet.

## Onboarding

This deploys KHAI from a fresh clone: the gateway, the CLI and, on the same machine, a GPU worker.
Run the commands from the `khai/` folder of the clone; `scripts/…` paths are relative to it.

### Gateway and a GPU worker on one machine

1. Check the [requirements](#dependencies) of both the gateway machine and a GPU worker machine.
2. Log in to the gear images' registry as the account that will run the worker:

   ```sh
   docker login nvcr.io    # user: $oauthtoken, password: your NGC API key
   ```

3. Clone the repository and run onboarding:

   ```sh
   git clone ssh://git@gitlab-master.nvidia.com:12051/khai/tao-khai.git
   cd tao-khai/khai
   ./onboarding.sh
   ```

   Choose [host](#directly-on-the-host), [OpenShell](#with-openshell) or [Docker](#without-openshell),
   answer **yes** to installing a GPU worker on this machine, and give the LLM endpoint, model and key
   and your NGC API key. Onboarding installs `khai-worker-<username>.service` in `$HOME/khai-worker` (its data
   folder, `$HOME/khai-worker/data`, becomes the gateway's working folder),
   starts the gateway and installs the `khai` command in `~/.local/bin`.
4. Check the worker and the whole path to it:

   ```sh
   systemctl status "khai-worker-$(id -un).service"
   khai smoke-test gpu                     # waits for the worker, opens each gear image's container, renders on the GPU
   ```

   The smoke test downloads a small public NGC model, so it needs `NGC_API_KEY` ([GPU smoke test](#gpu-smoke-test)).

5. Chat: `khai session new`. Describe the data, the accuracy target and the number of loops; approve
   the plan Intake shows you; follow it in the chat.

### Directly on the host

Choose `host` in `./onboarding.sh`. The gateway runs from the checkout's `.venv` as your
`khai-gateway.service` systemd user unit. Logs go to your user journal. Docker is required only
on machines that also run a GPU worker.

On a shared server, each account needs its own checkout for its `.env` and a different pair of
available ports. For example, one account can use gateway/worker ports `8650/2333` and another
`8651/2334`. Keep each worker pointed at its own gateway's listener port. The default gateway
database is in each user's `~/.khai`, and the default local worker root is `~/khai-worker`.
The gateway and worker APIs are unauthenticated, so use this arrangement with trusted users.

```sh
systemctl --user status khai-gateway.service
systemctl --user restart khai-gateway.service      # reread this checkout's .env
journalctl --user -u khai-gateway.service -f
```

If a previous worker unit already uses your worker root, follow the [worker migration instructions](docs/integrations/compute.md#diagnostics) before reusing it.

The unit starts when your systemd user manager starts. To keep it running after your last logout,
the account needs systemd lingering enabled.

### With OpenShell

Choose `openshell` in onboarding. It offers to install OpenShell when it is missing, then checks that
the OpenShell gateway allows bind mounts and, after asking, writes its config and restarts it. Before
the sandbox is created, check the policy ([network egress allowlist](#network-egress-allowlist)):
point `model_endpoint` at your LLM endpoint's host, and set or remove `s3_endpoint`. Then manage the
gateway with `scripts/sandbox.sh`:

```sh
scripts/sandbox.sh status        # the sandbox phase and the port forwards
scripts/sandbox.sh logs          # follow the gateway's newest log
scripts/sandbox.sh stop          # stop it (its database is kept); start brings it back with both forwards
scripts/sandbox.sh create        # recreate it after changing .env or the image (replaces its database)
openshell policy set --policy deploy/openshell/policy.yaml khai-sandbox   # change network rules live
```

### Without OpenShell

Choose `docker` in onboarding. `scripts/container.sh run` starts the gateway image as a plain Docker
container, `khai-gateway` (`KHAI_CONTAINER_NAME`):

- on the host network (`--network host`): the REST service binds `127.0.0.1:KHAI_GATEWAY_PORT` and the
  worker listener `KHAI_WORKER_LISTENER_ADDRESS:KHAI_WORKER_LISTENER_PORT` on this machine directly;
- with no egress policy: the gateway reaches every host this machine reaches;
- with `KHAI_WORK_DIR` bind-mounted read-write at the same path (`--group-add` your group), and the
  conversation and knowledge databases in a named volume, `khai-gateway-state`
  (`KHAI_CONTAINER_STATE_VOLUME`) at `/var/lib/khai`, which `run` keeps when it replaces the container;
- with the settings in a private `--env-file`, removed once Docker has read it.

```sh
scripts/container.sh status      # the container's state
scripts/container.sh logs        # follow the gateway's output
scripts/container.sh run         # recreate it after changing .env or the image (keeps the state volume)
```

### A GPU worker on another machine

Answer **no** to the local worker. On the GPU machine, clone the repository and, from the clone's root:

```sh
export KHAI_TARGET_ROOT=$HOME/khai-worker
export KHAI_HOST=<the gateway machine's address>
export KHAI_HOST_PORT=2333        # KHAI_WORKER_LISTENER_PORT
bash khai/integrations/compute/scripts/setup_worker.sh
```

`KHAI_HOST` and `KHAI_HOST_PORT` must match the gateway's worker listener: nothing checks them at
install time, and a mismatched worker reconnects forever without registering. Such a worker shares no
folder with the gateway, so it gets the gear's files over S3: set `transfers_url` in the working
folder's `site.json` and add the endpoint with `khai storage endpoint add`
([gear-session Jobs on a worker](#gear-session-jobs-on-a-worker)).

### What onboarding asks and does

`.env.example` sets both model token limits (`KHAI_LLM_MAX_CONTEXT_TOKENS=128000`,
`KHAI_LLM_MAX_OUTPUT_TOKENS=1024`) and onboarding writes them into `.env`; at startup the gateway
lowers either to what the endpoint reports for the model. Endpoints that report no limits, such as
standard OpenAI-compatible ones, use them as they are, so check them against your model (see
[model token limits](#model-token-limits)).

`./onboarding.sh` is interactive. Choose host, OpenShell or Docker and whether to install a local GPU worker. Onboarding writes your answers to `.env`, starts the gateway and offers to install the `khai` command in `~/.local/bin`. Host mode always installs the gateway runtime in `.venv`. The other modes build the gateway image. It asks for `KHAI_LLM_API_KEY` (hidden), `KHAI_LLM_MODEL`, `KHAI_LLM_BASE_URL`, the gap analysis' own VLM endpoint (optional: `KHAI_VLM_BASE_URL`, then `KHAI_VLM_MODEL` and `KHAI_VLM_API_KEY`, hidden and empty for an endpoint that needs none; [Gap analysis VLM](#gap-analysis-vlm)), `NGC_API_KEY` and `HF_TOKEN` (hidden, optional; [Model sources](#model-sources)), `KHAI_GATEWAY_PORT` (8650), `KHAI_WORKER_LISTENER_ADDRESS` (0.0.0.0), `KHAI_WORKER_LISTENER_PORT` (2333), `KHAI_WORK_DIR` (`$HOME/.khai/working_directory`) and, for OpenShell, `KHAI_SANDBOX_NAME` (khai-sandbox) and `KHAI_SANDBOX_POLICY_FILE` (deploy/openshell/policy.yaml). Running it again offers the current `.env` values as defaults and saves the previous file as `.env.backup-<timestamp>`.

For OpenShell, onboarding then checks that the OpenShell gateway lets sandboxes mount host folders (its config, named by `OPENSHELL_GATEWAY_CONFIG` in `~/.config/openshell/gateway.env`, sets `allow_driver_config` and `enable_bind_mounts`). When it does not, onboarding says that OpenShell calls host bind mounts an unsafe operator override (every sandbox of that OpenShell gateway may then mount host folders) and asks; on yes it writes `~/.config/openshell/gateway.toml` as in [Gear-session Jobs under OpenShell](#gear-session-jobs-under-openshell), names it in `gateway.env` and restarts the OpenShell gateway. It never edits a config file that already exists: it stops and tells you which settings to add. On no, it stops before building the image.

A local worker and gateway share `$HOME/khai-worker/data` or `$KHAI_WORKER_ROOT/data` when
overridden. For a host gateway, onboarding claims the worker root, starts the gateway, checks that
its process owns both configured sockets and answers the HTTP probe, then installs the worker pointing at the selected
listener port. For a container or sandbox, the worker installer claims its root before the gateway
mounts its data directory. If you decline the local worker, onboarding prints the install command
for a remote worker. See [dependencies](#dependencies) for the requirements of each mode.

Each step is a script in `scripts/` that reads `.env` and can be run on its own:

| Script | Does |
| --- | --- |
| `scripts/configure_env.sh openshell\|docker\|host` | Ask the settings again and rewrite `.env`. |
| `scripts/install_openshell.sh` | Install OpenShell 0.1.6, pinned by the SHA-256 of its installer (see "GPU smoke test in an OpenShell sandbox"). |
| `scripts/host.sh` | Install or restart the gateway in the current user’s systemd manager using this checkout’s runtime and settings. |
| `scripts/build_image.sh` | Build `khai-gateway:v1.0` from the `khai/` folder, downloading and bundling a pinned CPU embedding model. `--rag-model-directory` supplies a local model instead; `--without-rag` omits local RAG. OpenShell and Docker use the same image. The image's user, `sandbox`, gets your uid (`SANDBOX_UID`; root builds uid 1000), so build it as the account that runs the gateway: `scripts/sandbox.sh` and `scripts/container.sh` refuse an image built for another uid ([Working folder](#working-folder)). |
| `scripts/sandbox.sh create\|start\|stop\|status\|logs\|delete` | OpenShell: create the sandbox with every gateway setting as `--env`, forward `127.0.0.1:KHAI_GATEWAY_PORT` and `KHAI_WORKER_LISTENER_ADDRESS:KHAI_WORKER_LISTENER_PORT` into it. Inside, the listener binds `0.0.0.0`, because a host address does not exist there. `create` prepares `KHAI_WORK_DIR` and mounts it read-write at its own path, then the `KHAI_SANDBOX_MOUNTS` folders; the sandbox gets a temporary copy of the policy file with the working folder added to `filesystem_policy.read_write` (unless listed) and `process.run_as_group` set to your group. `create` replaces an existing sandbox and its database. The gateway's output also goes to a log per start ([When the gateway does not start](#when-the-gateway-does-not-start)); `logs` follows the newest. |
| `scripts/container.sh run\|start\|stop\|status\|logs\|delete` | Docker: run the container on the host network with the gateway settings in a private `--env-file` that is removed after start. `run` prepares `KHAI_WORK_DIR` and bind-mounts it read-write at its own path, with `--group-add` of your group, and gives an existing state volume's files to the image's user. `run` replaces an existing container and its database; `logs` follows the gateway output, which also goes to a log per start ([When the gateway does not start](#when-the-gateway-does-not-start)). |
| `scripts/install_cli.sh [--pip]` | Install the CLI into `.venv`: with uv when it is installed (`uv sync --locked --inexact --extra apps`: the versions locked in `uv.lock`; `--inexact` keeps extra packages such as test tools), otherwise, or with `--pip`, with Python 3.10 or later and pip (`python3`, or the interpreter named by `PYTHON`, creates `.venv` when there is none; `pip install -e '.[apps]'` resolves the version ranges in `pyproject.toml`, not `uv.lock`). Then write the `khai` command into `$XDG_BIN_HOME`, else `~/.local/bin`: it runs `.venv/bin/khai` with `KHAI_ENV_FILE` set to this checkout's `.env` (unless already set), so the CLI finds the gateway from any folder. A `khai` there that the script did not write is left alone; delete the command to uninstall it. |
| `scripts/rerun_gpu_smoke.sh [all\|worker\|gateway\|test]` | Redeploy `khai-worker-<username>.service` on this machine from this checkout's `khai/integrations/compute/scripts/` (`setup_worker.sh`, passwordless sudo), rebuild and recreate the gateway the way `KHAI_DEPLOY_MODE` deploys it (plain Docker preserves its named state volume; configure OpenShell persistence separately), then run `khai smoke-test gpu`. S3 settings come from `KHAI_SMOKE_S3_ENDPOINT`, `_BUCKET`, `_ACCESS_KEY_ID`, `_SECRET_ACCESS_KEY` or are asked for; `KHAI_WORKER_ROOT` (default `$HOME/khai-worker`) and `KHAI_WORKER_HOST` (default `127.0.0.1`) locate the worker. |

The deployment settings (`KHAI_DEPLOY_MODE`, `KHAI_SANDBOX_*`, `KHAI_CONTAINER_*`) configure the deployment scripts. The host gateway ignores them and image-based launchers omit them. `KHAI_WORK_DIR` is both: the scripts mount it and the gateway resolves its built-in khai-cv config against it. S3 settings are not part of `.env`; they are given per command (see below). The scripts read `.env` the way the gateway does: a value may end in a comment (`KEY=value   # comment` is `value`), so quote a value that contains ` #`.

Verified only with stub `docker`, `openshell`, `uv`, `python3`, `curl` and `systemctl` (`khai/tests/apps/test_onboarding.py`): the answers, the written `.env`, the prepared working folder, the policy copy, the `khai` command, the commands the scripts issue and the report of a gateway that does not start; the script that runs the gateway with its log is tested with a stand-in gateway. Onboarding has not been run end to end against real Docker and OpenShell; `scripts/install_cli.sh` has been run in a fresh clone with real uv and with real Python and pip.

### When the gateway does not start

`scripts/sandbox.sh create|start` and `scripts/container.sh run|start`, and so `./onboarding.sh`, wait up to a minute for the gateway to answer. When it exits first (OpenShell puts the sandbox in phase `Error`, Docker stops the container) they stop waiting at once. Either way they print the sandbox's phase and exit code or the container's state, then the end of the gateway's output, and fail:

```text
Sandbox khai-sandbox:
  Phase: Error
  Exit Code: 1
The gateway's last output (/home/you/.khai/working_directory/logs/gateway/20261118T081417Z.log):
  error [invalid_log_setting]: Unknown log level: WARNING
Full log: /home/you/.khai/working_directory/logs/gateway/20261118T081417Z.log
error: the gateway exited before it answered at http://127.0.0.1:8650/v1/user; its state and last output are above
```

For OpenShell and Docker, the gateway's output goes to its console and to `KHAI_WORK_DIR/logs/gateway/<start time>.log` for as long as it runs: one log per start, named by the start time in UTC, kept until you delete it. `scripts/sandbox.sh logs` follows the newest; in Docker, `scripts/container.sh logs` follows the same output. The sandbox or container runs the gateway through `bash -c` with `gateway_script` from `scripts/lib/common.sh`, which passes stop signals on to the gateway and exits with its status.

What a plan does can be followed in that log, one line per fact:

| Line | Says |
| --- | --- |
| `gateway.paths` | Once at start: where the gateway keeps its state. `database` (conversations), `telemetry`, `work_dir`, `logs`, `cv_config`, `cv_database` (`state/loop.sqlite`: plans, proposals, attempts), `plans` (`state/work/<plan>/`: `plan.json` and `delivery/`), `site`, `jobs` (`gears/compute/jobs/<job>/`: `job.json`, `inputs/`, `outputs/`), `runner` (`gears/runner`: the artifact cache, runs, step work), `gear_sessions`, `datasets`, `models`, `compute_journal`. |
| `task.drafted` | Each task an agent drafts (`task_draft`), at INFO: the task as the agent gave it (`task`), as khai completed it (`completed`) and its `digest`. |
| `task.draft_failed`, `plan.propose_failed`, `plan.approve_failed`, `plan.create_failed`, `plan.replan_failed`, `revision.propose_failed` | A refused draft, proposal, approval, plan, replan or revision, at WARNING. Why comes first: `error_code`, `reason`, each of the `issues` and any other `details`. Then the task or change the call was given. |
| `revision.invalid` | A gears draft for a plan's next revision that `revision_validate` found invalid, with its `issues` (WARNING). |
| `plan.approved` | The approved plan as JSON (`plan.created` for a replan): its record without the CV defaults, and where `plan.json` is. |
| `gear.containers_opened` | Each gear image's pinned reference (`nvcr.io/...@sha256:...`) and digest. |
| `step.started`, `step.completed`, `step.failed`, `step.awaiting_decision`, `step.cancelled` | Each step of a gear run (`i1_gap`, `i1_select`...) as it starts and ends, with its gear, plan, run, attempt and, on failure, its error. |
| `job.submitted`, `job.finished` | Each Job: the `khai-op run` command, its image and digest, its folder and its arguments (long values cut, secret-looking text masked; the whole arguments are its `job.json`), then its state (`succeeded`, `failed`, `cancelled`), seconds and GPU seconds and, when it did not succeed, its error. |

OpenShell keeps none of the gateway's output itself: `openshell logs <sandbox name>` shows OpenShell's own records and `openshell sandbox get <sandbox name>` the phase and exit code. Without `KHAI_WORK_DIR` there is no log: in Docker, `docker logs <container name>` still has the output; in OpenShell, `openshell sandbox exec` refuses a sandbox in phase `Error`, so run the gateway again in the sandbox's container, with the settings `sandbox.sh` passes, and read its output in your terminal. From the `khai/` folder:

```sh
container=$(docker ps --filter ancestor=khai-gateway:v1.0 --filter name=khai-sandbox --format '{{.ID}}')
envfile=$(mktemp)   # holds the model key; removed below
bash -c 'source scripts/lib/common.sh; load_settings
         SETTINGS[KHAI_WORKER_LISTENER_ADDRESS]=0.0.0.0; write_gateway_env_file "$1"' _ "$envfile"
docker exec --env-file "$envfile" -w /sandbox "$container" timeout 30 uv run --no-sync khai gateway serve
rm -f "$envfile"
```

That run is outside OpenShell's filesystem and network policy: it shows a settings error, not one the policy causes.

## Working folder

`KHAI_WORK_DIR` is the gateway's folder on this machine (onboarding offers `$HOME/.khai/working_directory`). `scripts/sandbox.sh create` and `scripts/container.sh run` create it, its `data/` and `models/` stores and `logs/gateway/`, owned by your group, group-writable and setgid, and mount it read-write at the same path into the sandbox or container. The gateway runs as the image's user, which `scripts/build_image.sh` builds with your uid, and with your group (OpenShell `run_as_group`, Docker `--group-add`); the gear containers run as your uid and group (`container_user` below), and a GPU worker of this machine as you. So you, the gateway, the worker and the gear containers use the folder as one account: each can read and change what another wrote, whatever its mode (khai writes some files `0600` and SQLite its databases `0644`), and files you copy in need no `chmod`. `scripts/sandbox.sh` and `scripts/container.sh` refuse an image built for another uid, including one built before the uid followed the account (uid 1000): rebuild it with `scripts/build_image.sh`. Files a gateway of another uid wrote keep their owner; take them over with `sudo chown -R "$(id -u):$(id -g)" <KHAI_WORK_DIR>`, and change `container_user` in an existing `site.json` yourself. The path must be absolute and must not hold this checkout, and may not contain a comma, colon, quote or backslash (the mount settings are lists).

Checked on OpenShell 0.1.6 (Docker driver, Linux) with an image built for uid 1001: the gateway ran as uid 1001 and, inside the sandbox, read and opened for writing every file of a dataset and a model copied in with `cp -a` (13,751 files `0644`, one `0600`), created and removed a file in each of their 12,922 folders and edited a `0644` file in place; the account read and appended to the `0600` record the gateway wrote with `atomic_json`, and owns the gateway's `state/loop.sqlite` and log. The state volume handover of `scripts/container.sh run` was run on a throwaway volume; the plain Docker gateway was not run with this change.

The khai-cv config is built in: [`khai/apps/config/khai-cv.json`](khai/apps/config/khai-cv.json) names the gear images, pinned by digest, and which operation runs in which, so a new image is a commit and a gateway image rebuild. Its paths are relative to the working folder:

| Path | Holds |
| --- | --- |
| `site.json` | The site: the `data/` and `models/` stores and this machine's gear values (`data_gear`); the model sources' keys are in `.env`, not here ([Model sources](#model-sources)). Written when missing, never overwritten. It names no models and no CV methods: the model catalog is khai's built-in model configurations (`khai/core/cv/config/models`, today `siglip2-pas` for `embedding.retrieval.v1`), one binding per model, the CV defaults are khai's (`khai/core/cv/defaults.py`) and a plan's request chooses its methods (`methods`); a site file that still lists `bindings` or has `cv_defaults` is refused. |
| `data/`, `models/` | The stores; the gear containers mount them read-only. |
| `state/` | The khai-cv loop database and its workspace. |
| `gears/` | The gear sessions: Job folders and journals (`gears/compute`), the runner workspace and its checkpoint store (`gears/runner`). |
| `logs/gateway/` | The OpenShell or Docker gateway's output, one log per start named by its start time in UTC ([When the gateway does not start](#when-the-gateway-does-not-start)). |

`site.json`'s optional `data_gear` section holds what differs per machine: `gpus` (how many GPUs the Jobs may use) and, under `execution`, `worker_id`, `container_user` (onboarding writes `<your uid>:<your group>`: the gateway's user, so the containers can write the Job folders the gateway creates and the gateway and you can change what they write), `shm_size` (the built-in config says `8g`), `transfers_url` (only for a worker that shares no folder with the gateway) and `min_free_gb`. The images and their routing cannot be changed there.

A GPU worker's working directory is its `KHAI_TARGET_ROOT` (for example `~/khai-worker`), which only the worker knows. Its containers may mount only inside its `data/` folder, which is also where its transfers keep their files; its environment, state and `worker.json` beside it stay out of reach. When the worker runs on the gateway's machine (onboarding installs it on request), the gateway's working folder is that `data/` folder, so they share files directly; the sandboxed gateway never reaches the worker's code, which runs on this machine with access to Docker.

Without `KHAI_WORK_DIR` the gateway has no khai-cv tools, gear sessions or GPU smoke test; chat with the khai-cv tools also needs `KHAI_LLM_MODEL`. `KHAI_CV_CONFIG` is retired: the gateway refuses to start with it set (`retired_setting`). To move a deployment that used it, set `KHAI_WORK_DIR` to the folder its config was in, and move the config's `gpus`, `worker_id`, `container_user`, `shm_size`, `transfers_url` and `min_free_gb` into that folder's `site.json` (`data_gear`); the built-in config replaces the rest. To share it with a worker on this machine, the folder must lie inside that worker's `<KHAI_TARGET_ROOT>/data`.

### Model sources

When a plan's gear stage starts, the harness downloads the teacher's files into the `models/` store: the built-in PAS model's weights from Hugging Face (`hf://google/siglip2-…`, public repositories) and its starting checkpoint, Google's `model.safetensors` from the same Hugging Face repository (`hf://google/siglip2-so400m-patch16-256@main`). The gateway reads the keys from `NGC_API_KEY` and `HF_TOKEN` in its `.env`; `site.json` holds neither. Onboarding asks for both, and both are optional:

- `NGC_API_KEY`: the NGC API answers 401 without a key, public models included, so every `ngc://` download needs one. Without it the download fails before any request is made.
- `HF_TOKEN`: public repositories download without one. Without it the Hub refuses a gated or private repository (and answers a repository that does not exist the same way).

Either way the plan's gear session fails with `source_key_missing` and a message that names the variable, for example `Downloading ngc://nvidia/tao/siglip_v2:trainable_v2.0 needs an NGC API key, and NGC_API_KEY is not set: set it in the gateway's .env and recreate the gateway`. A key the source refuses is `source_auth`. To add a key later, run `scripts/configure_env.sh openshell|docker` again (Enter keeps every other value) or edit `.env`, then recreate the gateway: `scripts/sandbox.sh create` (which replaces the sandbox and its database) or `scripts/container.sh run` (which keeps the state volume). A `site.json` from an earlier onboarding names `NGC_API_KEY` under `stores.sources.ngc.api_key_env`: that entry is no longer read and may stay. One that names another variable there or under `stores.sources.hf.token_env` is refused (`invalid_config`): put the key in `NGC_API_KEY` or `HF_TOKEN` and remove the entry. Under OpenShell the keys reach the sandbox as `--env` settings, so code in the sandbox can read them.

## Development

Optional context summarization using rough token estimation is described in
[context compaction](docs/apps/context-compaction.md).

Python >=3.10; setuptools packaging matches the existing CV packages. From the `khai/` folder:

```sh
python -m venv .venv
# Activate .venv using your shell (Windows: .venv\Scripts; Linux: .venv/bin).
python -m pip install -e '.[apps,test]'   # or: uv sync (the dev group), or: make install
python -m pytest tests/apps
git diff --check
```

Editable install needs the configured package index for build dependencies. Tests run on loopback only and do not require GPU or external network access. Passing them proves the session and chat behavior against a scripted model and a local fake endpoint, not a real model, GPU execution or planning. Build artifacts with `python -m pip wheel --no-deps .` when packaging changes.

The four packages (khai.core, khai.harness, khai.integrations, khai.apps) are one source tree and install together as one `khai` distribution; extras select the optional dependencies.

## Sessions and chat quick start

Requires the `apps` extra (already in the development install above). From the `khai/` folder:

```sh
cp .env.example .env     # fill in model/key and manual limits when metadata lacks them; .env is git-ignored
khai gateway serve &     # 127.0.0.1:8650, database ~/.khai/khai.db, reads ./.env (client commands read only KHAI_GATEWAY_HOST/PORT from it)
khai session new         # prints the session ID, then opens an interactive chat (/help, /history; /exit or Ctrl-D leaves)
khai session list
khai session resume <id-or-prefix>   # shows history, then continues the chat
khai session new --no-chat           # create only
```

The chat model also verifies the Astra gap analysis' failures, unless onboarding set the gap analysis a VLM endpoint of its own; a plan can ask either: see [Gap analysis VLM](#gap-analysis-vlm).

The model key is read from `KHAI_LLM_API_KEY` (or the variable named by `KHAI_LLM_API_KEY_ENV`); `OPENAI_API_KEY` is no longer read, and `gateway serve` warns when only that one is set. Without `KHAI_LLM_MODEL` the gateway still manages sessions, and chat reports `chat_not_configured`. The CLI chats over server-sent events (`POST /v1/sessions/{id}/chat/stream`); `POST /v1/sessions/{id}/chat` is the plain REST equivalent. Every turn is saved to the session's SQLite records. Required with `KHAI_LLM_MODEL`: `KHAI_LLM_BASE_URL` (Intake's base prompt is in its code, `INTAKE_BASE_PROMPT` in `harness/agents/intake.py`; `KHAI_CHAT_SYSTEM_PROMPT` is retired); token limits can be supplied manually or discovered at startup as described below. The gateway agent is Intake, fixed in its code (`INTAKE_AGENT`; `KHAI_GATEWAY_AGENT_NAME` and `KHAI_GATEWAY_AGENT_VERSION` are retired). Other settings: `KHAI_DATABASE_PATH`, `KHAI_WORKSPACE_ID`, `KHAI_GATEWAY_HOST` (loopback only), `KHAI_GATEWAY_PORT`, `KHAI_ENV_FILE`, `KHAI_CHAT_WATCH_SECONDS` (how often the open chat shows plan updates and refreshes the live status of the session's running plans, kept above the prompt on a terminal, default 3; 0 turns both off; read by the CLI from the shell environment, not from `.env`), and the `KHAI_LLM_*`, `KHAI_VLM_*` and `KHAI_CHAT_*` variables listed in `.env.example`. There is no authentication and one placeholder user (`dummy-user`); see the REST API and limitations in the [component map](docs/apps/components.md).

## Gap analysis VLM

The Astra gap analysis (`gap_analysis.astra_attribute`) asks a VLM to verify the failures it finds: an
OpenAI-compatible endpoint that answers the Responses API (`<base URL>/responses`) with images. The
gateway knows up to two such endpoints, each with its own key, and a plan's gap analysis asks one of
them:

| Endpoint | Settings in `.env` | Asked |
| --- | --- | --- |
| The gap analysis' own VLM (optional; onboarding asks) | `KHAI_VLM_BASE_URL`, `KHAI_VLM_MODEL`, `KHAI_VLM_API_KEY` (may be empty), `KHAI_VLM_ALLOW_HTTP` | by default, when set |
| The chat model's | `KHAI_LLM_BASE_URL`, `KHAI_LLM_MODEL`, `KHAI_LLM_API_KEY` | by default without the first; a plan can always choose it |

Onboarding asks for the gap analysis' own endpoint after the chat model: its base URL (empty: none,
the gap analysis asks the chat model's endpoint; when one is set, `none` removes it), for a plain
`http://` URL a yes to send the images and the key unencrypted (it sets `KHAI_VLM_ALLOW_HTTP=true`), the
model there, and whether the endpoint needs a key. One that needs none, such as a vLLM server started
without `--api-key`, keeps `KHAI_VLM_API_KEY` empty and is asked without an `Authorization` header. The
settings take effect when the gateway is recreated; they need `KHAI_LLM_MODEL` (plans are made in the
chat), the URL and the model go together, and a plain `http://` URL without
`KHAI_VLM_ALLOW_HTTP=true` stops the gateway at startup.

The plan proposal names the VLM its gap analysis asks: the model, its endpoint and whose choice it is
(`summary.methods.gap_analysis.vlm`: `{model, base_url, source}`; `gateway` for the default above,
`request` for yours). In the chat you can keep it, or ask Intake for another model, another endpoint or
both: they go in the request as
`methods: {gap_analysis: {name: astra_attribute, params: {base_url: <url>, model: <model id>}}}` and the
plan is proposed again.

- **The key follows the endpoint.** The planner fills the method's `api_key_env` with the key variable
  of the endpoint `base_url` names (`KHAI_VLM_API_KEY` or `KHAI_LLM_API_KEY`), and an endpoint named
  without a model asks that endpoint's own (`KHAI_VLM_MODEL` or `KHAI_LLM_MODEL`); a model named without
  an endpoint is asked at the default one. A request whose `api_key_env` names another endpoint's key
  is refused (`invalid_task`). Keys never pass through the chat: Intake leaves out a key you type and
  tells you to run onboarding again.
- **Any other endpoint is refused** before anything is sent to it: the VLM check fails with an unknown
  inference endpoint, and the CV agent lists the gateway's endpoints (each with its model) and asks you
  to choose one of them, or to run onboarding again to set the new one and its key.
- **The check.** Before the plan is proposed, the gateway checks the model you chose at its endpoint,
  with that endpoint's key (none for an empty `KHAI_VLM_API_KEY`): the endpoint's model list
  (`GET <base URL>/models`) has it, and it answers one small request shaped like the gap analysis' own
  (a text and a 32x32 image to `<base URL>/responses`, at most 16 output tokens). A model the endpoint
  does not list (the CV agent is told the close matches), a request the model refuses or a key the
  endpoint refuses stops the proposal with the reason; a model that passed at an endpoint is not checked
  there again for 10 minutes. The default VLM, which you did not choose, is not checked.

A plan's `status` names the VLM model and endpoint too, and its record (`plan.json`) keeps the method's
complete params (model, base URL and key variable, never a key) and both gateway endpoints. Its Jobs get
the key of the endpoint they ask from the gateway when they start on the worker, through the worker
channel and only into that Job's environment; for an endpoint whose key is empty they get none. The
gateway sends each key only to its own base URL: a Job that would send one elsewhere is refused before
it is submitted (`credential_endpoint_mismatch`). Limitation: until the data-services image is rebuilt
with the updated Astra client, the pinned image's client still requires a key, so its analysis of an
endpoint whose key is empty stops at the first VLM call (`KHAI_VLM_API_KEY is not set`), and it sends
its images without the `detail` field the API reference requires, which some servers refuse with HTTP
400 (a vLLM build does).

Under OpenShell the gateway checks the VLM from inside the sandbox, so the policy must allow the gap
analysis' own endpoint: uncomment the `vlm_endpoint` rule in
[khai/deploy/openshell/policy.yaml](khai/deploy/openshell/policy.yaml) and set its `host` and `port` (a
private address also needs its `/32` in `allowed_ips`); network rules change live
(`openshell policy set`). The gap analysis itself runs on the worker, which needs no rule.

The model must accept images through the Responses API: `azure/openai/gpt-6-astra` on
`https://inference-api.nvidia.com/v1` does, and not every model an endpoint lists does. The check above
catches a model you choose, and for the default VLM Astra's first call runs alone, so a model that
refuses it stops the analysis before the others. A reasoning model spends the method's
`max_output_tokens` (1024) on its reasoning too, and an answer cut short counts as undecided: raise it
with the model (`params: {model: ..., max_output_tokens: ...}`).

Astra is a gap analysis for person attribute search (PAS) data: its queries ask for attributes, and its images have them. It is the siglip2-pas model's own gap analysis: its catalog entry (`khai/core/cv/config/models/siglip2_pas/catalog.yaml`) declares `methods: {gap_analysis: astra_attribute}`, so a plan on that teacher uses it without being asked (a request's `methods` can still choose another). What it reads:

- `trace_depth` (5, `default_config.py`) makes `predict` save each query's ranking (`top_ids`, `gt_ids`).
- The dataset's PAS vocabulary: a `vocab/` folder beside the dataset's `proxy/` (`attribute_vocab.json`, `accessory_vocab.json`, from the PAS export's `meta/`), which the plan passes as `gap_options.vocab_dir`. A dataset without it stops at staging: prepare it with the dataset.
- The round's `analyze` Job then runs Astra in the data-services image on the saved measurements and shows the proxy images, staged with it, to the VLM. Its failures (`attribute.violation`) are routed to mining like the task's own kinds.

## Model token limits

`KHAI_LLM_MAX_CONTEXT_TOKENS` and `KHAI_LLM_MAX_OUTPUT_TOKENS` are the ceilings of every model
request. `.env.example` sets them to 128000 and 1024, and onboarding writes them into `.env` (a
value already in `.env` is kept). At every startup the gateway asks the endpoint for the model's
limits and uses, for each, the smaller of the configured and the reported value; a limit the
endpoint does not report stays as configured. Raise a value to use more of a larger model.
Comment one out to require the endpoint's value: startup then stops if the endpoint does not
report it (rerunning onboarding writes the template's value back). An explicit blank, zero,
negative or non-integer value is an error.

Discovery reads `GET <KHAI_LLM_BASE_URL>/models`, matches the exact `KHAI_LLM_MODEL` ID,
and uses the configured API-key variable, timeout, response-size bound and HTTP opt-in.
It needs credentials at startup. Supported metadata inside the matching `data` entry:

| Catalog format | Context limit | Output limit |
| --- | --- | --- |
| vLLM / NVIDIA NIM | `max_model_len` | Usually absent; the configured cap applies |
| OpenRouter | `context_length` or `top_provider.context_length` (smallest reported bound) | `top_provider.max_completion_tokens` |
| Standard OpenAI-compatible `/models` | Not reported | Not reported |

When discovery fails (no API key at startup, an unknown model, invalid metadata, an
authentication or transport failure) and both limits are configured, startup continues with them
and logs a warning; when a limit is not configured, the failure stops startup with a typed error
that names it. There is no fallback model, completion probe or inferred output limit. The reserve
remains `KHAI_LLM_CONTEXT_RESERVE_TOKENS=4096` unless explicitly changed; output plus reserve
must be smaller than context. [Context compaction](docs/apps/context-compaction.md) also checks
its summary output cap against the effective model output cap.

For an endpoint without limit metadata, such as inference-api.nvidia.com, the configured values
are used as they are: check them against the model's deployment configuration.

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
- Worker side: a person prepares each worker machine by cloning the tao-khai repository onto it and running, from inside that checkout, `bash khai/integrations/compute/scripts/setup_worker.sh` with `KHAI_TARGET_ROOT`, `KHAI_HOST` and `KHAI_HOST_PORT` exported. The script installs the worker service on that machine from the checkout; this application does not provision workers remotely. **`KHAI_HOST` and `KHAI_HOST_PORT` on the worker must equal the address this application is reachable at and `KHAI_WORKER_LISTENER_PORT`.** This is the most common misconfiguration and nothing validates it at install time: a mismatched worker installs successfully and then reconnects in a loop without registering. A worker on the same machine as the gateway shares its `<KHAI_TARGET_ROOT>/data` folder as the gateway's [working folder](#working-folder); onboarding sets that up. See `.env.example` for the commands and the khai.integrations documentation for the installer's prerequisites.
- Registering a worker does not start any work. Gear sessions and the GPU smoke test below, run on request, send execution requests to a registered worker.
- The listener needs `websockets`, so `pyproject.toml` now requires `khai[compute]` (in the `apps` extra) and `uv.lock` carries it. Verified by building a fresh environment with `uv sync --locked --no-dev --extra apps` and starting `khai gateway serve` in it. In an environment that predates this change, reinstall or set `KHAI_WORKER_LISTENER_ENABLED=false`; otherwise startup fails with `missing_compute_dependency`.
- Deployment: under OpenShell, `scripts/sandbox.sh` forwards `KHAI_WORKER_LISTENER_ADDRESS:KHAI_WORKER_LISTENER_PORT` (default `0.0.0.0:2333`) into the sandbox, so workers on this machine dial `127.0.0.1:2333` and workers on other machines dial `<this host's address>:2333`; the gateway forward stays on loopback. With Docker, `scripts/container.sh` uses the host network, so the listener binds that address on this machine directly. Open enrollment has no worker authentication, so restrict the port to trusted networks with a firewall.
- The gateway installs no GPU operation code or dependencies: GPU operations run in the worker image and the host reads only the shared contracts in `khai.core`.

## Gear-session Jobs on a worker

Every gear-session Job runs in a compute Project on a registered worker, through ComputeController;
the harness never starts a process for a Job. The built-in khai-cv config's `data_gear.execution`
names the images and which one each operation uses (khai.harness `cv/loop/session.py`). The working
folder's `site.json` (`data_gear.execution`, see [Working folder](#working-folder)) may also name
the worker (`worker_id`; default: the first to register; set it once you have more than one worker),
the operation containers' `container_user` (`user[:group]`, able to write the Job folders), `shm_size`,
`transfers_url` (below) and `min_free_gb`, the free space the worker's disk needs (default 200). The
gateway runs the gear sessions' Jobs through its worker listener when `KHAI_WORK_DIR` is set
(khai.harness `cv/gear_session.py`, `GearSite`):

- Each time a gear session starts or resumes its plan Project on the worker (its start, a gateway
  restart, an answered decision, a resumed plan), the gateway runs the worker's preflight check
  (`GearSite.preflight`). Every check runs again each time: the worker machine can change, so
  nothing an earlier check found is kept.
  - **Registry login**, for each image the worker does not hold yet (an image it holds, by its pinned
    digest, needs no pull and no login): the worker's Docker can pull it with the registry login of
    the account the worker runs as (`worker.check_readiness` asks the image's registry for its
    manifest, reading the login file again, without pulling). Log in on the worker yourself, as that
    account, for example `docker login nvcr.io` with the user `$oauthtoken` and your NGC API key as
    the password: KHAI never logs in for you.
  - **GPU access**: the NVIDIA driver and the GPUs, and the NVIDIA Container Toolkit with Docker's
    nvidia runtime, so the containers get every GPU.
  - **Disk space**: at least `min_free_gb` GB (10^9 bytes) free on the disk of the worker's root folder
    (the file system of its state directory).
  - **Files**: once the checks above pass, how the worker gets the gear's files (the mount check, else
    the transfers check, both below).

  A failed check fails the plan (status `failed`, code `worker_preflight_failed`) before any container
  opens, without a plan supervisor's decision, and the plan's containers are stopped. The user gets the
  raw report (each failed check with its reason, what passed and what was not checked) as a plan update,
  and Intake explains it. Intake's later turns keep only its explanation, not the raw report. Once the
  worker is fixed, ask Intake to resume the plan (`plan-resume`): the same plan (the proposal you
  approved) continues where it stopped. Its failed gear stage runs again from its gear session's saved
  state (its model files, its staged data, its run), the worker checked again first; the time it spent
  failed does not count against its wall-clock budget. A worker that still fails fails it again, and
  it can be resumed again. A run that a gateway restart interrupted inside a step still needs that
  step retried first, as before.
- A gear session starts by opening one container of each configured image: one Project (a long-lived
  container of one pinned image, started with `khai-op idle`) per plan Project and image, all prepared
  at once and awaited until ready; the worker pulls the images it lacks. Each step then runs as a
  `docker exec` in the container of its operation's image. The containers are closed when the gear
  stage ends and cancelled when the plan is stopped. A worker keeps at most `KHAI_MAX_ACTIVE_PROJECTS`
  containers open at once, every plan's and test's together (100 unless set when it is installed);
  past that, a session fails with `worker_project_capacity`.
- On a worker that shares the gateway's folders (mounts mode), every container mounts the same folders:
  `<data_gear.root>/compute/jobs` read-write at `/khai/jobs` and the site's data and models stores
  read-only at `/khai/data` and `/khai/models` (and research pack folders); inputs are hard-linked into
  the Job's folder and outputs are read where the Job wrote them. The worker lets its containers mount
  only inside `<KHAI_TARGET_ROOT>/data` (its `allowed_mount_roots`), so those folders must be there.
- Before it opens the containers, the gateway checks that the worker sees those folders as it does
  (the mount check): it writes a new random token into a hidden `.khai-mount-check` file in each folder
  and sends the worker only the paths (`worker.check_mounts`); the worker checks each path with its
  launch policy, the check that admits Projects, and returns what it reads there. Every folder must be
  writable by the gateway for this. When every token matches, the containers mount the folders as they
  are. Otherwise, with `transfers_url` set (an object URL prefix such as `s3://<bucket>/<prefix>/`, on an
  endpoint added with `khai storage endpoint add`, `--default` for `s3://` URLs), the gateway checks
  that the worker can move objects there (the transfers check: a transfers-only Job downloads a probe
  object the gateway uploaded; the object stays under `<transfers_url>khai-probe/`, a copy in the
  worker's data directory, and a missing bucket is created).
- A worker that passes the transfers check instead, such as one on another machine, gets the gear's
  files through S3 (transfers mode). Its containers mount only the worker's data directory, at
  `/khai/data`, where the worker saves each object at its key: `<transfers_url><path>` is
  `/khai/data/<key of transfers_url><path>` in the containers. Before each Job:
  - the gateway uploads the files the Job reads that the bucket lacks: its inputs by SHA-256 under
    `inputs/`; each store or pack folder its request names under `trees/<digest>/`, by content, so the
    Job sees exactly the files the folder has now; a single store file under `data/` or `models/`;
  - transfers-only Jobs in the Job's container download those the worker lacks, at most 256 per Job;
    a batch the worker cannot download is uploaded again and tried once more;
  - `<data_gear.root>/compute/objects.json` records the files' SHA-256 and what the bucket and each
    worker instance hold, so a file moves again only once it changed or the worker restarted.

  The Job downloads its `job.json` (`jobs/<job id>/`) before it runs. Once `khai-op` succeeded, the
  same container packs the outputs folder into one gzip'd tar cut into parts of at most 1 GiB, which
  the worker uploads (`jobs/<job id>/archive/`): a few objects however many files the outputs hold. The
  gateway downloads the parts, checks each against what the worker reported uploading, and extracts
  them. A failed op's `result.json` (its own error) comes back through one more transfers-only Job.
  The gear images need `bash`, `tar`, `gzip` and GNU `split`.
- A worker that gets the files neither way is refused: the session fails with `worker_files_unshared`
  and a reason per folder (not shared, outside the worker's allowed mount roots, missing or unreadable
  on the worker, or unwritable by the gateway) and the transfers check's outcome, for example "Worker
  gpu-2 does not share the gear's folders with the gateway (...); it cannot move objects at
  s3://bucket/khai/ (storage_endpoint_unknown)".
- One check runs at a time. The preflight check finds again how a worker gets the files each time a
  gear session starts or resumes; the Jobs in between use what it found, until the worker restarts (it
  then registers with a new `instance_id` and is checked again). Over S3 that means a transfers check
  (one probe container) at each start and resume, an answered decision included.
- Limits of transfers mode:
  - A dataset crosses the bucket more than once: to the worker for its snapshot, back to the gateway in
    the snapshot's archive, then to the worker as Job inputs, once per worker instance. A changed folder
    moves whole again, as a new tree.
  - An archive takes its size in disk on the worker and on the gateway while it moves.
  - Nothing is deleted from the bucket (use a lifecycle rule) or the worker's data directory.
  - Every container mounts the worker's data directory read-write, so a Job could change files later
    Jobs read; mounts mode mounts the stores read-only.
  - The gateway keeps S3 endpoints in memory only: add the endpoint again after each gateway start.

See [components](docs/harness/components.md) and the khai.integrations
[worker commands](docs/integrations/README.md#how-a-worker-shares-files-with-the-host).

### Gear-session Jobs under OpenShell

Mounts mode needs the gateway and the worker to see the same folders, and an OpenShell sandbox has its
own filesystem. Onboarding sets up steps 1 to 3 for the [working folder](#working-folder): it asks before
step 1, and `scripts/sandbox.sh create` does steps 2 and 3. The manual steps below were verified on
OpenShell 0.1.6 (Docker driver) with the worker running natively on the same machine and a PAS plan run
from the sandboxed gateway; the onboarding path has been tested only with stub commands.

1. Let the OpenShell gateway bind host folders into sandboxes. In `~/.config/openshell/gateway.toml`
   (and `OPENSHELL_GATEWAY_CONFIG=<that file>` in `~/.config/openshell/gateway.env`, then
   `systemctl --user restart openshell-gateway`; onboarding writes exactly this when no config exists):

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
2. `scripts/sandbox.sh create` mounts `KHAI_WORK_DIR` read-write at its own path; it holds the site, its
   stores and the gear sessions' folder. List any other folder a gear container mounts, such as a
   research pack folder, in `KHAI_SANDBOX_MOUNTS` (comma-separated absolute paths, `:ro` for read-only;
   mounted at their own paths). Mount pack folders read-write: the gateway writes the mount check's
   file into each folder a gear container mounts. Keep every folder inside the worker's
   `<KHAI_TARGET_ROOT>/data`, the only folder it lets containers mount.
3. The sandbox gets a copy of `KHAI_SANDBOX_POLICY_FILE` that adds the working folder to
   `filesystem_policy.read_write` and sets `process.run_as_group` to your group, so the gateway can
   write it. Allow any `KHAI_SANDBOX_MOUNTS` folder in the policy file yourself
   (`filesystem_policy.read_write` or `read_only`).
4. Model downloads: `NGC_API_KEY` / `HF_TOKEN` in `.env` ([Model sources](#model-sources)); the policy's `model_sources` rule allows the
   NGC and Hugging Face hosts. `scripts/sandbox.sh` passes them with `--env`, so code in the sandbox can
   read them; moving them to an OpenShell provider is not done yet.

## GPU smoke test

A check of the gear sessions' path to a worker on real hardware, run on request through the gateway with
the gear sessions' own code (khai.harness `GearSite`), the built-in khai-cv config's `data_gear.execution`
and the working folder's site stores (`KHAI_WORK_DIR`; without it the test is refused with
`gpu_smoke_needs_gear_site`):

```sh
khai smoke-test gpu [--model-uri ngc://<org>/[<team>/]<model>:<version>] \
  [--worker <worker id>] [--wait-seconds 60] \
  [--s3-endpoint https://s3.example.com --s3-bucket my-bucket \
   --s3-access-key-id <id> --s3-secret-access-key <secret> [--s3-region ...] [--s3-addressing-style ...]]
```

The CLI sends `POST /v1/smoke-tests/gpu` and prints each step as the gateway streams it. The gateway:

1. Waits up to `--wait-seconds` (default 60, at most 3600) for the worker named by `--worker` to be registered, or for any worker without it (the first registered one is used).
2. Downloads the model release `--model-uri` names into the site's models store, with the gateway's `NGC_API_KEY` ([Model sources](#model-sources)). The default, `ngc://nvidia/tao/pretrained_classification:mobilenet_v2`, is one public 5 MB file.
3. Checks how the worker gets the gear's files, as a gear session does (see [gear-session Jobs](#gear-session-jobs-on-a-worker)): the mount check, and on a worker that shares none of the folders the transfers check of `transfers_url`. It reports the mode, or each folder that is not shared.
4. Opens a container of every gear image on that worker, as a gear session does; the worker pulls the images it lacks, which can take many minutes the first time.
5. With `--s3-*`, checks the worker's transfers: the gateway uploads a probe object under `<endpoint>/<bucket>/khai-gpu-smoke/<run>/` with its own credentials, and a transfers-only Job in one of the containers downloads it with a presigned URL the gateway signs. The command first adds (or replaces) that endpoint's credentials in the gateway's endpoint map, so a `transfers_url` on that endpoint in its path-style form (`<endpoint>/<bucket>/<prefix>/`) needs no other endpoint.
6. Runs `sha256sum` in each container on the downloaded file where the models store is mounted (`/khai/models/...`), or in transfers mode once the worker downloaded it (`/khai/data/<key of transfers_url>models/...`), and compares the result with the gateway's SHA-256.
7. Writes six tiny PNG images into the data store (`<data store>/gpu-smoke/<run>/images/`) and has `khai-op` probe them as one gear Job of the image that runs `probe`, through the gear sessions' own Job client: its request, inputs and outputs move as a gear session's do (in transfers mode the folder goes to the worker as its content tree and `khai-op`'s outputs come back packed). The test checks that the probe found the six images.
8. Renders a 1536x1024 Mandelbrot PNG with PyTorch on CUDA in the container of the image that trains (`operation_images.train`, else the default image) into the Job folders (`/khai/jobs/gpu-smoke/<run>/fractal.png`), and reads it there on the gateway (`<data_gear.root>/compute/jobs/gpu-smoke/<run>/fractal.png`). In transfers mode the worker uploads it to `<transfers_url>jobs/gpu-smoke/<run>/fractal.png` after the Job and the gateway downloads it.
9. Closes the containers, or cancels them if any step failed or the run was cancelled. The probe Job runs in its own plan Project, one more container than the gear has images.

The command prints `passed: ...` and exits 0, or prints `error [<code>]: ...` and exits 1. Ctrl-C closes the stream, and the gateway then cancels the run and its containers (exit 130). The gateway logs every step with the prefix `GPU smoke test <run>:`. Nothing is retried.

- One test runs at a time; another request gets 409 `smoke_test_in_progress`. Without the worker listener the route answers 409 `worker_listener_disabled`.
- `KHAI_GPU_SMOKE_DIR` (gateway setting) is where the gateway keeps the test's Job and Project journals; default `~/.khai/gpu-smoke`, and `/var/lib/khai/gpu-smoke` in the image.
- The stream sends a `: keepalive` comment every 15 s, so a long image pull does not trip the CLI's read timeout.
- `KHAI_GPU_SMOKE_TEST` and `KHAI_GPU_SMOKE_WORKER_DATA_ROOT` are gone; the gateway refuses to start with them set (`retired_setting`).

Limits:
- **The secret stays on the gateway.** The S3 access key and secret travel in the request to the gateway (loopback) and stay in its memory; the worker only gets a presigned URL for the probe object, over the plaintext worker channel. The secret is visible in the CLI's shell history and process list, so prefer a key limited to the test bucket.
- **Host and workers upgrade together.** Worker messages are at schema version 5 (a Job's credentials); a worker running an earlier version rejects every request.
- **Files stay.** Each run leaves its PNG in the Job folders, the model in the models store, a `.khai-mount-check` file in each gear folder and its probe object under `khai-gpu-smoke/` in the bucket (in transfers mode also the model and the PNG under `transfers_url` and in the worker's data directory); nothing deletes them.

### GPU smoke test in an OpenShell sandbox

1. Install OpenShell: `./onboarding.sh` offers it, or run `scripts/install_openshell.sh`. It pins the release and the SHA-256 of its installer, checks Docker, and on Linux pins the Docker compute driver in `~/.config/openshell/gateway.env`. The OpenShell gateway runs as a systemd **user** service: if your user manager started before your account joined the `docker` group (likely with lingering enabled), the service cannot reach Docker and the script tells you to run `sudo systemctl restart user@$(id -u).service`. `openshell status` must report `Connected`.
2. Set up the sandbox for [gear-session Jobs under OpenShell](#gear-session-jobs-under-openshell) (onboarding does it): the working folder mounted read-write at its own path, `NGC_API_KEY` in `.env`.
3. With `--s3-*`, the gateway uploads the probe object from the sandbox, so the sandbox policy must allow that endpoint: uncomment the `s3_endpoint` rule in `deploy/openshell/policy.yaml` (or your `KHAI_SANDBOX_POLICY_FILE`), set `host`, `port` and `allowed_ips`, and apply it to the running sandbox with `openshell policy set --policy <file> <sandbox name>`. OpenShell refuses private (RFC 1918) addresses unless `allowed_ips` covers them.
4. Stop any gateway running natively (it would hold the worker listener port), then run `./onboarding.sh` and choose OpenShell, or `scripts/sandbox.sh create` with an existing `.env`. Workers on this machine keep `KHAI_HOST=127.0.0.1`, `KHAI_HOST_PORT=2333`.
5. Run `khai smoke-test gpu` on this machine.

Observing it:
- The CLI prints every step. `openshell sandbox connect <sandbox name>` also attaches to the gateway's console; detach with Ctrl-P Ctrl-Q. The gateway's output is also in its log, `KHAI_WORK_DIR/logs/gateway/`, which `scripts/sandbox.sh logs` follows. `openshell logs <sandbox name>` shows only OpenShell's own records, including the allowed requests, not the gateway's output.
- The rendered image is in the gear's Job folders, a host folder the sandbox mounts at the same path.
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
needed by the retrieval tests. It does not load/download an embedding model. The default
Docker image installs the locked `apps` and `rag-local` extras and downloads a pinned Hugging
Face embedding checkpoint at build time. The model loads offline; document retrieval remains
opt-in through `KHAI_RAG_ENABLED` and explicitly published collections. Use
`scripts/build_image.sh --without-rag` for the smaller image without local RAG.

GPU-operation packages are not host dependencies. The focused RAG tests inject embeddings;
they do not establish real model quality or GPU coverage. For the image with a bundled CPU
embedding model and a persistent knowledge database, see [RAG container setup](docs/apps/knowledge-container.md).

## CI

Run the same checks locally from `khai/`: `uv sync --locked`, then `uv run --locked pytest` over every suite (or `make test`). GPU qualification requires configured workers.

The execution-worker unit tests use a private directory in `/dev/shm` for each test's SQLite databases when space is available. To keep those files for inspection, pass `--basetemp` with a new, dedicated directory. Pytest clears that directory at the start of the run.

MR titles: `[KHAI-<id>][<type>] <title>` with an actual issue ID.

## Implementation guidance

See [khai/AGENTS.md](khai/AGENTS.md), the [component map](docs/apps/components.md), and [implementation considerations](docs/apps/decisions.md).

## Telemetry

Telemetry is persisted continuously in a separate SQLite database and retained until explicit
deletion. Use `khai telemetry status` to inspect collection health and `khai telemetry export`
to export by date, timezone or execution ID. Add `--format report --output NEW_DIRECTORY`
to save a complete JSON record and an offline HTML report together; JSONL, CSV, JSON and HTML
file exports are also supported. See [telemetry](docs/apps/telemetry.md)
for configuration, coverage, deletion and measurement limits.
