# KHAI

## Introduction

KHAI is an agentic system that turns your request for a computer-vision model into a result. You
describe what you need in a chat through the `khai` CLI: the data, the accuracy KPI and how many loops
to run. KHAI's agents make the request clear, propose a plan and, once you approve it, run it as GPU
Jobs on a worker machine: the **Data Gear** improves a teacher model on your data with the DEFT loop,
and the **Model Gear** makes the result deployable. Today the built-in model is `siglip2-pas`, SigLIP 2
image/text encoders for person attribute search (PAS), for the task `embedding.retrieval.v1`.

This page gets KHAI running. The current limitations are listed in the
[changelog](CHANGELOG.md#known-limitations).

## Documentation

| Document | What it covers |
| --- | --- |
| [Architecture](Architecture.md) | Who takes part, how a plan runs, the kinds of plans, asking about past plans, and the working folder |
| [Code execution](docs/harness/code-execution.md) | How skills, tools and OpenShell workers run scripts, optimize models and train under approved plans |
| [OpenShell](OpenShell.md) | The OpenShell sandbox: its network egress allowlist, forwarded ports and mounted folders |
| [Knowledge](Knowledge.md) | Reference: the dataset layout, development, sessions and chat, inference endpoints, token limits, storage, workers, how steps run on a worker, the GPU smoke test, document knowledge, CI and telemetry |
| [Changelog](CHANGELOG.md) | What each release contains, and its known limitations |
| [docs/](docs/) | Design and component docs, one folder per package; the rules for changing the code are in [khai/AGENTS.md](khai/AGENTS.md) |

## Docker images

| Image | Where it comes from | What runs in it |
| --- | --- | --- |
| `khai-gateway:v1.0` | Built on the gateway machine by `khai/scripts/build_image.sh` from `khai/Dockerfile` | `khai gateway serve`, in the OpenShell sandbox or a plain Docker container. Its user, `sandbox`, gets the uid of the account that builds it. It bundles a pinned CPU embedding model for document knowledge (`--without-rag` leaves it out). |
| `ghcr.io/nvidia-tao/khai-pytorch` | Pulled by the worker | Train, evaluate, predict, mine, distill, quantize, export, pseudo_label. |
| `ghcr.io/nvidia-tao/khai-deploy` | Pulled by the worker | compile, measure. |
| `ghcr.io/nvidia-tao/khai-data-services` | Pulled by the worker | analyze, probe, profile, snapshot, check_disjoint, check_embeddings. |

The addresses of the gear images are in the front matter of the master skills, such as
[khai/skills/data-gear/SKILL.md](khai/skills/data-gear/SKILL.md) (`images`): changing one is a commit and a
gateway image rebuild. They are public on the GitHub Container Registry, so the worker pulls them
without a registry login. Each step of a plan runs in a container of its own, and its step card
(`khai/skills/*/*/skill.yaml`) says in which image. The images run `khai-op`, the CV operation
package (`khai/op/`, moving to the TAO repositories). You can
[add images of your own](docs/harness/add-your-own.md).

## Onboarding

This deploys KHAI from a fresh clone: the gateway, the CLI and, on the same machine, a GPU worker.
Run the commands from the `khai/` folder of the clone; `scripts/…` paths are relative to it.

### What you need

- **The gateway machine**: Linux, with `uv` or Python 3.10+ (`venv` and pip). Host mode needs a running
  systemd user manager, `ss` and `curl`. The Docker and OpenShell modes need Docker usable without
  `sudo`; OpenShell mode also needs OpenShell 0.1.6 as a systemd user service with Docker as its compute
  driver (onboarding offers to install it).
- **A GPU worker machine** (it can be the same one): Ubuntu 22.04 or 24.04 (`amd64` or `arm64`),
  Python 3.10 to 3.12, systemd, a non-root account with passwordless `sudo` whose active groups include
  `docker`, a running Docker daemon, the NVIDIA driver and the NVIDIA Container Toolkit, and at least
  200 GB free. Setup checks these ([worker setup](docs/integrations/compute.md)).
- **An LLM endpoint**: an OpenAI-compatible chat endpoint for the agents and, for autonomous plans, a
  Responses endpoint that takes image input ([Harness and DEFT inference](Knowledge.md#harness-and-deft-inference)).
- **Optional**: an NGC API key (the GPU smoke test's model and other `ngc://` downloads), a Hugging Face
  token (gated or private models), and S3-compatible storage for a worker that shares no folder with
  the gateway.

### Gateway and a GPU worker on one machine

1. Clone the repository and run onboarding:

   ```sh
   git clone -b khai https://github.com/NVIDIA-TAO/tao-core.git
   cd tao-core/khai
   ./onboarding.sh
   ```

   Choose [host](#directly-on-the-host), [OpenShell](#with-openshell) or [Docker](#without-openshell),
   answer **yes** to installing a GPU worker on this machine, and give the LLM endpoint, model and key.
   Onboarding installs `khai-worker-<username>.service` in `$HOME/khai-worker` (its data
   folder, `$HOME/khai-worker/data`, becomes the gateway's working folder),
   starts the gateway and installs the `khai` command in `~/.local/bin`.
2. Set the model sources' keys, which onboarding does not ask for: in a chat (`khai session new`), set
   your NGC API key with `/ngc_api` and, if a model needs one, a Hugging Face token with `/hugging_face`
   ([Model sources](Architecture.md#model-sources)).
3. Check the worker and the whole path to it:

   ```sh
   systemctl status "khai-worker-$(id -un).service"
   khai smoke-test gpu                     # waits for the worker, runs a small workflow in each gear image, renders on the GPU
   ```

   The smoke test downloads a small public NGC model, so it needs the NGC API key ([GPU smoke test](Knowledge.md#gpu-smoke-test)).

4. Put your data in the working folder's `data/` store (here `$HOME/khai-worker/data/data/`), one folder
   per role (`proxy/`, `mining_pool/`, `benchmark/`), each holding an `annotations.jsonl` file and an
   `images/` folder ([Dataset layout](Knowledge.md#dataset-layout)). **Current limitation:** KHAI reads
   only this layout and does not convert others yet; this will be fixed in an upcoming release.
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
The gateway's API and its worker port have no login, so use this arrangement with trusted users.

```sh
systemctl --user status khai-gateway.service
systemctl --user restart khai-gateway.service      # apply saved system settings
journalctl --user -u khai-gateway.service -f
```

If a previous worker unit already uses your worker root, follow the [worker migration instructions](docs/integrations/compute.md#diagnostics) before reusing it.

The unit starts when your systemd user manager starts. To keep it running after your last logout,
the account needs systemd lingering enabled.

### With OpenShell

The [execution guide](docs/integrations/openshell-unified.md) covers optional CPU sessions,
GPU experiments and reviewed target jobs. To share a listener with managed plans, register
a separate workflow worker for training on a trusted network. Existing workflow installations
can keep their default configuration. Upgrade workers together with the gateway.

Choose `openshell` in onboarding. It offers to install OpenShell when it is missing, then checks that
the OpenShell gateway allows bind mounts and, after asking, writes its config and restarts it. Before
the sandbox is created, check the policy ([network egress allowlist](OpenShell.md#network-egress-allowlist)):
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
install time, and a mismatched worker reconnects forever without registering. There is no login: every
machine that reaches this port can register as a worker, so use it on a trusted network only
([more](docs/integrations/compute.md#communication-and-responsibilities)).

`khai worker list` on the gateway machine shows the workers that have connected. It also says when the
worker service of one is outdated and has to be upgraded.

Such a worker shares no folder with the gateway, so the files of the steps go over its connection to the
gateway. For large data, S3 is faster: write `transfers_url` into a `site.json` in the working folder
([the site file](Architecture.md#the-site-file)) and add the endpoint with `khai storage endpoint add`
([steps on a worker](Knowledge.md#steps-on-a-worker)).
