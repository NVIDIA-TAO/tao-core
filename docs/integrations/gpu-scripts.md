# GPU scripts in a KHAI session

For a sandboxed gateway and an enrolled worker, follow [OpenShell GPU execution](openshell-gpu.md).
The setup below describes the legacy host gateway.

A host gateway in `scratch` mode can offer two execution environments to Intake. The
default is the existing OpenShell sandbox. The optional `pytorch` environment uses
the same worker service and pinned container images as GPU jobs. It requires no CV
site, training loop, model catalog or DEFT credentials. An agent can select an
approved environment for each call. A script run is independent of a CV plan and its
measurements have no authority to update a plan's KPIs.

## Start a local development session

Use a trusted single-user Linux host. The gateway API and worker listener are
unauthenticated. The host must have an active local OpenShell gateway with bind
mounts enabled, an NVIDIA GPU, cgroup v2, Docker access as a non-root user with a
nonzero group ID, and a trusted, cached PyTorch image that supports Python 3, Bash
and CUDA. Install the `apps` and `sandbox` extras from the same checkout for both
processes. The updated worker must understand `isolated_script`. Older workers
reject that option. No service installation, registry login or automatic pull is required.

Run these commands from `khai/`. The sample uses a separate workspace and unused
ports so you can leave an existing deployment running. Check that the selected
image digest is already on the machine. The example selects the first cached
repository digest for `khai-pytorch`. Set `KHAI_EXECUTION_GPU_IMAGE` explicitly
instead if you want a particular digest.

### Terminal 1 runs the gateway

```bash
export KHAI_WORK_DIR="$HOME/.khai/gpu-chat"
export KHAI_EXECUTION_GPU_ROOT="$HOME/khai-gpu-scripts"
export KHAI_EXECUTION_GPU_IMAGE="$(docker image ls --digests --format '{{.Repository}}@{{.Digest}}' |
  grep -E '^ghcr.io/nvidia-tao/khai-pytorch@sha256:[a-f0-9]{64}$' | head -1)"
docker image inspect --format '{{.RepoDigests}}' "$KHAI_EXECUTION_GPU_IMAGE"
KHAI_DEPLOY_MODE=host KHAI_GATEWAY_PORT=8652 KHAI_EXECUTION_MODE=scratch \
  KHAI_DATABASE_PATH="$KHAI_WORK_DIR/khai.db" KHAI_CV_ENABLED=false \
  KHAI_WORKER_LISTENER_ENABLED=true KHAI_WORKER_LISTENER_ADDRESS=127.0.0.1 \
  KHAI_WORKER_LISTENER_PORT=2334 .venv/bin/khai gateway serve
```

Choose a separate private GPU root. Its parent must exist. The gateway creates
the root with mode 0700. For an existing workspace set the same values under
`systemconfig` in its `config.yaml` and restart. Saved settings take precedence.

### Terminal 2 runs the foreground worker

Set `DATA` and `MODEL` to existing absolute directories. For a GPU-only calculation
you can omit the two `--allow-input` flags here and the two `--read-only` flags below.

```bash
DATA="$HOME/data/benchmark"
MODEL="$HOME/models/snapshot"
.venv/bin/khai execution worker --port 2334 --root "$HOME/khai-gpu-scripts" \
  --allow-input "$DATA" --allow-input "$MODEL"
```

This starts a local `WorkerService` called `local-gpu` on the foreground terminal.
Use the gateway's workspace ID in `KHAI_WORKSPACE_ID` if different from the default.
Its journal lives under `worker/` in the dedicated root. The worker permits only
the `scratch/` and `commands/` trees and the selected input roots as mount sources.
Keep the worker connected until all commands and cleanup finish. Stop with Ctrl+C.
A separately managed worker from the same code version can also be used if its
worker ID, scope, mount policy and listener match.

### Terminal 3 starts a session

```bash
export KHAI_WORK_DIR="$HOME/.khai/gpu-chat" KHAI_GATEWAY_PORT=8652
DATA="$HOME/data/benchmark"
MODEL="$HOME/models/snapshot"
.venv/bin/khai execution list
.venv/bin/khai session new --gpu-worker local-gpu --gpu-device 0 --gpu-seconds 600 \
  --read-only "$DATA" --read-only "$MODEL"
```

`execution list` shows the configured image and connected local workers with device
indexes, names and reported total memory. This is an inventory. Session creation
probes the exact approved worker and mounts, checks CUDA tensor allocation, inspects
package versions and reports which input directories look like local model snapshots.
The probe does not load weights. Select a tool-capable chat model using `/model` if the
workspace has none. For a quick check, ask the following.

> Inspect execution_environments. On pytorch use Python and CUDA to compute the
> sum of [1, 2, 3, 4]. Save the result to total.txt and publish it using artifacts.
> Use Bash in the same environment to verify the file and report the GPU and total.

For a local model check, try the following with a matching checkpoint and dataset.

> Inspect the two approved inputs. Use the pytorch environment and local files only.
> Load the SigLIP2 snapshot from the second input with remote code disabled. Compute
> image and text embeddings for one image-caption pair from the first. Print only
> shapes and whether the similarity is finite. Export check.json and verify it in Bash.

### Monitor, stop and retrieve files

Use the same gateway workspace and port in another terminal. Replace `ID` with the
session ID or a unique prefix.

```bash
.venv/bin/khai session show ID
.venv/bin/khai session cancel ID
.venv/bin/khai session provenance ID --limit 5
.venv/bin/khai session artifacts ID
.venv/bin/khai session detach ID
```

- `show` reports the probe, latest job status and seconds remaining after prior calls.
  The chat shows a single live activity line and elapsed time by default.
  For debugging, add `--show-commands` to `session new` or `session resume ID` to stream command previews, worker job IDs,
  status changes, sampled log tails, bounded stdout/stderr and exit status.
- Use `cancel` only for a running GPU command. It stops the worker project, waits
  for termination, and disables further GPU launches for this session. It leaves
  scratch and the CPU input grant available until detach. Closing a chat client
  alone does not cancel a running turn.
- [`provenance`](code-sandbox.md#script-provenance) reports the runtime image, worker,
  GPU, Python and PyTorch CUDA versions, probed packages, job ID and artifact hashes.
  Precision and batch sizes are script-reported through `KHAI_SETTINGS`.
  The session database keeps the history independently of GPU scratch and export files.
- `artifacts` lists verified local paths, sizes and SHA-256 checksums for published
  files. Copy the file at the returned path if you want a separate named copy.
  Exports remain in private local storage after detach and gateway restart. They
  are available by session ID with the same database and GPU root.
- `detach` waits for a running script, revokes both directory and GPU access,
  and discards their scratch space. Chat history and published files remain.
  A gateway restart does not restore approvals. Create a new session to reapprove.

## Execution and trust boundaries

1. The CLI includes one worker ID, one device and a session time budget in the
   [one-use local authorization](code-sandbox.md#how-the-gateway-checks-access).
   Direct API requests and model arguments cannot grant a GPU or add folders.
   Both environments read the approved directories at their original absolute
   paths via `KHAI_INPUTS_JSON`. Their working folders are separate. A lost
   OpenShell input grant also prevents reuse of those inputs by GPU jobs.
2. Intake runs GPU scripts with `exec_python` or `exec_bash`. For
   [a monitored command](code-sandbox.md#manage-a-process-within-one-turn), add
   `request_id` at launch and use `exec_bash` with `process` to follow the handle.
   `execution_environments` reports capabilities for the calling session.
   `model_inputs` contains zero-based indexes of granted roots with a readable
   `config.json` and a supported weights file or sharded index. The model selects
   `environment: "pytorch"` for each GPU call. Omitting the environment selects
   `scratch`. A rejected GPU request never silently runs on the CPU.
3. Each GPU command gets a new project and job through the registered compute controller.
   The worker checks the digest-pinned cached image and mount policy. A read-only
   command folder holds the source. The user script runs as a non-root child with
   no network, a read-only container root, dropped capabilities, no privilege
   escalation and no gateway credentials. The launcher checks actual controls
   and directory identities before reading the script. The image has a writable
   512 MiB temporary filesystem and 2 GiB shared memory. Only the owner's scratch
   directory persists across jobs. The selected GPU is device 0 inside the container.
4. Limits are four CPU cores, 24 GiB system memory, 256 processes, 256 MiB per
   written file and one GPU. GPU commands use [adaptive timing](code-sandbox.md#choose-a-run-mode-and-timeout)
   with a 300-second default and a 600-second maximum.
   The session's 1–3600 second budget defaults to 600. The gateway caps script time
   by the remaining budget and debits elapsed wall time, including startup and
   cleanup, rounded up after each call. A separate initial probe has a 45 second
   command timeout. Setup and confirmed termination can extend elapsed time.
   At most 16 GPU sessions are retained. A marker serializes script launches per
   GPU and storage root. There is no exclusive reservation against unrelated
   workloads, GPU memory partitioning or total scratch disk quota.
5. A successful script can request `artifacts: ["results/metrics.json"]` to copy
   files out of scratch. Only ordinary non-hidden relative files are accepted.
   Symlinks and hard links are rejected. Limits are 16 files per batch, 128 files
   and 1 GiB retained per session. Failed export leaves a successful script result
   with `artifact_error`. The storage provider installs a batch atomically.
6. Tool results can reach the configured model. Scripts and results can be retained
   in private invocation history. The bounded worker job journal retains output.
   Service logs omit script output. Never grant a directory containing credentials.
   Use this on a trusted, single-user system with trusted images and workers.
7. A disconnected or replaced worker cannot take over an existing grant. Uncertain
   cleanup blocks reuse. After a crash, check the host and worker journals in
   `journals/` and `worker/`, inspect the project container and reconcile any
   remaining effects before clearing an orphaned `.active-gpu-<index>` marker.
   Never assume a cancellation request proves the script stopped.

## Regression tests

From `khai/`, run the CPU tests with the normal development dependencies.

```bash
PYTHONPATH=.. .venv/bin/python -m pytest -q tests/apps/test_gpu_scripts.py \
  tests/integrations/unit/test_gpu_sessions.py tests/integrations/unit/test_gpu_launcher.py \
  tests/integrations/unit/test_script_jobs.py tests/integrations/unit/test_script_artifacts.py
```

The following test needs the cached image and a free local NVIDIA GPU. It uses a
temporary worker and synthetic data, checks CUDA, read-only input enforcement,
Python-to-Bash persistence, export, timeout, cancellation and cleanup.

```bash
KHAI_TEST_GPU_IMAGE="$KHAI_EXECUTION_GPU_IMAGE" PYTHONPATH=.. \
  .venv/bin/python -m pytest -q -rs tests/integrations/contract/test_gpu_execution.py
```
