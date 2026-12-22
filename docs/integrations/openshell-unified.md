# Code execution with enrolled workers

Use `KHAI_EXECUTION_MODE=openshell` for a sandboxed gateway with one worker listener.
Intake can use CPU sessions, GPU experiments and reviewed target jobs. The existing
workflow engine runs approved plans using the site's workflow workers.

## Choose routes

The gateway reads `KHAI_EXECUTION_ROOT/workers.json` at startup. The
[example inventory](../../khai/examples/optimization/workers.json) uses `khai.workers.v2`.
Replace sample IDs, images and physical GPU identifiers before use.

| Runtime | Capabilities | What runs there |
| --- | --- | --- |
| `openshell` | `scratch`, `targets`, or both | [CPU sessions](openshell-cpu.md) and approved CPU commands |
| `openshell-gpu` | `pytorch`, `targets`, or both | [GPU experiments](openshell-gpu.md) and [reviewed target jobs](openshell-targets.md) |
| `docker` | `training` only | Approved [workflow Projects](compute.md), including the worker's own OpenShell sandboxes for eligible agent steps |

A worker registers once. The gateway selects workers by their enrolled roles and the
[registration protocol](worker-protocol.md#shared-openshell-listener) checks their capabilities.
Use distinct worker IDs, target IDs and private state directories. Assign each physical GPU to
one worker only. The journal coordinates scripts and reviewed jobs on the same worker.
It cannot prevent contention across independent services.

Up to one CPU worker can serve `scratch`. Its `image` is required. A GPU worker needs
an exact `gpu_devices` map. `targets` needs an architecture, image profiles and at least
one route for every profile. The [v1 inventory](../../khai/examples/optimization/workers-v1.json)
also supports dedicated `openshell-target` workers. Both versions support a distinct
Docker workflow worker.

## Managed workflows

The example starts with `KHAI_CV_ENABLED=false`. To run managed plans as well, set it to
`true` and add the following object under the worker ID `workflow-1` in `workers`.

~~~json
{
  "runtime": "docker",
  "target_id": "workflow-lab",
  "capabilities": ["training"]
}
~~~

Follow [workflow worker setup](compute.md) on its host. Match `KHAI_WORKER_ID` and
`KHAI_TARGET_ID`, use the same scope as the gateway and keep `KHAI_WORKER_TRANSPORT=ws`
on the isolated network. Configure the site to select this workflow worker if a particular
worker ID is required. Workflow images are declared in master skills. A `training` capability
on an `openshell-gpu` entry is rejected. Migrate it to a Docker worker before restarting
the gateway. Training and script jobs have separate permissions and resources.

## Check each target machine

Run the read-only check from the repository root on each Linux machine that runs OpenShell.

~~~sh
python3 -I -B - <<'PYTHON'
import platform
import runpy
check = runpy.run_path("khai/integrations/sandbox/session_confine.py")
abi = check["landlock_abi"]()
print(platform.machine(), platform.release(), "Landlock ABI", abi)
if abi < 3:
    raise SystemExit("OpenShell requires Landlock ABI 3 or later")
PYTHON
~~~

Use the pinned OpenShell release and SDK (0.1.6). Check cgroup v2, the sandbox account,
the approved images, and GPU driver and CDI availability on each machine. Run the
[qualification checks](#qualify-a-shared-worker-locally) before relying on a worker.

## Share local files in chat

Start or resume an interactive session on the CLI host. The CLI and gateway must share
the same private `KHAI_WORK_DIR` (mode `0700`). For example, enter this request.

> Inspect ~/project/evaluate.py and benchmark /data/models/model.onnx on
> the examples in "/data/evaluation set".

The CLI looks for absolute paths and `~/` in your own messages. Quote names containing
spaces. Review each new path at the terminal before the CLI reads it. The available
choices depend on the gateway. Use `/attach PATH` if the CLI misses a path.

| Choice | What the session gets |
| --- | --- |
| `s` | A [CPU snapshot](openshell-cpu.md#run-a-project-in-a-cpu-session) of one text file or eligible text files in a project. Intake uses the returned input index. |
| `a` | A named-target artifact for one file, or a deterministic tar archive for a dataset directory. Intake uses its SHA-256 ID. |
| `y` | The suggested destination, when displayed. Check the choice before accepting. |
| Enter or `n` | Deny new access. Previously shared copies remain available. |

For the example, choose `s` for the script and `a` for the model and dataset. To run
the script on a named target, share the script as an artifact too. The target job
must declare the inputs and handle the tar archive. It still needs operator approval.
Each artifact must fit in 4 GiB, including archive overhead. A dataset can contain up
to 100,000 entries. Hidden or sensitive names, links, special files and cross-device
children cause the directory import to fail. Review contents for secrets before sharing.

**Privacy and retention.** Ordinary messages, including paths you type, go to chat
even if you deny access. Tool results can reach the configured model. For a local
request without sending a chat turn, enter `/attach "/data/evaluation set"`. Use the
displayed reference in your next message. Piped input, API chat text and agent
replies cannot approve file access.

The CLI can reuse an active copy in the same conversation. Later host edits stay
outside that copy. No live host directory is mounted. CPU snapshots stay in
`scratch` and never transfer to the `pytorch` session. `khai session detach SESSION`
removes session snapshots and scratch files and revokes GPU access. Chat history
and published target artifacts survive detach.

## Prepare the gateway

1. Use a new private gateway workspace for one trusted tenant. Preserve existing databases,
   ledgers and journals before replacing any sandbox. Drain or reconcile outstanding work
   on its original provider. An existing workspace can override initial environment settings
   through `KHAI_WORK_DIR/config.yaml`.
2. Run the [kernel check](#check-each-target-machine) on every machine.
   For `ws`, leave worker TLS variables and certificate pins unset. Omit `certificate_sha256`
   from every worker entry in `workers.json`.
3. Create `/srv/khai/gateway` and its `execution` and `gpu-scripts` subdirectories
   as the non-root gateway account with mode `0700`. The CLI and gateway must share the
   workspace at the same absolute path. Keep the execution ledger and GPU script directory
   in separate trees. Keep credentials outside all workload mounts.
4. Copy the [sample](../../khai/examples/optimization/workers.json) to
   `/srv/khai/gateway/execution/workers.json` with mode `0600`. Replace all example IDs,
   GPU UUIDs, architecture values and image digests. The inventory must be an
   owner-private regular file at most 64 KiB. Use distinct worker IDs, target IDs
   and physical GPUs across workers. An index such as `0` is local to each worker.
   Match every GPU index and UUID to the complete configured worker map.
5. Configure a tool-capable model. Use the following settings in `khai/.env` for a new
   gateway. For remote workers, replace loopback with a reachable IP on the isolated network.
   Keep the CLI gateway port on loopback. Use the shared execution settings in place of
   the individual CPU, GPU and target listener settings.

~~~dotenv
KHAI_DEPLOY_MODE=openshell
KHAI_EXECUTION_MODE=openshell
KHAI_WORK_DIR=/srv/khai/gateway
KHAI_EXECUTION_ROOT=/srv/khai/gateway/execution
KHAI_WORKER_TRANSPORT=ws
KHAI_WORKER_LISTENER_ENABLED=true
KHAI_WORKER_LISTENER_ADDRESS=127.0.0.1
KHAI_WORKER_LISTENER_PORT=2333
KHAI_EXECUTION_GPU_ROOT=/srv/khai/gateway/gpu-scripts
KHAI_EXECUTION_GPU_IMAGE=registry.example/pytorch@sha256:<script-image-digest>
KHAI_CV_ENABLED=false
~~~

Keep both GPU script settings if any worker offers `pytorch`. Omit both when none does.
A CPU-only deployment can use `"targets": {}`. For CV, add the [workflow route](#managed-workflows)
as well. Restrict plain WebSocket traffic to a trusted network. See [worker transport](worker-protocol.md#worker-transport)
for the separate certificate settings available to script-only deployments.

## Qualify a shared worker locally

Start here on **each worker host** before enabling its routes in a gateway. The
[qualification script](../../khai/scripts/qualify_openshell.py) has two modes. With
only `cpu` or `gpu` it checks prerequisites and creates no sandbox. Adding `--run`
and setting `KHAI_TEST_OPENSHELL_SHARED=1` launches disposable test workloads.

Use a dedicated idle OpenShell service on loopback with its own default workspace.
Do this before starting an installed KHAI worker on the same host or devices.
Follow the [target driver requirements](openshell-targets.md#prepare-a-qualification-deployment)
for both profiles. The worker and driver must see the test directory at the same
absolute path. The service needs worker-local bind mounts, a PID ceiling of 256,
matching non-root user and group IDs, and cached images. On GPU hosts also verify
[CDI and physical UUIDs](openshell-gpu.md#deployment-boundary). Use a supported
PyTorch script image and an approved target image with Python 3.

On a single test machine, use separate OpenShell instances for the application, CPU
worker and GPU worker. Give each its own OpenShell service port on loopback, service
TLS directory, configuration, state and Docker `sandbox_label`. Select the matching profile in the launcher, worker
and test processes. The services still share the host and Docker daemon. Use this
arrangement only within one trusted tenant.

Run from `tao-core/khai` in a Python 3.11+ environment with KHAI's `apps`, `test`
and `sandbox` extras and the locked OpenShell SDK. For
example, in a fresh test environment run `python -m pip install -e '.[apps,test,sandbox]'`
and verify the SDK version against `uv.lock`. Replace all image placeholders with
complete digest-pinned references. Select exactly one profile for each run.

~~~sh
# CPU worker
export KHAI_TEST_OPENSHELL_CPU_IMAGE='registry.example/khai-cpu@sha256:<cpu-digest>'
export KHAI_TEST_OPENSHELL_TARGET_CPU_IMAGE='registry.example/export@sha256:<export-digest>'
python scripts/qualify_openshell.py cpu
~~~

~~~sh
# GPU worker
nvidia-smi --query-gpu=index,uuid,name --format=csv,noheader
nvidia-ctk cdi list
export KHAI_TEST_GPU_INDEX=2
export KHAI_TEST_GPU_UUID=GPU-11111111-2222-3333-4444-555555555555
export KHAI_TEST_OPENSHELL_GPU_IMAGE='registry.example/pytorch@sha256:<pytorch-digest>'
export KHAI_TEST_OPENSHELL_TARGET_GPU_IMAGE='registry.example/deploy@sha256:<deploy-digest>'
python scripts/qualify_openshell.py gpu
~~~

Preflight checks the kernel, cgroup version, test dependencies, image reference
format and the health of the active local OpenShell service. The GPU check also
matches the requested index to the full physical UUID from `nvidia-smi`. A PCI
device without a bound driver cannot run CUDA workloads. The sandbox tests verify
actual image availability, device access and effective isolation.

After preflight succeeds, run the corresponding command on the dedicated test host.

~~~sh
KHAI_TEST_OPENSHELL_SHARED=1 python scripts/qualify_openshell.py cpu --run
# On the prepared GPU host
KHAI_TEST_OPENSHELL_SHARED=1 python scripts/qualify_openshell.py gpu --run
~~~

The [acceptance test](../../khai/tests/integrations/integration/test_openshell_qualification.py)
starts the production worker entry point in a separate process. It uses a loopback
`ws://` listener, a version 2 inventory and a private approval ledger
under the pytest temporary directory. It approves only fixed test commands there.
It never opens a production approval store or requires a model endpoint.

1. Establish a CPU working copy or probe a GPU session. Verify the shared worker registration.
2. Transfer a 256 KiB file to an approved sandbox and verify the returned bytes and SHA-256.
   Reject a changed command under the original approval.
3. Keep a target Job running, try a conflicting script, then cancel the target.
   Check for confirmed removal and absence of artifacts from the cancelled Job.
4. Verify the CPU working copy or execute a small CUDA tensor calculation on the same GPU.
5. Restart the worker against the same journals, reject reuse of a consumed approval
   and check for replay, active Projects and leftover staging directories. A cancelled
   Project can have an unknown child exit if no exit event arrived before deletion.

With `--run`, the runner returns zero only when the selected live test passes exactly once. A skip,
missing registration or failed test yields a nonzero exit. Preserve the test directory
and reconcile any uncertain removal before repeating a failed run. This checks a local
worker with a temporary listener. Still test the installed gateway, cross-host routes,
workflow images and multi-device placement in the deployment below.

To rehearse the same sequence without a service, run the following from `tao-core`.
It exercises real worker processes, WebSockets and SQLite journals. The simulation
also covers mTLS compatibility when `openssl` can generate test certificates. A fixture supplies
the OpenShell service responses and simulates the GPU and target commands. This command
provides no evidence of live hardware support.

~~~sh
python -m pytest -q khai/tests/integrations/integration/test_openshell_qualification.py -k simulated
~~~

## Install the workers

Start the [gateway under OpenShell](../../OpenShell.md) after the inventory and site are
ready. Use a separate trusted OpenShell service and a fresh worker state directory for each
worker. The worker installer manages one service per Linux account. All peers must agree on
the KHAI user and workspace scope. Use matching checkout revisions.

On each worker set the address of the forwarded listener. Replace `127.0.0.1` with the
gateway’s trusted network address for remote workers.

~~~sh
export KHAI_WORKER_TRANSPORT=ws
export KHAI_HOST=127.0.0.1 KHAI_HOST_PORT=2333
~~~

Use the worker's key in `workers.json` as `KHAI_WORKER_ID`, the
`target_id` value as `KHAI_TARGET_ID`, and the `runtime` value as `KHAI_WORKER_RUNTIME`.
Set `KHAI_TARGET_ROOT` to its private worker state directory. Follow the worker portions
of these guides for the runtime-specific settings.

- [CPU session worker](openshell-cpu.md#deployment-boundaries) — use the inventory's
  pinned `image` as `KHAI_WORKER_IMAGE`. CPU setup needs a local image even for a
  target-only worker. Keep host bind mounts off for a sessions-only service.
- [GPU worker](openshell-gpu.md#deployment-boundary) — supply `KHAI_WORKER_GPU_MAP`.
  For `pytorch`, match the gateway script image and directory with `KHAI_WORKER_IMAGE`
  and `KHAI_WORKER_GPU_ROOT`. The gateway, worker and driver need the same private
  directory at the same absolute path, with matching non-root user and group IDs.
- On each worker with `targets`, follow the [target driver requirements](openshell-targets.md#prepare-a-qualification-deployment).
  Both CPU and GPU services need private worker-local bind mounts for staging. Only the
  worker and its driver need to share these paths. Target inputs and artifacts travel
  over the worker WebSocket. Keep credentials and session workspaces out of these mounts.

Set `KHAI_WORKER_TARGET_IMAGES` only for workers with the `targets` capability. It is a
JSON array of 1 to 64 distinct, digest-pinned image references. Its set must exactly
match that worker's routed images. Script images grant no target access
on their own. The installer writes local configuration version 6 for workers with this
grant. Their [registration version 11](worker-protocol.md#shared-openshell-listener)
includes the sorted list. After setting the transport and host above, use the block for
the corresponding machine. Replace the example image digests and GPU UUID.

~~~sh
# On cpu-1
export KHAI_TARGET_ROOT="$HOME/khai-cpu-worker"
export KHAI_WORKER_ID=cpu-1 KHAI_TARGET_ID=cpu-lab KHAI_WORKER_RUNTIME=openshell
export KHAI_WORKER_IMAGE='registry.example/khai-cpu@sha256:<cpu-digest>'
export KHAI_WORKER_TARGET_IMAGES='["registry.example/export@sha256:<export-digest>"]'
~~~

~~~sh
# On gpu-1
export KHAI_TARGET_ROOT="$HOME/khai-gpu-worker"
export KHAI_WORKER_ID=gpu-1 KHAI_TARGET_ID=gpu-lab KHAI_WORKER_RUNTIME=openshell-gpu
export KHAI_WORKER_GPU_MAP='{"2":"GPU-11111111-2222-3333-4444-555555555555"}'
export KHAI_WORKER_GPU_ROOT=/srv/khai/gateway/gpu-scripts
export KHAI_WORKER_IMAGE='registry.example/pytorch@sha256:<script-image-digest>'
export KHAI_WORKER_TARGET_IMAGES='["registry.example/deploy@sha256:<deploy-digest>"]'
~~~

Run the installer on each worker from `tao-core` after checking the driver configuration,
private paths and preloaded images.

~~~sh
bash khai/integrations/compute/scripts/setup_worker.sh
~~~

## Verify the routes in one deployment

Run these commands on the local CLI host. Substitute an absolute path to a small project
with supported UTF-8 files. An explicit `--snapshot` grants a copy of eligible files
to the CPU session only. A GPU grant does not transfer those files to the GPU. The two
workspaces have independent contents. Omit either grant to use the other by itself.

~~~sh
export KHAI_WORK_DIR=/srv/khai/gateway
export KHAI_EXECUTION_MODE=openshell
export KHAI_WORKER_TRANSPORT=ws
export KHAI_EXECUTION_ROOT=/srv/khai/gateway/execution
khai execution list
khai execution target probe --target cpu-export --environment export
khai execution target probe --target h100-2 --environment deploy
khai session new --snapshot /absolute/path/to/project --gpu-worker gpu-1 --gpu-device 2 --gpu-seconds 300
~~~

1. Check the GPU script inventory with `khai execution list`. Use the target probes for
   the named routes. Confirm the returned architecture, toolchain and GPU identity.
2. Ask Intake to inspect `execution_environments`, run a CPU check on a private copy of
   the snapshot and report the GPU name from the session's `pytorch` environment.
   Check `khai session show SESSION` and `khai session provenance SESSION`.
   Verify `khai session detach SESSION --yes` revokes both grants.
3. Ask Intake to export a small file on `cpu-export` and then read its artifact on
   `h100-2`. [Review each command](openshell-targets.md#verify-an-approved-run) and
   compare the SHA-256 values. The CLI reviews and approves through the local ledger.
   Only probing needs the live gateway. A reviewed job may run once.
4. Verify that a reviewed GPU command and a PyTorch session cannot use the same
   device simultaneously. With a workflow worker configured, verify that a separately
   approved plan runs only on that worker.
5. Test a disconnected worker, an unknown worker ID, a mismatched GPU and a stop
   during output transfer. Check cleanup evidence before retrying. Preserve reservations
   for uncertain outcomes. Follow the [target recovery procedure](openshell-targets.md#limits-and-recovery)
   for interrupted target jobs.

Restart the gateway after inventory changes. The exact inventory bytes are part of a
target approval, so any edit requires fresh review. A GPU worker restart also requires a
new session grant. Qualify each CPU architecture and GPU separately. Embedded devices
need the same isolation and GPU identity checks as server GPUs. Local SDK simulations
cannot establish live compatibility on A100, H100, Thor or Jetson hardware.
