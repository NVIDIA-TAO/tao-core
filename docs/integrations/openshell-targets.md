# Approved commands on OpenShell targets

For new deployments use the [unified gateway](openshell-unified.md) and its
`khai.workers.v2` inventory. The `targets` capability lets an existing CPU or GPU worker
role support reviewed commands. Hardware checks, artifact checks and approval still apply
to every target. See [shared worker setup](#shared-worker-setup) before installing.

The dedicated `KHAI_EXECUTION_MODE=openshell-targets` deployment remains available to run
reviewed commands on a particular machine or compare several devices. It uses the registered compute
controller. Workers connect back to the gateway over WebSockets.
Each probe and approved command gets a fresh OpenShell sandbox. A single worker can serve
both CPU jobs and jobs on specific GPUs. The machine can be across the network.

For example, in the [v3 inventory](../../khai/examples/optimization/openshell-targets.json),
`cpu-prep` and `h100-2` share one worker. An approved CPU step can export a model, then a
separately approved GPU step can consume its artifact by SHA-256. The gateway transfers only
declared files. The worker receives neither a gateway filesystem mount nor a storage credential.
A second CPU worker, `arm-cpu`, illustrates a different architecture.

| Setting | Meaning |
| --- | --- |
| Worker key such as `lab-a` | The worker ID checked against the gateway inventory |
| `target_id` such as `server-a` | The execution target ID used by the registered controller |
| Target key such as `h100-2` | The name Intake selects for approval |
| `environments` | Image names mapped to immutable digests on the worker entry. Each target permits a subset, defaulting to the first listed name. |
| `gpu_devices` | The exact map of local GPU indices to physical UUIDs, or `{}` for a CPU worker |
| `device` and `gpu_type` | An enrolled integer GPU index and an optional expected model name. CPU targets omit both. |

Use [workflow workers](openshell-unified.md#managed-workflows) for managed training and [CPU sessions](openshell-cpu.md)
for an interactive working copy. The [SSH inventory](target-execution.md) uses a separate
deployment. A failed target request never falls back to SSH, local execution or another worker.

## Prepare a qualification deployment

Hardware and driver support require verification on each host. Use a fresh test installation.
Replacing a gateway sandbox can remove its database. Protect the gateway and worker state,
including inputs and generated code, with private directories on a quota-controlled filesystem.

1. Use a dedicated local OpenShell service for each worker. Apply the
   [driver and kernel requirements](openshell-gpu.md#deployment-boundary), including bind
   mounts, no image pulls, hard Landlock support and a 256 PID ceiling. Driver configuration
   permits privileged host access. Restrict service access to trusted operators and the worker.
   The worker and its local driver must see the worker's private staging paths at identical
   absolute paths. The gateway can use a separate filesystem.
2. Preload trusted digest-pinned images with Python 3, a `sandbox` account and group matching
   the worker's non-root UID and GID, and Bash for shell scripts. Keep credentials out of images.
   Require cgroup v2 limits, seccomp, no effective capabilities, loopback-only networking,
   unwritable system directories and read-only command and input mounts. OpenShell enforces
   the filesystem policy through Landlock. The root filesystem itself may be mounted writable.
3. For GPUs, reserve exclusive devices for the worker. Check `nvidia-smi --query-gpu=index,uuid,name --format=csv,noheader`
   and `nvidia-ctk cdi list`. Each selected physical UUID must have a matching
   `nvidia.com/gpu=GPU-<uuid>` entry. The image must expose `nvidia-smi` and the CUDA driver.
   Device nodes, the full visible inventory and CUDA UUID must agree. CPU launches must
   expose no accelerators. Qualify each A100, H100 or embedded target separately. A platform
   lacking these checks, including some Jetson installations, cannot use this GPU path.
4. Use [plain WebSockets](worker-protocol.md#worker-transport) only on loopback or an
   isolated trusted network. Traffic is unencrypted and either peer can be impersonated.
   Match the KHAI user and workspace IDs and checkout revision at both ends.

## Shared worker setup

Follow the [unified deployment and migration guide](openshell-unified.md). Use a fresh worker
root after draining and reconciling older Projects. Enroll each physical GPU on a single
worker. Give a worker the `targets` capability, an `architecture` and named `environments`.
Every environment must be referenced by at least one route. On that worker set
`KHAI_WORKER_TARGET_IMAGES` to a JSON array of 1 to 64 distinct SHA-256-pinned image
references matching the environments exactly. Replace both example digests.

~~~sh
export KHAI_WORKER_TARGET_IMAGES='["registry.example/export@sha256:<export-digest>","registry.example/deploy@sha256:<deploy-digest>"]'
~~~

- A [CPU worker](openshell-cpu.md#add-approved-cpu-targets) uses `openshell` and a local
  `KHAI_WORKER_IMAGE` even if its only capability is `targets`. CPU routes omit the device.
- A [GPU worker](openshell-gpu.md#add-approved-targets) uses `openshell-gpu` with an
  explicit `KHAI_WORKER_GPU_MAP`. It can run CPU and GPU targets. Each GPU route must
  select an enrolled index from 0 to 255. Script and target permissions are independent.

Setup writes `worker.json` version 6. [Registration version 11](worker-protocol.md#shared-openshell-listener)
includes the sorted target image list. Supplying extra images or omitting an image prevents
registration. For probes and approvals set `KHAI_EXECUTION_MODE=openshell` and point
`KHAI_EXECUTION_ROOT` at the directory containing `workers.json` in the operator shell.
If you set `KHAI_WORKER_TRANSPORT` for the CLI, match the deployment.
Use the target and environment names from that inventory in the [verification steps](#verify-an-approved-run).

## Configure the gateway

The remaining setup examples use a dedicated `openshell-targets` gateway with a v3
`targets.json` inventory. Create a private `KHAI_WORK_DIR` and a target directory strictly inside it, both
mode `0700`. The CLI and gateway must access the same files as the same account. Copy the
example inventory to `/srv/khai/gateway/targets/targets.json`, mode `0600`. Replace every
example device, image and ID with enrolled values. Remove unused targets and workers.
For `ws`, omit `certificate_sha256` from every entry and leave worker TLS settings unset.

For a fresh checkout, set these gateway values in `khai/.env`. Existing
`KHAI_WORK_DIR/config.yaml` settings take precedence. Leave local cgroup, CPU enrollment,
GPU enrollment and GPU scratch settings unset.

~~~dotenv
KHAI_DEPLOY_MODE=openshell
KHAI_EXECUTION_MODE=openshell-targets
KHAI_WORK_DIR=/srv/khai/gateway
KHAI_EXECUTION_TARGET_ROOT=/srv/khai/gateway/targets
KHAI_CV_ENABLED=false
KHAI_WORKER_TRANSPORT=ws
KHAI_WORKER_LISTENER_ENABLED=true
KHAI_WORKER_LISTENER_ADDRESS=127.0.0.1
KHAI_WORKER_LISTENER_PORT=2333
~~~

The example listener accepts local connections. For remote workers use a reachable gateway
IP on the isolated network, restrict access to trusted machines and set the
worker's `KHAI_HOST` accordingly. Start the gateway with the [OpenShell launcher](../../OpenShell.md).

## Configure each worker

Run the [worker installer](../../khai/integrations/compute/scripts/setup_worker.sh) from
`tao-core` on a Linux worker with Python 3.11 or 3.12. Adjust this example for `lab-a` to match
the real inventory. The worker runtime name is singular.

~~~sh
export KHAI_TARGET_ROOT="$HOME/khai-target-worker"
export KHAI_HOST=127.0.0.1 KHAI_HOST_PORT=2333
export KHAI_WORKER_TRANSPORT=ws
export KHAI_WORKER_RUNTIME=openshell-target
export KHAI_WORKER_ID=lab-a KHAI_TARGET_ID=server-a
export KHAI_WORKER_IMAGES='["registry.example/pytorch@sha256:<pytorch-digest>","registry.example/deploy@sha256:<deploy-digest>"]'
export KHAI_WORKER_GPU_MAP='{"2":"GPU-11111111-2222-3333-4444-555555555555"}'
bash khai/integrations/compute/scripts/setup_worker.sh
~~~

For a CPU-only worker omit `KHAI_WORKER_GPU_MAP`. On dedicated `openshell-target` workers
leave `KHAI_WORKER_IMAGE`, `KHAI_WORKER_TARGET_IMAGES`, `KHAI_WORKER_GPU_ROOT` and
`KHAI_WORKER_MOUNT_ROOTS` unset. The installer
writes worker configuration version 5. Registration version 10 checks the worker ID, target,
scope and GPU map. The worker independently enforces its image allowlist. The same
dedicated worker configuration remains valid in the unified gateway's `khai.workers.v1`
inventory. Version 2 assigns targets to `openshell` and `openshell-gpu` workers.

## Verify an approved run

Run probes from the CLI host against the live gateway. Review and approval use the private
local ledger and remain available offline. The exports below select the dedicated gateway.
For a unified gateway use the [shared settings](#shared-worker-setup) instead.
Start by checking every image and device pair.

~~~sh
export KHAI_EXECUTION_MODE=openshell-targets
export KHAI_WORKER_TRANSPORT=ws
export KHAI_EXECUTION_TARGET_ROOT=/srv/khai/gateway/targets
khai execution target probe --target cpu-prep --environment khai-pytorch
khai execution target probe --target h100-2 --environment khai-deploy
khai execution target probe --target h100-2 --environment khai-pytorch
~~~

Check availability, architecture, image, packages and tools. For a GPU verify its name,
compute capability and UUID. The operator commands above always run live probes.
Intake's [`execution_environments`](../harness/code-execution.md#environment-discovery)
reads the registration and cached runtime by default. For an explicit check ask Intake
to pass `{"target":"cpu-prep","environment":"khai-pytorch","refresh":true}`.

Ask Intake to request approval for a small Python command on `cpu-prep` that writes
`test.bin` under `/work`.
Use the [reviewed job example](target-execution.md#run-a-job) and replace the placeholders
below with the returned IDs. Inspect the exact source or argument vector, input digests,
output names, destination, GPU identity and timeout before deciding. For this setup,
check that the reviewed manifest shows `"transport": "ws"`.

~~~sh
khai execution target review ID
khai execution target approve ID --manifest-sha256 REVIEWED_SHA256
~~~

Intake can then call `exec_bash` with `{"approval_id":"ID"}` once. The worker runs
the stored Python job with its approved interpreter. Check
`khai execution target history OWNER`, retrieve the result with
`khai execution target get OWNER ARTIFACT_ID DEST` and compare its SHA-256. Repeat on
the GPU using the CPU artifact as input under `/inputs`. Verify a rejected approval cannot
execute, a nonzero exit publishes no artifacts and cancellation removes the sandbox. Test
worker disconnection and restart before relying on recovery.

### Optional local hardware probe

The default SDK tests simulate OpenShell service responses. For a live check, use a dedicated
idle worker with no other scheduler or KHAI worker active. Run from `tao-core/khai` in the
test environment with the OpenShell SDK installed. The probe uses the local OpenShell service
and pytest's temporary directory for disposable state. Confirm that the driver can see this
directory. Set only the images you intend to test.

~~~sh
export KHAI_TEST_OPENSHELL_TARGET_CPU_IMAGE='registry.example/pytorch@sha256:<pytorch-digest>'
export KHAI_TEST_OPENSHELL_TARGET_GPU_IMAGE='registry.example/deploy@sha256:<deploy-digest>'
export KHAI_TEST_GPU_INDEX=2
export KHAI_TEST_GPU_UUID=GPU-11111111-2222-3333-4444-555555555555
python -m pytest -q -rs tests/integrations/integration/test_openshell_target_runtime.py -k live_target_probe
~~~

Each selected image runs once with the dedicated runtime and once with the shared CPU
or GPU runtime. To exercise only the new path use `-k 'live_target_probe and shared'`.
Each test launches and deletes one sandbox and verifies the fixed probe result.
It bypasses worker enrollment and approval to check the local runtime in isolation. Verify
the gateway path separately with the reviewed run above.

## Limits and recovery

Each Project requests 4 CPU cores, 24 GiB RAM, 2 GiB shared memory and a 512 MiB temporary
filesystem. Commands have a 1 to 600 second deadline. Input and output transfer take extra
time. Each batch supports 16 files, up to 4 GiB per file and 8 GiB total. Limit stdout and
stderr to 16 MiB combined. KHAI retains only bounded previews.

The worker mounts `/inputs` and `/khai-command` read-only and `/work` read-write. Only a
confirmed supervisor exit followed by an explicit close and verified sandbox deletion can
release results. A restart can recover cleanup obligations, but an interrupted result
transfer needs a new review. If an outcome is uncertain, inspect the worker's Project and
OpenShell sandbox first. Look up the job ID from `khai execution target history OWNER`.
Search the compute journals for `target-probe-JOB_ID` and `target-job-JOB_ID` to identify
the preflight and workload Projects. Preserve the journals and GPU reservation until removal
is confirmed.
Use `khai execution target reconcile OWNER JOB_ID --confirmed-stopped` only after independent
verification. This command records a decision in the gateway ledger and cannot stop a worker.

Drain outstanding work before changing the inventory. Restart the gateway after any edit.
The inventory digest binds pending approvals to the exact file. Re-enroll changed worker
identities, images or GPU maps in a fresh worker root after reconciling the old installation.
