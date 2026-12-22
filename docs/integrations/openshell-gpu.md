# OpenShell GPU experiments

Use `KHAI_EXECUTION_MODE=openshell-gpu` for a dedicated GPU script worker, or the
[unified gateway](openshell-unified.md) for GPU scripts alongside CPU sessions or approved
target jobs. For [managed training](openshell-unified.md#managed-workflows), enroll a
separate Docker workflow worker in the unified gateway.

A user grants one session a worker, device and GPU time allowance. Each command gets a
fresh OpenShell sandbox. Only its private working folder persists. A script result
cannot establish a plan KPI.

## Deployment boundary

Use a dedicated test host, one tenant, one trusted worker service and an exclusive set of
physical GPUs. Do not schedule other workers, Docker jobs or SSH targets on the same devices.
Reservations cover one worker journal. No cluster scheduler or cross-service lock is involved.

- For experiments, the CLI, sandboxed KHAI gateway, worker and OpenShell Docker
  driver must see the approved directories on the same filesystem at identical absolute
  paths. Use the same non-root
  numeric UID and GID in the gateway, worker and images. For scripts the gateway work directory
  must be owned by that UID with mode `0700`. Keep credentials outside every workload mount.
- Give only trusted operators and the worker control of the worker's OpenShell service and
  default workspace. Use an independent service from the CPU worker. The GPU mode needs
  [OpenShell Docker driver configuration and bind mounts](https://docs.nvidia.com/openshell/v0.1.6/how-it-works/sandboxes/runtimes#docker-mounts).
  This disables driver resource admission and grants powerful host filesystem access to
  clients of that service. Never apply these settings to a shared or untrusted service.
- Preload trusted images by SHA-256 digest, including OpenShell's runtime images. Use a
  `sandbox` account and group, Python 3, an image working directory outside all mount
  destinations, CUDA driver access and `nvidia-smi`. The script image also needs Bash and
  PyTorch. Include no secrets.
- Require NVIDIA CDI entries named `nvidia.com/gpu=GPU-<full UUID>`. Compare
  `nvidia-ctk cdi list` with `nvidia-smi --query-gpu=index,uuid,name --format=csv,noheader`.
  Use the exact reported IDs and device order. The worker checks both host and sandbox.
  Verify a CUDA calculation on the host and in the pinned image before enrollment.
  A successful `nvidia-smi` query alone cannot establish that CUDA initializes. Check
  that the CDI entry exposes compute devices only. The sandbox rejects `/dev/dri`.
  MIG, devices lacking these tools and GPU-count-only selection are outside this profile.
  Do not assume an A100, H100, Thor or Jetson works without qualifying that host.
- [Check the kernel](openshell-unified.md#check-each-target-machine). Images must pass the
  startup and pre-execution probes, including hard Landlock policy, loopback-only networking,
  device nodes, CUDA UUIDs, mount identities and permissions, cgroup v2 limits and shared memory.
  The driver uses filesystem policy and a non-root account. The worker verifies protected
  system directories are unwritable. This differs from a read-only root filesystem.
  Host disk space needs a separate quota or dedicated filesystem.

On the dedicated worker service, configure the [Docker driver](https://docs.nvidia.com/openshell/v0.1.6/how-it-works/sandboxes/runtimes#docker-driver)
with these settings. The PID ceiling applies to the service.

~~~toml
[openshell]
version = 2

[openshell.gateway]
compute_driver = "docker"

[openshell.drivers.docker]
allow_driver_config = true
enable_bind_mounts = true
image_pull_policy = "never"
sandbox_pids_limit = 256

[openshell.drivers.docker.resource_admission]
enabled = false
~~~

## Configure a test deployment

Use fresh directories. The [gateway launcher](../../khai/scripts/sandbox.sh) can replace
an existing sandbox and its database. Keep the original installation separate. The worker
installer manages one service per account and checks for changes to the runtime binding.
Keep both peers on the same KHAI workspace ID and checkout revision.
Use [plain WebSockets](worker-protocol.md#worker-transport) only on loopback or an
isolated trusted network. Traffic is unencrypted and either peer can be impersonated.
For remote workers, set the listener address and the worker’s `KHAI_HOST` to the
gateway IP on the trusted network. Omit worker TLS paths and the certificate pin.

The following gateway settings enable experiments. Replace the UUID, paths and
image digests with actual values. Use the gateway's initial environment file.
Existing workspace settings in `KHAI_WORK_DIR/config.yaml` take precedence. In YAML, quote
the entire JSON value of `KHAI_GPU_MAP` as a single string.

~~~dotenv
KHAI_DEPLOY_MODE=openshell
KHAI_EXECUTION_MODE=openshell-gpu
KHAI_WORK_DIR=/srv/khai/gateway
KHAI_CV_ENABLED=false
KHAI_WORKER_TRANSPORT=ws
KHAI_WORKER_LISTENER_ENABLED=true
KHAI_WORKER_LISTENER_ADDRESS=127.0.0.1
KHAI_WORKER_LISTENER_PORT=2333
KHAI_GPU_WORKER_ID=gpu-1
KHAI_GPU_TARGET_ID=lab-1
KHAI_GPU_MAP={"2":"GPU-11111111-2222-3333-4444-555555555555"}
KHAI_EXECUTION_GPU_ROOT=/srv/khai/gateway/gpu-scripts
KHAI_EXECUTION_GPU_IMAGE=registry.example/pytorch@sha256:<script-image-digest>
~~~

Start the gateway through the [OpenShell launcher](../../OpenShell.md).
On the worker, use Python 3.11 or 3.12 and a running local OpenShell service. The installer
uses the pinned SDK and service release 0.1.6. Supply these environment variables before running setup from `tao-core`.

~~~sh
export KHAI_TARGET_ROOT="$HOME/khai-gpu-worker"
export KHAI_HOST=127.0.0.1 KHAI_HOST_PORT=2333
export KHAI_WORKER_TRANSPORT=ws
export KHAI_WORKER_RUNTIME=openshell-gpu
export KHAI_WORKER_ID=gpu-1 KHAI_TARGET_ID=lab-1
export KHAI_WORKER_GPU_MAP='{"2":"GPU-11111111-2222-3333-4444-555555555555"}'
export KHAI_WORKER_GPU_ROOT=/srv/khai/gateway/gpu-scripts
export KHAI_WORKER_IMAGE='registry.example/pytorch@sha256:<script-image-digest>'
~~~

Run the installer once the settings match.

~~~sh
bash khai/integrations/compute/scripts/setup_worker.sh
~~~

Without target roles the worker uses configuration version 4 and [registration version 9](worker-protocol.md#openshell-gpu-transport).
The gateway checks the exact index-to-UUID map, worker ID, target and scope.
State is bound to that inventory, approved images and roots. To change them, drain and
reconcile all Projects, then use a fresh worker root. Do not discard active journals.

## Add approved targets

Use the [unified gateway](openshell-unified.md) and a fresh worker root. In the
`khai.workers.v2` inventory, add `targets` to this worker's `capabilities` and configure
its architecture, environments and named routes. Keep `KHAI_WORKER_RUNTIME=openshell-gpu`,
the exact GPU map and the worker transport setting. Before setup set a separate JSON array matching
the routed target images, replacing the example digest.

~~~sh
export KHAI_WORKER_TARGET_IMAGES='["registry.example/deploy@sha256:<deploy-digest>"]'
~~~

This selects worker configuration version 6 and [registration version 11](worker-protocol.md#shared-openshell-listener).
Only `pytorch` needs a script image and root. For `targets` alone omit both and
follow the [target requirements](openshell-targets.md#prepare-a-qualification-deployment).
A reviewed job and a session command on the same worker share the device reservation.
An unconfirmed stop keeps the device reserved pending reconciliation.

## Run an experiment

~~~sh
khai session new --gpu-worker gpu-1 --gpu-device 2 --gpu-seconds 300 --show-commands
~~~

The grant triggers a separate PyTorch probe. Ask Intake to check `execution_environments`,
run a small tensor operation on `cuda:0` and retain a relative artifact such as `metrics.json`.
The selected GPU is visible as device zero in the experiment. Commands can run code already
in the approved image or files created in the private session directory. The supervisor
runs literal arguments directly. Host input mounts and CPU snapshots are disabled here.
The allowance bounds commands after the probe. A command may request 1 to 600 seconds,
limited by the remaining session grant. The worker requests 4 CPU cores, 24 GiB RAM,
2 GiB shared memory and a 512 MiB temporary filesystem. Use `khai session detach SESSION_ID`
to revoke the grant. A worker restart requires a fresh grant.

The worker checks the effective `nosuid` and `nodev` flags on the shared memory and
script scratch mounts inside the sandbox. Docker supplies these flags by default and
can reject them as explicit structured mount options. When OpenShell denies a process
group signal, the script supervisor kills the leader directly. The controller still
requires confirmed sandbox removal before releasing the GPU or publishing results.

## Verification and recovery

The portable tests exercise real TLS connections and the worker lifecycle with a simulated
OpenShell service. Run the opt-in smoke test from `tao-core/khai` only on an exclusive test GPU.
It runs a CUDA tensor calculation, times out a script with a background child and
checks cleanup in both cases. The test uses temporary private directories
and needs the test and sandbox extras, OpenSSL and a working GPU service.

~~~sh
KHAI_TEST_OPENSHELL_GPU_IMAGE="$KHAI_WORKER_IMAGE" \
KHAI_TEST_GPU_INDEX=2 KHAI_TEST_GPU_UUID=GPU-11111111-2222-3333-4444-555555555555 \
python -m pytest -q tests/integrations/integration/test_openshell_gpu.py::test_live_gpu_script
~~~

Before production use, verify concurrent work on disjoint GPUs, rejection of an overlapping
request, timeouts, cancellation, storage permissions and recovery
after a worker or service interruption. Check both the output and the absence of leaked
sandboxes. An unconfirmed exit is unknown. A lost reply never authorizes a replay. Keep
the affected devices reserved until the original sandbox's deletion is confirmed. Preserve
the worker journals and any `.active-gpu-*` markers for reconciliation.
