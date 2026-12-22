# OpenShell CPU execution

A sandboxed KHAI
gateway sends one command at a time. The worker creates a fresh OpenShell sandbox, runs the
command and verifies deletion before KHAI returns a normal result.

For CPU sessions alongside GPU and target work, use the [unified gateway](openshell-unified.md).
Its version 2 inventory can assign CPU sessions and approved CPU targets to one worker.
For a dedicated CPU gateway, choose one setting with `KHAI_EXECUTION_MODE=openshell-cpu`.

| `KHAI_CPU_WORKSPACE` | Behavior |
| --- | --- |
| `disposable` (default) | Two tools for self-contained commands. Empty directory each time. The entire encoded command including metadata fits in 12 KiB. |
| `session` | The same two tools plus private files, project review and managed processes. Run existing scripts from a snapshot and generate or change scripts in the working copy. |

| Intake tool | Input example |
| --- | --- |
| `exec_python` | `{"script":"print(sum(range(11)))"}` |
| `exec_bash` | `{"script":"printf 'hello'"}` |
| `exec_bash` | `{"argv":["printf","%s","$HOME"]}` prints a literal `$HOME` |

Choose one input for `exec_bash`. Use `script` for shell syntax or `argv` to run an
executable directly without shell expansion. In session mode, pass `project` alone
for import or export, or `process` alone for a running command.

Timeouts range from 1 to 600 seconds. The worker captures the beginning and end of each
stream and stops trusting the execution if combined output exceeds 16 MiB. Each Project
executes one Job. Include the time to stage and capture a session workspace in the timeout.

The gateway rejects CPU mode combined with CV, local GPU scripts, SSH targets or local
cgroup settings. [GPU experiments](openshell-gpu.md) use a separate
GPU mode. CPU mode never switches to another execution provider automatically.

## Run a project in a CPU session

Use the [test installation](#configure-a-test-installation) below with
`KHAI_CPU_WORKSPACE=session`. Update both the gateway and worker from this checkout.
The CLI and gateway must use the same non-root account and see the same private
`KHAI_WORK_DIR` at the same absolute path, with mode `0700`. Use a dedicated directory.
An existing shared CV directory will fail this check.

In an interactive chat, mention a small project or enter `/attach ~/project/check.py`
and choose `s` when offered. A single-file snapshot exposes only that file under its
original name. A directory snapshot includes eligible text files in its subdirectories.
See [terminal consent](openshell-unified.md#share-local-files-in-chat) for the choices.

To grant a project directory before starting chat, run this on the CLI host.

~~~sh
khai session new --snapshot /absolute/path/to/project --show-commands
~~~

For a project with a failing Python test, try this request.

> Copy input 0, run python3 -B project/check.py and inspect the failure. Fix the private
> copy with Python. Export a patch and verify it with ["python3", "-B", "check.py"].
> Show me the exit status and export ID.

The CLI reports exclusions. A session accepts up to eight snapshots in total,
including repeated `--snapshot` arguments and later attachments. The CLI reads supported
UTF-8 files, up to 1 MiB per file, preserving the executable bit. Hidden and sensitive names,
links, binary files and special files are excluded. These filters cannot identify every
secret. Inspect the project before sharing it. The CLI writes a locked, one-use grant to the
private gateway directory. The gateway claims it within 60 seconds and removes it. Normal CLI
exit removes an unclaimed grant. A crash before the claim can leave private data in an expired
`.khai-inputs-*.json` file. Protect the directory and review stale files after a crash.

The worker restores read-only copies under `/sandbox/inputs/0`, `/sandbox/inputs/1`
and so on. Scripts can read the paths from `KHAI_INPUTS_JSON`. Later attachments
preserve existing indexes and the working copy. Host edits never refresh a snapshot.
A session without `--snapshot` starts empty and can still generate and run code.

- For [project work](code-sandbox.md#edit-a-private-project-and-export-a-patch), call
  `exec_bash` with only `{"project":{"input_index":0}}` to create `/sandbox/work/project/`.
  Inspect with `list_files`, `search_files` or `read_file`. Edit under `project/` using
  ordinary Python or Bash scripts. Pass the copy's `provenance_id` to `exec_bash` as
  `{"project":{"base_id":"<copy ID>"}}` to export the patch. KHAI stores the full patch
  up to 512 KiB and sends a preview to the model.
- Inspect granted source with the file tools. Use `exec_python` for static code analysis
  and [numerical checks](code-sandbox.md#compare-numerical-results).
- To [monitor a long command](code-sandbox.md#manage-a-process-within-one-turn), add
  `request_id` and optionally `yield_ms` to `exec_python` or `exec_bash`. Follow the
  returned handle using `exec_bash` with only `process` in the same Intake turn.
  A live process owns the workspace until it finishes or stops.
- Files persist across calls and chat turns, including `/exit` and resume while the gateway
  stays running. The gateway holds up to 16 private working copies in memory. A gateway restart,
  session deletion or `khai session detach SESSION_ID` discards the working copy and inputs.
  Saved patches and chat history survive detach. Review a patch before applying it.

~~~sh
khai session diff SESSION_ID EXPORT_ID > proposed.patch
khai session apply SESSION_ID EXPORT_ID --project /absolute/path/to/project
~~~

The second command requires an eligible export with `review_expires_at` and
[terminal approval](code-sandbox.md#apply-a-reviewed-patch-to-the-original).
It checks the original directory identity and contents again. Editing a private copy never
writes back automatically.

Each working copy and the combined input snapshot have separate limits of 8 MiB of encoded
JSON and 4,096 entries including directories. Base64 encoding leaves about 6 MiB of file
contents before names and metadata. The working copy supports regular binary files and
empty directories. Avoid links, FIFOs, sockets and oversized files. Session scripts are
bounded at 512 KiB, literal arguments at 64 KiB including terminators and the complete
encoded command at 1 MiB. Tool schemas can impose smaller limits.

After a confirmed normal exit, including a nonzero script exit, the gateway accepts the
new working copy only when the worker has confirmed deletion. Timeouts, interrupted
execution and failed capture can reset the workspace and revoke its inputs. Exit codes
124 and 125 are reserved for possible timeout and supervisor failure. Unconfirmed deletion
quarantines the session. Stop and reconcile any unknown outcome before trying again.

## Deployment boundaries

- **KHAI gateway.** Launch with [the OpenShell launcher](../../khai/scripts/sandbox.sh).
  The launcher renders and checks `hard_requirement` before exposing the ports. The gateway
  CLI verifies the sandbox account, seccomp, no-new-privileges and zero effective capabilities.
  Treat the host launcher and operator as trusted.
  Keep the gateway's private state away from the worker and all scripts.
- **Worker host.** Use a dedicated account and local OpenShell service with exclusive control
  of its default workspace. For sessions alone keep host bind mounts disabled and resource
  admission enabled. [Adding targets](#add-approved-cpu-targets) changes the driver requirements.
  The KHAI gateway's existing OpenShell setup uses a host bind override. Give the worker
  a separate OpenShell service even if both machines are the same physical host.
- **Worker sandbox.** Preload a trusted digest-pinned Linux image. It needs Python 3 with
  the standard library, Bash, `true`, a non-root `sandbox` user and group, and a writable
  `/sandbox`. Do not bake credentials or user data into the image. Configure the worker
  OpenShell Docker driver with `image_pull_policy = "never"` and `sandbox_pids_limit` at most
  2048. Preload the required runtime images too. See [OpenShell driver configuration](https://docs.nvidia.com/openshell/v0.1.6/how-it-works/gateways/configuration).
  The SDK cannot independently attest to the daemon's cache policy.
- **Connection.** Use [plain WebSockets](worker-protocol.md#worker-transport) only on
  loopback or an isolated trusted network. The listener checks worker ID, target ID and scope.
  Traffic is unencrypted and either peer can be impersonated. The dedicated listener grants
  no storage or model keys.

## Configure a test installation

Run the [kernel check](openshell-unified.md#check-each-target-machine) on both hosts.
Use a fresh gateway workspace and a fresh worker root. The installer manages one worker
service per Linux account. Do not point it at an existing Docker worker's state.

Set the following in `khai/.env` for a fresh gateway. Replace example paths and the
image digest. For `ws`, omit worker TLS paths and the certificate pin on both ends.

~~~dotenv
KHAI_DEPLOY_MODE=openshell
KHAI_EXECUTION_MODE=openshell-cpu
KHAI_CPU_WORKSPACE=session
KHAI_CV_ENABLED=false
KHAI_WORKER_TRANSPORT=ws
KHAI_WORKER_LISTENER_ENABLED=true
KHAI_WORKER_LISTENER_ADDRESS=127.0.0.1
KHAI_WORKER_LISTENER_PORT=2333
KHAI_WORK_DIR=/srv/khai/gateway
KHAI_CPU_WORKER_ID=cpu-1
KHAI_CPU_TARGET_ID=cpu-test
KHAI_CPU_IMAGE=registry.example/khai-cpu@sha256:<image-digest>
~~~

The example uses a local worker. For remote use, set the forwarded listener address and
the worker's `KHAI_HOST` to the gateway IP on the trusted network. Keep the
same workspace ID on both ends. Start the gateway through the existing [OpenShell setup](../../OpenShell.md).
The launcher needs PyYAML in the checkout environment or host Python. Saved settings in
`KHAI_WORK_DIR/config.yaml` take precedence after the first run. **Creating a replacement
gateway sandbox removes its database.** Use a separate test installation.

On the worker, use Python 3.11 or 3.12 and an active local OpenShell service. Run the
[worker installer](../../khai/integrations/compute/scripts/setup_worker.sh) from the
`tao-core` root. Supply the same pinned image that the gateway expects.

~~~sh
export KHAI_TARGET_ROOT="$HOME/khai-cpu-worker"
export KHAI_HOST=127.0.0.1 KHAI_HOST_PORT=2333
export KHAI_WORKER_TRANSPORT=ws
export KHAI_WORKER_ID=cpu-1 KHAI_TARGET_ID=cpu-test
export KHAI_WORKER_RUNTIME=openshell
export KHAI_WORKER_IMAGE='registry.example/khai-cpu@sha256:<image-digest>'
bash khai/integrations/compute/scripts/setup_worker.sh
~~~

For CPU sessions the installer writes `worker.json` version 3. The pinned OpenShell SDK
is 0.1.6. [Registration schema 8](worker-protocol.md#shared-openshell-listener) identifies
a worker without target roles. The first Project checks the loaded policy, image and runtime limits.

## Add approved CPU targets

For a [unified deployment](openshell-unified.md), enroll the worker in `khai.workers.v2`
with `"capabilities": ["scratch", "targets"]`. Keep `KHAI_WORKER_RUNTIME=openshell` and
`KHAI_WORKER_IMAGE` for the session image. Configure the worker's target architecture,
environments and CPU routes in the inventory. Set this additional worker variable before
running setup in a fresh root, replacing the example digest.

~~~sh
export KHAI_WORKER_TARGET_IMAGES='["registry.example/export@sha256:<export-digest>"]'
~~~

The worker now uses configuration version 6 and [registration version 11](worker-protocol.md#shared-openshell-listener).
The approved target images must match the worker's routed environments exactly. For a
CPU worker with only `targets`, omit `scratch` and `image` from the gateway entry. Setup
still requires a local `KHAI_WORKER_IMAGE`. The gateway offers no session route to that worker.

Follow the [target driver requirements](openshell-targets.md#prepare-a-qualification-deployment).
The driver must allow the worker to bind its private staging directories for target Jobs.
CPU session Jobs still accept no mounts. The two workloads have separate private streams.
Only declared target inputs and outputs cross the target stream. The default capacity is
one active Project across both roles.

## Execution and recovery

1. Intake submits a Project and Job over [the registered connection](worker-protocol.md#openshell-cpu-transport).
   The command stays in gateway memory until the call settles. The compute journals reference
   its digest. Returned output can still contain private data, so protect the journals.
2. The worker records a unique name before creation and checks the returned ID and labels.
   It verifies the effective OpenShell policy, resource settings and CPU profile again before
   launch. A probe checks the sandbox user, writable directory, CPU, memory, process caps,
   absence of GPU device files and KHAI's Landlock and seccomp launcher.
3. The worker observes the exit through the SDK stream. Only the worker writes the result
   frame and records the exit after logging that frame. A missing exit event leaves the Job
   unknown. The worker cancels its Project without replay. An idle Project is reaped on worker
   restart or after 120 seconds without active work.
4. Stop intent is durable. Cleanup verifies the original sandbox ID. A changed identity
   blocks removal. An ambiguous create or delete may require operator reconciliation.
   If cleanup stays uncertain, inspect the worker journals and OpenShell service for that
   exact Project. Preserve the state directory and avoid resubmission until reconciled.

## Verification

From `tao-core/khai` in a test environment with the apps, test and sandbox extras, run the
following. These tests use generated test certificates, real WebSockets and SQLite, a
scripted model endpoint and simulated OpenShell service responses.

~~~sh
python -m pytest -q tests/apps/test_openshell_cpu.py tests/apps/test_cpu_snapshots.py \
  tests/harness/unit/test_cpu_workspace.py tests/integrations/unit/test_cpu_session.py \
  tests/integrations/integration/test_cpu_channel.py tests/integrations/integration/test_openshell_cpu.py \
  tests/integrations/integration/test_cpu_workspace.py
~~~

To run the live worker check, use a dedicated service with the approved image cached.

~~~sh
KHAI_TEST_OPENSHELL_CPU_IMAGE="$KHAI_WORKER_IMAGE" python -m pytest -q tests/integrations/integration/test_openshell_cpu.py::test_live_worker
KHAI_TEST_OPENSHELL_CPU_IMAGE="$KHAI_WORKER_IMAGE" python -m pytest -s -q tests/integrations/integration/test_cpu_workspace.py::test_live_session
~~~

These checks launch a worker in the test process and exercise Python, Bash, literal
arguments, workspace isolation and deletion. The session test prints first and repeat
latencies and checks the complete 512 KiB stream. Separately verify an actual gateway and
installed worker, interrupt a running command, restart the worker and check for duplicate
execution and orphan sandboxes. These live checks are required before production rollout.
