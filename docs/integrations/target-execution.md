# Approved execution on CPU and GPU workers

For an OpenShell deployment, use [registered targets](openshell-targets.md). They share the
Intake tools, approval ledger and artifact commands described here. They use a v3 inventory
and require fresh approvals. Drain or reconcile outstanding SSH jobs before migration.

## Legacy SSH deployment

Intake can send a reviewed job to a trusted Linux worker over SSH. A fresh offline Docker
container runs the workload. A remote job cannot read the user's scratch directory or another
job's outputs unless they are supplied as inputs. Existing [scratch](code-sandbox.md) and
[local PyTorch](gpu-scripts.md) sessions retain their own interfaces and permission rules.

## Choose the worker and the target

Use [this example targets.json](../../khai/examples/optimization/targets.json) for
`khai.targets.v2`. It defines a CPU target, an A100, two H100s on the same server, a Jetson
Thor and a Jetson Orin. Replace the hosts, architectures and image digests before use.

- A **worker** names one SSH destination and its host architecture. Its `environments`
  map profile names to locally provisioned, digest-pinned images. A profile such as
  `khai-deploy` can resolve to different images on x86 and Jetson.
- A **target** selects one worker, a `resource` of `cpu` or `gpu` and an ordered list of
  1–16 distinct allowed `environments`. The first is the default. A CPU target omits
  `device` or sets it to null. A GPU target requires a physical `device` index from 0–255.
  The same worker program handles both resources and all platforms.
- The optional GPU selector `gpu_type` matches words in the CUDA device name, ignoring case.
  Check the actual name reported by the board. If it differs from the board's marketing
  name, use the driver's name or omit the selector. Verify the device and compatible image
  on every Jetson. The target ID alone cannot identify a GPU.
- Worker, target and profile names start with a lowercase letter or digit. Use up to 64
  lowercase letters, digits, hyphens or underscores. Target IDs `scratch` and `pytorch` are
  reserved. Keep each file under 64 KiB. Use one canonical hostname for all references to
  a machine so GPU reservations cover every account, target and profile on it.

### Existing installations

The original `khai.targets.v1` inventory remains supported with `host_cpu`, `host_gpu` and
`edge_gpu`. Each uses one host, architecture, image and device. Both GPU names use the
same launcher. With v2 you may explicitly configure these IDs as compatible aliases.
Configure the desired resource on each alias and grant it only the required profiles.

Before upgrading, stop new work, confirm active jobs have finished and back up the target
directory including its state. Update the worker package first, then the gateway and CLI.
The job ledger migrates automatically. Changing an approved destination, schema, image,
profile or SSH trust set requires fresh approval. Restart the gateway after editing the
inventory so Intake sees the new tool choices. The CLI reads the file on each invocation.

## Operator setup

Use a trusted single-user gateway with /usr/bin/ssh and a dedicated worker account on each
destination. Install this checkout's KHAI package and dependencies in the Python environment
that the worker's noninteractive `python3 -I` uses. Verify that the installed module is
importable with isolated mode. The command run by SSH is fixed.

```sh
python3 -I -c "import khai.integrations.sandbox.target_worker"
```

Use a non-root account with a nonzero group ID and access to the local Docker daemon at
`/var/run/docker.sock`. Docker access is privileged. Use dedicated workers, a dedicated
SSH key and a restricted authorized key on the worker. One suitable authorized key prefix is
`restrict,command="python3 -I -m khai.integrations.sandbox.target_worker"`. Provision the image
locally by digest. It needs Python 3, Bash for shell scripts, the required tools, no Docker
VOLUME declarations and a compatible UID. GPU targets additionally need GPU passthrough
and the CUDA driver. Verify the machine uses cgroup v2 and can enforce the container limits.

Set up a private directory owned by the gateway user with mode 0700. Keep it outside any
project, sandbox grants, shared mounts and GPU scratch. Provide three ordinary private files
with mode 0600, no symlinks or hard links. The gateway needs write access for the ledger
and temporary copies of the reviewed host keys. The SSH client uses the dedicated `identity` file
for unattended authentication and verifies the server key against `known_hosts`. Obtain those
host keys from a trusted administrator. The client ignores SSH configuration and agents,
uses port 22, and disables forwarding. Never place credentials inside `targets.json`.

Copy the [v2 example](../../khai/examples/optimization/targets.json) into the directory
as `targets.json` and edit it. Keep only the workers and targets you intend to expose.
Use separate devices for local scripts and target jobs to prevent contention across
execution systems. Use a local filesystem that supports file locking for the job ledger.

Set the following variables for the gateway and in the operator's shell. For an existing
workspace also update `systemconfig` in `config.yaml` and restart. Use mode `targets` to
provide only remote execution or `scratch` to also allow the applicable local sandbox.
Omitting the root in scratch mode preserves legacy behavior. No target runs in `auto` or `off`.

```sh
export KHAI_EXECUTION_MODE=targets
export KHAI_EXECUTION_TARGET_ROOT=/absolute/private/targets
khai execution target probe
khai execution target probe --target thor-0 --environment khai-deploy
```

A successful probe reports `available`, the requested image and device, architecture,
packages, CUDA and tool versions. Check every target separately. The worker checks CUDA through
the driver, so a deploy image can omit PyTorch. Each approved job repeats preflight. Missing
optional packages or tool versions must be handled by the workflow. There is no automatic
installation, image pull, SSH host enrollment or fallback to another target.

## Run a job

Call `execution_environments` for the session's `owner` and `targets`. With a v2 inventory,
the tool lists up to eight default profiles per page without starting SSH jobs. Pass
`next_cursor` as `cursor` for the next page. To inspect a different profile, choose one
from the target's `environments` list and pass both `target` and `environment`.

[Discovery](../harness/code-execution.md#environment-discovery) reuses recent runtime
checks. If `readiness` is `unknown`, `available: false` means the profile still needs a
check. Use `{"target":"h100-0","environment":"khai-pytorch","refresh":true}` for a
live check of that profile. Omit `environment` for the default. The operator command
`khai execution target probe` always runs a live check. No probe reserves the device for a future job.
Legacy v1 discovery continues to probe directly.

The owner is a hash of the trusted session scope. To import a local file, use
`khai execution target put OWNER PATH`. Review the file before making it available to the
specified session. The result includes a 64-character SHA-256 artifact ID.

To request review, send the exact job with `target` and no `approval_id` to `exec_python`
or `exec_bash`. The tool and program field determine the interpreter. For example,
send this CPU calculation to `exec_python`.

```json
{
  "target": "cpu-prep",
  "environment": "khai-pytorch",
  "script": "from pathlib import Path\nPath('test.bin').write_bytes(bytes(range(256)))",
  "artifacts": ["test.bin"],
  "timeout_seconds": 30
}
```

For v2 requests the gateway runs a fixed capability probe before requesting approval.
The response contains `state: pending`, `approval_id` and `manifest_sha256`. The submitted
program runs only on a separate launch after approval. For GPUs, check the observed CUDA name,
compute capability and UUID when available. On launch the gateway rechecks the device
and the container verifies its identity before starting the program. If the driver supplies
no UUID, identity checks rely on the host, index, name and compute capability.

Review the complete JSON on the gateway machine.
Check the owner, destination, pinned image, source or arguments, every input hash, outputs and
time limit. Review generated source and library provenance as well as the top-level command.
For a source artifact, export the reviewed ID to a new file using `get` before approving.

```sh
khai execution target review ID
khai execution target approve ID --manifest-sha256 REVIEWED_SHA256
```

To reject use `khai execution target deny ID`. Only the local operator can decide. Neither a
chat response nor previous GPU permission can grant approval. After approval, the agent calls
`exec_bash` with `{"approval_id":"ID"}` using the actual 32-character ID. This reopens
the reviewed job privately and consumes its authorization once, even across turns. The
worker keeps the reviewed interpreter, including Python. An ID-only call cannot override
any field. The explicit forms below also require the same approved values.

| Tool | Program field | Execution |
| --- | --- | --- |
| `exec_python` | `script` | Python 3 in isolated mode |
| `exec_bash` | `script` | Bash without startup files |
| `exec_bash` | `argv` | Literal executable and argument vector with no shell expansion |

Ordinary calls wait for completion. For [a managed launch](code-sandbox.md#manage-a-process-within-one-turn),
add a fresh `request_id` after approval. For example, call `exec_bash` with
`{"approval_id":"ID","request_id":"trial-h100-0","yield_ms":0}` to get a handle.
Pass only `process` to `exec_bash` to list, read or stop jobs in the same turn.
Keep `request_id` and `yield_ms` out of review requests.

On v2, jobs on different named devices can overlap. Each needs its own approval and
request ID. The turn can manage one active job per named target and cannot overlap
these jobs with legacy or local processes. Keep shared resources idle for timing comparisons.

For an explicit launch omit `interpreter` and add `approval_id`. With `exec_bash`,
supply exactly one of `script` or `argv`. A direct command might use
`"argv":["trtexec","--staticPlugins=/inputs/kernel.so","--help"]`. A help message alone
cannot establish that a plugin executes correctly. Test its outputs against reference tensors.

A subsequent job can pass `{"inputs":{"data/test.bin":"ARTIFACT_SHA256"}}` with its other
fields. The worker mounts that file at `/inputs/data/test.bin`. Relative outputs come from
`/work`. The approved command can generate scripts, compile libraries or load an export hook
from a declared input. Only load model-supplied code inside the approved worker. Every job
needs its own approval, including tests that load a previously built library.

```sh
khai execution target history OWNER --limit 20
khai execution target get OWNER ARTIFACT_ID NEW_DESTINATION
```

Job history is private and includes full reviewed commands, version and artifact evidence.
Ordinary script provenance keeps command hashes. A job's exit status, cleanup and artifact
publication are separate checks. Only use published IDs from a successful job. An invalid
file or transfer failure prevents the batch from being delivered. Treat artifacts as
untrusted data. Keep operator state backed up and monitor disk usage.

## Limits and recovery

- Commands accept up to 200,000 UTF-8 bytes. The worker timeout is 1–600 seconds, default
  300. Startup, probes, transfer and cleanup take additional time. Agent deadlines can end a
  call earlier. Each stream keeps a 4 KiB head and tail. More than 16 MiB combined stops a job.
- Allow at most 16 paths per direction, 4 GiB per file and 8 GiB per batch. Use simple
  relative names without hidden components. The worker and gateway verify SHA-256 in transit.
  The session's target artifact store is separate from legacy PyTorch session artifacts.
- Containers run unprivileged with a read-only root, no network, dropped capabilities, four
  CPU cores, 24 GiB RAM, 256 processes, 512 MiB temporary memory and 2 GiB shared memory.
  Worker scratch is under `/tmp` on the worker host. Provide disk quotas and allow executable
  mappings on that filesystem for library tests. There is no total session storage quota.
- One target job at a time can reserve a physical GPU. The gateway coordinates probes and
  job admission by hostname and device index. The Docker daemon also reserves that index
  through the container name. A running or unresolved job blocks every alias of its GPU.
  This reservation does not cover unrelated GPU clients. Triggering a worker disconnect
  closes its input and requests cancellation. The worker removes the exact container by ID.
- If terminal cleanup is uncertain, the journal blocks new requests for that owner and target.
  Inspect the remote worker and history, including any `khai-target-gpu-N` or
  `khai-target-cpu-JOB_ID` container. Only after independently confirming termination use
  `khai execution target reconcile OWNER JOB_ID --confirmed-stopped`. This records a human
  confirmation. It does not kill a process, recover lost output or reuse an approval.

## Verification

Run the [live checks](../../khai/tests/integrations/contract/test_target_worker_live.py)
on the respective worker from the `khai` directory with a cached digest-pinned image.

```sh
python -m pytest -q tests/integrations/contract/test_target_worker_live.py -rs
```

The opt-in variables are `KHAI_TEST_TARGET_IMAGE` for CPU, `KHAI_TEST_GPU_IMAGE` for CUDA
and `KHAI_TEST_THOR_IMAGE` for a Thor build and bitwise comparison of three WMMA variants.
Exercise the full SSH path with the operator probe and reviewed job above before running
a model. See the [model optimization design](../harness/model-optimization.md) for the
separate workflow and scientific checks.
