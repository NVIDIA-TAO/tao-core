# Code sandbox

Agents run the scripts they write (the harness `exec_bash` and `exec_python` tools) through the khai.core `CodeSandbox` (`core/interfaces/sandbox.py`). The default workflow configuration uses these three implementations. For standalone
scripts and enrolled workers see [Choose an execution mode](#choose-an-execution-mode).

- **For a gateway on the host:** `OpenShellSandbox` (`khai/integrations/sandbox/openshell.py`) creates NVIDIA OpenShell sandboxes with the OpenShell Python SDK. This is an optional part of the install: see [Turn it on](#turn-it-on-for-a-gateway-on-the-host).
- **For a gateway in an OpenShell sandbox:** `LocalSandbox` (`local.py`) runs each script in place, as a child of the gateway. A gateway in a sandbox may not create sandboxes: the only OpenShell credential that could is an admin bundle able to bind-mount any host path, which would let code in the sandbox escape it. See [In place](#in-place).
- **On a GPU worker:** `WorkerSandbox` (khai.harness `workflow/steps/worker_sandbox.py`) sends each script to a worker, which runs it in an OpenShell sandbox with GPUs. It is only for the agent of a workflow step whose card says `sandbox: gpu`. This is optional too: see [Turn it on for a GPU worker](#turn-it-on-for-a-gpu-worker) and [On a GPU worker](#on-a-gpu-worker).

In these three implementations, the launcher `confine.py` narrows each script before it starts, and ends what it leaves running ([The launcher](#the-launcher)). All of them return the same results (`exit_code`, `stopped`, `stdout`, `stderr`, `truncated`), keep each owner's files between scripts and keep only the start and end of each output stream.

The agents that talk about plans (Intake, the CV agent and the plan supervisor) share the gateway's sandboxes, one for each owner. The agent of a [workflow step](../harness/agent-steps.md) gets [one of its own](#a-sandbox-for-one-piece-of-work).

## Turn it on for a gateway on the host

Without these steps the gateway runs as before, and its agents have no `exec_bash`, `exec_python` or `run-code` skill. It says at start what is missing: `Agents run no scripts: ...`.

1. Install OpenShell on the gateway's machine, for the account that runs the gateway: `khai/scripts/install_openshell.sh` (release 0.1.6; it needs Docker, and `sudo` for the package).
2. Let OpenShell mount host folders into sandboxes: write `~/.config/openshell/gateway.toml` exactly as in step 1 of [Steps under OpenShell](../../Knowledge.md#steps-under-openshell) (`allow_driver_config`, `enable_bind_mounts`, and `resource_admission` off). The agents' sandboxes mount the datasets and the plans' folders read-only. OpenShell calls this an unsafe operator override, because every sandbox of that OpenShell gateway may then mount host folders.
3. Install the SDK, the extra `sandbox`, into the gateway's environment (Python 3.11 or later). In `khai/`: `uv sync --locked --inexact --extra apps --extra sandbox`, or `.venv/bin/python -m pip install -e '.[apps,sandbox]'`.
4. Restart the gateway.

The factory (`_plan_sandbox`) then builds the sandbox when `KHAI_WORK_DIR` is set, the gateway runs on the host (`KHAI_DEPLOY_MODE` unset or `host`) and this machine has both the SDK and an active OpenShell gateway in `~/.config/openshell` (`openshell.missing()`). Whether OpenShell answers is seen when it is used: a script then fails with `sandbox_unavailable` and the reason, and the gateway runs on.

The SDK is pinned to one version, that of `scripts/install_openshell.sh`, because KHAI builds each sandbox's spec from types that are private to the SDK. It is in no other extra and not in the `dev` group, which `uv sync` always installs: whoever installs it decides that agents run scripts on the host. The tests in `tests/integrations/unit/test_openshell_sandbox.py` are skipped without it.

## Turn it on for a GPU worker

**There is no switch.** Each time the worker service starts, it looks at its machine, and tells the gateway that it can run the scripts of agents, or why not:

| It needs | How it checks |
| --- | --- |
| Linux 6.2 or later | It asks the kernel for its Landlock version |
| The OpenShell SDK | The setup installs it with Python 3.11 or later |
| An OpenShell gateway of the account that runs the worker | It looks in `~/.config/openshell`, then asks the gateway whether it is well. It waits up to 60 seconds, because OpenShell may start after the worker |
| Docker 28 or later | It asks Docker for its version |
| NVIDIA's CDI devices in Docker | It asks Docker for its devices. Docker 28.0 and 28.1 do not list them, so there the first sandbox shows it |

It makes no sandbox for this. So it does not see whether CUDA starts in one, and whether OpenShell may mount folders (`gateway.toml`): step 5 below tests that. `khai worker list` shows the result of each worker (`SANDBOX`), with the reason for a `no`. **So whoever installs OpenShell for the account of a worker decides that agents may run scripts there.**

Only an agent step with `sandbox: gpu` on its card needs this. All other steps run on a worker without it, and none of KHAI's own skills needs it so far.

**This was not tried in a real OpenShell sandbox yet.** Step 5 below is that test. What was tried is under [Limitations](#limitations).

1. **The machine** has Linux 6.2 or later (Ubuntu 24.04 does), Python 3.11 or 3.12 for the worker (`KHAI_PYTHON`), and Docker 28 or later with NVIDIA's CDI devices: `nvidia-ctk cdi list` must show `nvidia.com/gpu=0` and so on.
2. **OpenShell**, installed for the account that runs the worker: `khai/scripts/install_openshell.sh`, and `~/.config/openshell/gateway.toml` as in step 1 of [Steps under OpenShell](../../Knowledge.md#steps-under-openshell). When the CDI devices came later than OpenShell, restart it (`systemctl --user restart openshell-gateway`). OpenShell is a service of the user. The worker also runs while nobody is logged in, so OpenShell must too: `loginctl enable-linger`.
3. **An image** with bash, python3, PyTorch with CUDA, and everything else that the scripts import, because they cannot download anything. Its WORKDIR must be `/`. KHAI's own images do not qualify as they are. An image that only lacks the right WORKDIR needs two lines:

   ```dockerfile
   FROM <an image with PyTorch and CUDA>
   WORKDIR /
   ```

   Push it to a registry. Then give it a name under `images` in the front matter of the master skill (see [Say where the image is](../harness/add-your-own.md#5-say-where-the-image-is)).
4. **Restart the worker service** (`sudo systemctl restart "khai-worker-$(id -un).service"`), so that it looks again. A new worker needs only its setup ([Installing a worker](compute.md#installing-a-worker)): at its end, the line `agents` says whether the worker may run scripts, or what is missing.
5. **Check it**, as the account that runs the worker, with a GPU that nothing uses:

   ```sh
   docker pull <image>@sha256:<digest>
   "$KHAI_TARGET_ROOT/venv/bin/python" -m khai.integrations.compute.workers.sandbox_check \
     <image>@sha256:<digest> --gpus 0
   ```

   It makes a sandbox with the worker's own code, lets a script compute on the GPU with PyTorch, brings a file in and one out, and deletes the sandbox. It needs no gateway and no plan. At its end it says `Agents can run scripts here`, or why not.

A worker that cannot run scripts says why in its log, and tells the gateway each time it registers. Its other work goes on. An agent step then waits for a worker that can, and the plan's status says so.

## Sandboxes

This part is about the sandboxes of a gateway on the host. Those of a worker are made the same way; what is different there is in [On a GPU worker](#on-a-gpu-worker).

- **One per owner.** An owner's first script creates its sandbox from `OpenShellSandboxSettings.image` (`KHAI_EXEC_IMAGE`, default `python:3.12-slim-bookworm`), and its next scripts reuse it, so files in `/sandbox` (the working folder) and `/tmp` persist between scripts and between the owner's agents. A sandbox lives until the gateway closes it.
- **Policy.** No network policy, so no egress. It reads the system folders (`/bin`, `/usr`, `/lib`, `/opt`, `/proc`, `/etc`, ...) and the `read_only` folders, which are bind-mounted read-only at their host paths. It writes only `/sandbox`, `/tmp`, `/dev/shm` and `/dev/null`. Landlock is `best_effort`. Each sandbox is limited to `cpu` (2) and `memory` (4Gi). It has no GPU, also when its image or Docker's setup would give it all of them (`NVIDIA_VISIBLE_DEVICES=void`).
- **The user.** Scripts run with the user and group number of the gateway (`process.run_as_user`, `run_as_group`), because the gateway keeps many files for itself alone, such as the inputs of a workflow step. OpenShell runs nothing as root, so for a gateway of root the image says who the user is.
- **The image** must have bash and python3, and a WORKDIR the sandbox user can use: an image whose WORKDIR is a root-owned folder fails with `WorkspaceValidationFailed`. The gear images (`tao-pytorch`, `tao-deploy`, `tao-data-services`) do not qualify as they are.
- **Labels.** Each sandbox is labelled `app=khai-exec`, its site (`site`, a hash of `KHAI_WORK_DIR`), the gateway's run id (`gateway`) and a hash of its owner (`owner`, never the owner's id itself). At start the gateway deletes, in a background thread, the sandboxes that an earlier gateway of the same site left (`reap`); `close` deletes its own, and one that is still being made as soon as it is there. So several KHAI gateways can share one OpenShell.
- **What it reads.** The read-only folders are the site's datasets and the plans' folders. The SDK finds the active OpenShell gateway, its endpoint and mTLS bundle, in `~/.config/openshell`.

## Scripts

- The script is sent on stdin (`bash -s --` or `python3 -`, with a run id as the last argument), run in `/sandbox` without a login shell, with `PYTHONUNBUFFERED=1` and `/sandbox` as its `HOME`. A script is at most 512 KiB (`script_too_large`), so the request stays under the gateway's limit of about 1 MiB.
- **Closed folders** are closed inside the sandbox. What is closed changes while a sandbox lives, and its mounts do not, so each script starts through [the launcher](#the-launcher): `python3 -I -c <the source of confine.py> RULES -- bash -s -- <run id>`. The rules name the folders of the sandbox and what is closed in them at that moment. The launcher needs the image's `python3` and Landlock on the kernel; without them no script runs (exit code 125, with the reason). OpenShell 0.1.6 takes at most 32 KiB for one argument, so about 250 closed folders; beyond that every script is refused.
- **Result.** `exit_code`, `stopped`, `stdout`, `stderr` and `truncated`. Only the first 4 KiB and last 4 KiB of each stream are kept (`HEAD_BYTES`, `TAIL_BYTES`), with `[... N bytes left out ...]` between them.
- **Stopping.** OpenShell stops waiting at the timeout (exit code 124) but leaves the script running, and the SDK keeps all it reads in memory. So KHAI stops a script itself: when it passes its timeout (`stopped: "timeout"`; a script's own exit 124 before its timeout is not one), when it prints more than 16 MiB (`stopped: "output_limit"`, `exit_code` None; reading stops at once) and when its tool call is cancelled. A second command in the sandbox (`KILL_RUN`) finds the script's launcher, whose command line carries the run id, and asks it to end (SIGTERM). The launcher then ends the script with all that it has started. If it is still there after two seconds, the command kills its process group, one process after the other, twice: the sandbox refuses a signal to a process group.
- **Threads.** The SDK is synchronous. Scripts run in the sandbox's own threads (`MAX_RUNNING`, 16 at a time; more wait), so a long script holds none of the threads the rest of the gateway uses for its databases; the other SDK calls run in `asyncio.to_thread`.
- **Failures.** A machine without an OpenShell gateway, and a sandbox that cannot be started (it is deleted), are reported as `sandbox_unavailable`, with OpenShell's reason. A script whose call fails (the sandbox was deleted, the connection dropped) is reported as `sandbox_failed`, and the owner's sandbox is replaced on its next script. The harness tools turn both into tool errors the agent reads.

## A sandbox for one piece of work

`private(read_only)` gives a sandbox of the same kind with folders of its own: its scripts read `read_only` and nothing else of the gateway's files, and change only their working folder, not the derived one. What is closed to every script stays closed. Whoever asks for it closes it, and it may be used in another event loop. If the gateway breaks off, the next one deletes it with the others (`reap`).

`read(owner, path, offset, size)` gets a part of a file out of a sandbox (at most 8 MiB, `MAX_READ_BYTES`). It is a script like any other, so it can read only what a script of that owner can read, whatever links there are. The agent of a workflow step saves its files this way.

## On a GPU worker

The agent works in the gateway. Only its scripts go to the worker.

1. **A container holds the place.** The step gets a container on the worker, as a `docker` step does, with the image of its card and the booked GPUs. Nothing runs in it. So the worker checks the image, the folders and the GPUs as always, and nobody else gets these GPUs meanwhile.
2. **The worker makes the sandbox beside it** (`WorkerSandboxes`, `compute/workers/sandboxes.py`), with the same image, files and GPUs. The files are only to read, also where the container could change them.
3. **A first script shows that it works:** CUDA must start in it and see exactly the booked GPUs. Otherwise the step fails with the reason (`sandbox_unavailable`). From the first request until then it may take 7 minutes, without the time that the worker needs to fetch the image.
4. **Each script is sent once and then asked about.** So it can run for longer than a message may take, and a connection that breaks for a moment costs nothing. A script that is sent twice runs once.
5. **The sandbox goes before the container.** The worker deletes it and asks OpenShell until it is gone. Only then does the container end, and only then can another step have the GPUs.

| Command to the worker | What it does |
| --- | --- |
| `open_sandbox` | Makes the sandbox of a Project (the step's container). Asked again until it is ready |
| `run_code` | Starts a script, with an id |
| `get_code` | What is known of a script: how long it has been running, or its result |
| `read_file` | A part of a file, 512 KiB at most |

There is no command that deletes a sandbox: closing or cancelling the Project does. The commands name only the Project. What the sandbox gets comes from the worker's own record of it, which its [launch policy](compute.md#launch-policy) has checked.

- **GPUs** are given by their numbers (`cdi_devices`). To let CUDA start, the launcher leaves a script `/dev` and `/proc` to write to. OpenShell's own policy still limits what it can do there.
- **CPU and memory** are those of the card (`cpus`, `memory`). Without them a sandbox gets at most 8 CPUs and 32 GiB.
- **The user** of the scripts is the `container_user` of the site (without one in the site file: the gateway's user) when the worker has the gateway's folders, and the worker's own when the files were sent to it. A `container_user` in the site file must be numbers (`1000:1000`), because OpenShell takes no names.
- **Only the time that scripts run counts as GPU time**, for all GPUs of the step. The GPUs stay booked while the agent thinks.
- **When the worker service restarts**, it first deletes the sandboxes that the one before has left. The step fails with `worker_lost`, and is tried again when its card says so (`retry: {on: [worker_lost]}`).
- **When the worker loses the gateway** for 15 minutes, it ends all its containers and their sandboxes.
- **Closed files** are closed here too. They go along with each script, by their paths in the sandbox. Over object storage they are not sent to the worker at all.

## In place

`LocalSandbox(LocalSandboxSettings)`, built when `KHAI_DEPLOY_MODE=openshell` (`config.exec_in_place`) and the kernel has Landlock (`confine.supported()`; otherwise the gateway logs a warning and agents get no script tools).

- **Working folders.** Each owner's folder is `root/<the gateway's run id>/<a hash of the owner>` (`root` defaults to `/tmp/khai-exec`), created with mode 0700 and kept for the owner's next scripts until the gateway restarts. A script starts there, with `HOME` and `TMPDIR` set to it. At start the gateway deletes, in a background thread, the run folders an earlier gateway left (`reap`); `close` kills the scripts still running and deletes its own.
- **The launcher.** A script runs as `python3 -I confine.py RULES -- bash -s --` (or `python3 -`), with its source on stdin, in a process group of its own (see [the launcher](#the-launcher)). It reads and executes only the system folders (`/usr`, `/bin`, `/lib`, `/lib64`, `/etc`, `/proc`, `/dev`) and the site's datasets and the plans' folders, and changes only its working folder and `/dev/null`. The gateway's database, logs, `KHAI_WORK_DIR` (with its credential files), `/app` and other owners' folders cannot be opened or listed. Its address space is limited to 4 GiB (`memory_bytes`).
- **Environment.** Only `PATH` (`/usr/local/bin:/usr/bin:/bin`, so `python3` is the image's Python with its standard library, not the gateway's virtual environment), `HOME`, `TMPDIR`, `LANG`, `PYTHONUNBUFFERED` and `PYTHONDONTWRITEBYTECODE`: none of the gateway's settings or keys.
- **Stopping.** A script that passes its timeout (`stopped: "timeout"`), prints more than 16 MiB (`"output_limit"`) or whose tool call is cancelled is stopped: its launcher is asked to end it with all that it has started. After two seconds, what is left of its process group is killed: a signal to the group, then to each of its processes, one by one, twice, because an OpenShell sandbox refuses a signal to a process group. `exit_code` is None for a stopped script. At most `MAX_RUNNING` (4) scripts run at a time; more wait.

Verified in the gateway's OpenShell sandbox (OpenShell 0.1.6, Linux 6.8, Landlock ABI 4): a narrowed script could not open the plan database, list `/var/lib/khai`, read `KHAI_WORK_DIR` itself, open the gateway's `/proc/<pid>/environ`, write outside its folder or create an IPv4 or IPv6 socket; it could read the datasets, write its folder and `/dev/null`, create a Unix socket and start child processes. The tests (`tests/integrations/unit/test_local_sandbox.py`) run real scripts under the real limits and are skipped on a kernel without Landlock.

## The launcher

`confine.py` narrows its own process, then starts the script's interpreter, which has the same limits, as its children do. It never runs a script unnarrowed: a failed step ends it with exit code 125 and a message on stderr. It is the outer wall for a gateway that runs scripts in place, and a second one inside an OpenShell sandbox, which has a policy of its own.

**A script ends with all that it has started.** The launcher waits for the script, then kills every program that the script has left in the background, also one with a session of its own (`setsid`). It does the same when the script is stopped. So nothing uses a GPU without being counted. The launcher ends with the script's exit code (128 and the number of the signal for one that was killed).

- **Landlock** (Linux 5.13 or later, every file right the kernel's ABI handles): the script reads and executes only the folders that its rules name as `read`, and changes only those named as `write`. Landlock also keeps a script from reading other processes' memory or environment, the gateway's included.
- **Closed folders** (`closed` in the settings of both sandboxes, asked again for each script): a script can list them, but not read what is in them. They are the test sets of all plans of the site, for good, and the folders of the steps that score a test set, until their plan has ended (`CvPlans.closed_folders`): no decision may depend on either. Landlock rules can only allow, and each holds for all that is below its path. So the launcher gives a readable folder that holds something closed only the right to list names, and a rule of its own to everything beside the closed part. It follows no links there, so a link never opens what it leads to. A closed folder need not exist yet. Something new beside it is closed to the scripts that were already running.
- **A seccomp filter:** `socket` fails with EACCES for every family but `AF_UNIX`, so a script reaches neither the network nor the gateway's own API; so do `io_uring_setup` and the calls of another ABI (x86 and x32 on x86_64). Landlock's TCP rules are not used: in an OpenShell sandbox, OpenShell makes connections on the process's behalf, outside its Landlock domain, and a test showed they did not block a connection there.
- **Limits:** an address-space limit (`memory_bytes`; none in an OpenShell sandbox, which has its own memory limit, and CUDA needs a large address space) and no core files.

## The derived folder

Besides an owner's working folder, scripts may read and change one folder, `<KHAI_WORK_DIR>/derived` (`DERIVED_DIR` in `apps/bootstrap/factory.py`), shared by every owner. It is where an agent makes a changed copy of a dataset, since the datasets themselves stay read-only. There is no setting for it: the gateway makes the folder at start (`_derived_folder`; if it cannot, it logs a warning and scripts write only their own folder).

- **Why there.** The working folder is the one host folder a gateway in an OpenShell sandbox may already write (it is mounted read-write), and nothing in it that the gateway keeps is reachable from it: the databases, credentials and plan state stay unreadable to scripts.
- **In place** (`LocalSandboxSettings.writable`): Landlock gets the folder as a read-write path.
- **On the host** (`OpenShellSandboxSettings.writable`): the folder is bind-mounted read-write at its own path and listed in the sandbox policy's `read_write`.
- **The agent** is told in the `exec_bash` and `exec_python` descriptions (`the datasets read-only except <folder>, which the script may change`) and by the `run-code` skill: make a changed copy there, never over a source, and never overwrite what is there.

## Limitations

- A gateway in a container (`KHAI_DEPLOY_MODE=docker`) has no `exec_bash` or `exec_python`.
- The OpenShell sandboxes of a gateway on the host were checked with a real OpenShell 0.1.6 before scripts started through the launcher. Since then they are tested with stand-ins only: the launcher and the kill run for real on a Linux machine, but not inside an OpenShell sandbox of that kind, and neither do scripts with the gateway's user number. The launcher itself is verified inside an OpenShell sandbox ([In place](#in-place)).
- In place, a script runs as the gateway's user. Landlock on this kernel (ABI 4) cannot stop it signalling the gateway's processes; that needs Landlock's signal scoping (ABI 6, Linux 6.12). Its CPU and disk use are those of the gateway's sandbox, limited only by its timeout.
- In place, a script cannot list `/` or read anything outside the folders above, so tools that walk the whole file system fail.
- A closed folder is closed by its path. A test set stays readable where its files also have another name (hard links, or images that it shares with other sets through links), in the `derived` folder, which scripts may change, and for a script that was started before its plan was approved.
- On the gateway's machine: Python's standard library only. Scripts cannot install packages anywhere (no network).
- Everything printed before a kill is returned, but a script killed for its output has no exit code.
- The launcher and the kill find programs through `/proc`. A script runs as the same user as its launcher, so it could kill the launcher. A program that has also left the script's process group then goes on until the sandbox is deleted.

On a GPU worker:

- **Tested with a stand-in for OpenShell**, never in a real one: the messages, the worker's records, restarts and lost connections, with the scripts really running under the launcher. On 2026-12-26 PyTorch 2.16 trained a small model on an RTX PRO 6000 under the launcher's limits, outside of OpenShell.
- **`torch.distributed` does not work**, because a script has no network, not even to its own machine. Use one process, with `torch.nn.DataParallel` for several GPUs.
- **Nobody can choose the size of the shared memory** (`/dev/shm`), and OpenShell does not document it. A card with `shm` is refused. Data loaders with workers need it, so use `num_workers=0` when they fail.
- A script is at most 512 KiB, counted as JSON, and runs for at most 10 minutes (the limit of the tool).
- Files come back in parts of 512 KiB, so a model of some GB takes long. Let a `docker` step make large files.
- At most 256 closed files or folders inside the folders of one step.
- The time that the worker takes to pull the image counts for nobody, but the agent holds one of the gateway's four places for agents.

## Choose an execution mode

Set `KHAI_EXECUTION_MODE` for the gateway, then restart it. A saved `systemconfig` in
`KHAI_WORK_DIR/config.yaml` takes precedence over the initial environment. Choose a model
with tools enabled. `KHAI_DEPLOY_MODE` describes where the gateway is actually running.

| Mode | Where Intake can run code |
| --- | --- |
| `auto` (default) | With CV, use the workflow sandboxes described above. Without CV, standalone scripts are disabled. |
| `scratch` | Private per-owner workspace inside the gateway sandbox or through the host's OpenShell SDK. Optional [local GPU](gpu-scripts.md) on a host gateway. |
| `openshell` | [Enrolled workers](openshell-unified.md) for CPU workspaces, PyTorch, named targets and optionally managed workflows. |
| `openshell-cpu`, `openshell-gpu` or `openshell-targets` | One dedicated deployment for [CPU](openshell-cpu.md), [GPU experiments](openshell-gpu.md) or [reviewed targets](openshell-targets.md). Set `KHAI_CV_ENABLED=false`. |
| `targets` | [Explicit SSH inventory](target-execution.md) for reviewed jobs. |
| `off` | Disable gateway script tools. |

In `auto`, an in-place gateway with `script-inputs.json` uses [per-session grants](../apps/script-grants.md)
for narrower access. A requested but unusable grant never falls back to site-wide reads.
For a standalone test use `KHAI_CV_ENABLED=false` and `KHAI_EXECUTION_MODE=scratch`.
On a host install the [OpenShell SDK](#turn-it-on-for-a-gateway-on-the-host) first. A failed
runtime probe disables script access. The providers use `session_confine.py` for leased
sessions and check Landlock ABI 3, process limits and cleanup before reusing scratch space.

## Read-only host folders

On a single-user host with `scratch` mode, run
`khai session new --read-only /absolute/folder --show-commands`. Up to eight live directories
appear at their original paths, listed in order in `KHAI_INPUTS_JSON`. The CLI and gateway
must share the same private work directory and user. Review the whole tree for secrets first.
The [chat attachment flow](openshell-unified.md#share-local-files-in-chat) instead grants copies.

### How the gateway checks access

The local CLI authorizes the session request. The provider verifies the granted directory and
its identity at launch and probes access inside the sandbox. Use `khai session show ID`
to inspect the grant and `khai session detach ID` to revoke it. When cleanup is uncertain,
reconcile the affected sandbox before retrying.

## Edit a private project and export a patch

In a supported session ask Intake to import an input with `exec_bash` and
`{"project":{"input_index":0}}`. Keep the returned `provenance_id` as the base ID.
Change files under `project/` with Python or Bash and run the project's tests there.
Export with `{"project":{"base_id":"BASE_ID"}}`. Inspect the resulting patch with
`khai session diff SESSION_ID EXPORT_ID`. The original directory remains unchanged.

## Apply a reviewed patch to the original

For an eligible local export, run `khai session apply SESSION_ID EXPORT_ID --project /absolute/project`.
The CLI checks the original tree and the patch before requesting terminal approval.
Inspect an interrupted application with `--status` before considering `--recover`.

## Choose a run mode and timeout

`exec_python` runs Python. `exec_bash` accepts Bash via `script` or a literal argument list
via `argv` where the environment supports it. The optional run modes are `balanced`,
`reproduce` and `optimized`. An explicit `timeout_seconds` of 1–600 overrides automatic
estimates, subject to the remaining grant and turn limits. A timeout does not imply a retry.

## Manage a process within one turn

Commands normally wait for completion. Where supported, include a unique `request_id`
and `yield_ms: 0` to get a handle. Use `exec_bash` with `{"process":{"handle":"ID","cursor":0}}`
to read output, `wait_for_exit: true` to wait, or `stop_request_id` to request a stop.
Check the final state and cleanup. Handles expire after the turn.

## Inspect a reference before reproducing a result

Use the [comparison templates](../../khai/skills/run-code/compare/SKILL.md) to inspect
a granted reference with Python. Keep the original inputs unchanged.

## Compare numerical results

Compare the candidate and reference on the same inputs. Report the metric, tolerance,
runtime configuration and missing evidence. Only workflow evaluation establishes plan KPIs.

### Check measured values against a digest

A script can report `KHAI_METRICS=` followed by a JSON object. Keep the source artifacts
and their hashes to verify the reported values independently.

## Script provenance

`khai session provenance SESSION_ID --limit 8` shows private launch and outcome records,
including script digests, settings, available timings and cleanup status. Published files
appear in `khai session artifacts SESSION_ID`. Preserve referenced programs separately.

## Watch a script run

Start a session with `khai session new --show-commands` and ask Intake to calculate
`sum(range(11))` in Python. Check for 55, a successful exit and the expected execution
environment. See [the implementation guide](../harness/code-execution.md) for tool routing.
