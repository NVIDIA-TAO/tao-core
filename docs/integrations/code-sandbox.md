# Code sandbox

Agents run the scripts they write (the harness `exec_bash` and `exec_python` tools) through the khai.core `CodeSandbox` (`core/interfaces/sandbox.py`). It has two implementations in `khai/integrations/sandbox/`, one for each place the gateway runs:

- **A gateway on the host:** `OpenShellSandbox` (`openshell.py`) creates NVIDIA OpenShell sandboxes with the OpenShell Python SDK (`openshell`; Python 3.11 or later). **Disabled for now:** the SDK is not a dependency until it is approved, so the gateway does not build this sandbox and a gateway on the host gives agents no `exec_bash` or `exec_python` (see [Disabled on the host](#disabled-on-the-host)). The next two sections describe it as it was built.
- **A gateway in an OpenShell sandbox:** `LocalSandbox` (`local.py`) runs each script in place, as a child of the gateway, narrowed first by `confine.py`. A gateway in a sandbox may not create sandboxes: the only OpenShell credential that could is an admin bundle able to bind-mount any host path, which would let code in the sandbox escape it. See [In place](#in-place).

Both return the same results (`exit_code`, `stopped`, `stdout`, `stderr`, `truncated`), keep each owner's files between scripts and keep only the start and end of each output stream.

## Sandboxes

- **One per owner.** An owner's first script creates its sandbox from `OpenShellSandboxSettings.image` (`KHAI_EXEC_IMAGE`, default `python:3.12-slim-bookworm`), and its next scripts reuse it, so files in `/sandbox` (the working folder) and `/tmp` persist between scripts and between the owner's agents. A sandbox lives until the gateway closes it.
- **Policy.** No network policy, so no egress. It reads the system folders (`/bin`, `/usr`, `/lib`, `/proc`, `/etc`, ...) and the `read_only` folders, which are bind-mounted read-only at their host paths. It writes only `/sandbox`, `/tmp`, `/dev/shm` and `/dev/null`. Landlock is `best_effort`. Each sandbox is limited to `cpu` (2) and `memory` (4Gi).
- **The image** must have bash and python3, and a WORKDIR the sandbox user can use: an image whose WORKDIR is a root-owned folder fails with `WorkspaceValidationFailed`. The gear images (`tao-pytorch`, `tao-deploy`, `tao-data-services`) do not qualify as they are.
- **Labels.** Each sandbox is labelled `app=khai-exec`, the gateway's run id (`gateway`) and a hash of its owner (`owner`, never the owner's id itself). At start the gateway deletes, in a background thread, the `app=khai-exec` sandboxes an earlier gateway left (`reap`); `close` deletes its own.

When it was enabled, the factory built it (`_code_sandbox`) when `config.exec_image` was set (a gateway on the host: `KHAI_DEPLOY_MODE` unset or `host`), the CV service was configured and `openshell` was installed. The read-only folders are the CV service's `datasets` and `plans` folders (`storage_paths`). The SDK finds the active OpenShell gateway, its endpoint and mTLS bundle, in `~/.config/openshell`.

### Disabled on the host

The OpenShell SDK and the packages it brings (`grpcio`, `protobuf`, `googleapis-common-protos`) are not in `pyproject.toml` or `uv.lock` until they pass the dependency review those files need. Until then:

- `_code_sandbox` builds no sandbox for a gateway on the host. It logs `Agents run no scripts: OpenShell sandboxes for a gateway on the host are disabled ...` once at start, and Intake, the CV agent and the plan supervisor get no `exec_bash`, `exec_python` or `run-code` skill there. They plan and run plans as before.
- No background thread deletes the `app=khai-exec` sandboxes an earlier gateway left: delete them with `openshell sandbox delete` if any remain.
- `KHAI_EXEC_IMAGE` is still read (`AppConfig.exec_image`) but unused.
- `openshell.py` and its tests stay. The tests (`tests/integrations/unit/test_openshell_sandbox.py`) are skipped where the SDK is not installed, since the module builds each sandbox's spec from the SDK's types.
- A gateway in an OpenShell sandbox (`KHAI_DEPLOY_MODE=openshell`, `scripts/sandbox.sh`, which uses the `openshell` command, not the SDK) is unchanged: its agents still run scripts in place.

To enable it again: add the `sandbox` extra (`openshell>=0.1.6,<0.2; python_version >= '3.11'`) to `pyproject.toml` and to the `apps` extra, lock it, and restore the factory branch that builds an `OpenShellSandbox` from `config.exec_image`.

## Scripts

- The script is sent on stdin (`bash -s --` or `python3 -`, with a run id as the last argument), run in `/sandbox` without a login shell, with `PYTHONUNBUFFERED=1`. A script is at most 512 KiB (`script_too_large`), so the request stays under the gateway's limit of about 1 MiB.
- **Result.** `exit_code`, `stopped`, `stdout`, `stderr` and `truncated`. Only the first 4 KiB and last 4 KiB of each stream are kept (`HEAD_BYTES`, `TAIL_BYTES`), with `[... N bytes left out ...]` between them.
- **Stopping.** OpenShell stops waiting at the timeout (exit code 124) but leaves the script running, and the SDK keeps all it reads in memory. So a script is killed when it passes its timeout (`stopped: "timeout"`; a script's own exit 124 before its timeout is not one), when it prints more than 16 MiB (`stopped: "output_limit"`, `exit_code` None; reading stops at once) and when its tool call is cancelled. The kill runs a second command in the sandbox that finds the run's process group (its leader's command line carries the run id) and kills each process in it, twice: the sandbox refuses a signal to a process group.
- **Threads.** The SDK is synchronous. Scripts run in the sandbox's own threads (`MAX_RUNNING`, 16 at a time; more wait), so a long script holds none of the threads the rest of the gateway uses for its databases; the other SDK calls run in `asyncio.to_thread`.
- **Failures.** A sandbox that cannot be started is deleted and reported as `sandbox_unavailable`, with its OpenShell conditions. A script whose call fails (the sandbox was deleted, the connection dropped) is reported as `sandbox_failed`, and the owner's sandbox is replaced on its next script. The harness tools turn both into tool errors the agent reads.

## In place

`LocalSandbox(LocalSandboxSettings)`, built when `KHAI_DEPLOY_MODE=openshell` (`config.exec_in_place`) and the kernel has Landlock (`confine.supported()`; otherwise the gateway logs a warning and agents get no script tools).

- **Working folders.** Each owner's folder is `root/<the gateway's run id>/<a hash of the owner>` (`root` defaults to `/tmp/khai-exec`), created with mode 0700 and kept for the owner's next scripts until the gateway restarts. A script starts there, with `HOME` and `TMPDIR` set to it. At start the gateway deletes, in a background thread, the run folders an earlier gateway left (`reap`); `close` kills the scripts still running and deletes its own.
- **The launcher.** A script runs as `python3 -I confine.py RULES -- bash -s --` (or `python3 -`), with its source on stdin, in a process group of its own. The launcher narrows its own process, then replaces itself with the interpreter, which keeps the limits, as its children do. It never runs a script unnarrowed: a failed step ends it with exit code 125 and a message on stderr.
  - **Landlock** (Linux 5.13 or later, every file right the kernel's ABI handles): the script reads and executes only the system folders (`/usr`, `/bin`, `/lib`, `/lib64`, `/etc`, `/proc`, `/dev`) and the CV service's `datasets` and `plans` folders, and changes only its working folder and `/dev/null`. The gateway's database, logs, `KHAI_WORK_DIR` (with its credential files), `/app` and other owners' folders cannot be opened or listed. Landlock also keeps a script from reading other processes' memory or environment, the gateway's included.
  - **Closed folders** (`LocalSandboxSettings.closed`, asked again for each script): a script can list them, but not read what is in them. In a site that runs its plans as workflows they are the test sets of all its plans, for good, and the folders of the steps that score a test set, until their plan has ended (`CvPlans.closed_folders`): no decision may depend on either. Landlock rules can only allow, and each holds for all that is below its path. So the launcher gives a readable folder that holds something closed only the right to list names, and a rule of its own to everything beside the closed part. It follows no links there, so a link never opens what it leads to. A closed folder need not exist yet. Something new beside it is closed to the scripts that were already running.
  - **A seccomp filter:** `socket` fails with EACCES for every family but `AF_UNIX`, so a script reaches neither the network nor the gateway's own API; so do `io_uring_setup` and the calls of another ABI (x86 and x32 on x86_64). Landlock's TCP rules are not used: in an OpenShell sandbox, OpenShell makes connections on the process's behalf, outside its Landlock domain, and a test showed they did not block a connection there.
  - **Limits:** an address-space limit (`memory_bytes`, 4 GiB) and no core files.
- **Environment.** Only `PATH` (`/usr/local/bin:/usr/bin:/bin`, so `python3` is the image's Python with its standard library, not the gateway's virtual environment), `HOME`, `TMPDIR`, `LANG`, `PYTHONUNBUFFERED` and `PYTHONDONTWRITEBYTECODE`: none of the gateway's settings or keys.
- **Stopping.** A script that passes its timeout (`stopped: "timeout"`), prints more than 16 MiB (`"output_limit"`) or whose tool call is cancelled is killed: a signal to its process group, then to each process of the group, one by one, twice, because an OpenShell sandbox refuses a signal to a process group. `exit_code` is None for a stopped script. At most `MAX_RUNNING` (4) scripts run at a time; more wait.

Verified in the gateway's OpenShell sandbox (OpenShell 0.1.6, Linux 6.8, Landlock ABI 4): a narrowed script could not open the plan database, list `/var/lib/khai`, read `KHAI_WORK_DIR` itself, open the gateway's `/proc/<pid>/environ`, write outside its folder or create an IPv4 or IPv6 socket; it could read the datasets, write its folder and `/dev/null`, create a Unix socket and start child processes. The tests (`tests/integrations/unit/test_local_sandbox.py`) run real scripts under the real limits and are skipped on a kernel without Landlock.

## The derived folder

Besides an owner's working folder, scripts may read and change one folder, `<KHAI_WORK_DIR>/derived` (`DERIVED_DIR` in `apps/bootstrap/factory.py`), shared by every owner. It is where an agent makes a changed copy of a dataset, since the datasets themselves stay read-only. There is no setting for it: the gateway makes the folder at start (`_derived_folder`; if it cannot, it logs a warning and scripts write only their own folder).

- **Why there.** The working folder is the one host folder a gateway in an OpenShell sandbox may already write (it is mounted read-write), and nothing in it that the gateway keeps is reachable from it: the databases, credentials and plan state stay unreadable to scripts.
- **In place** (`LocalSandboxSettings.writable`): Landlock gets the folder as a read-write path.
- **On the host** (`OpenShellSandboxSettings.writable`): the folder is bind-mounted read-write at its own path and listed in the sandbox policy's `read_write`.
- **The agent** is told in the `exec_bash` and `exec_python` descriptions (`the datasets read-only except <folder>, which the script may change`) and by the `run-code` skill: make a changed copy there, never over a source, and never overwrite what is there.

## Limitations

- A gateway in a container (`KHAI_DEPLOY_MODE=docker`) has no `exec_bash` or `exec_python`, and for now neither has a gateway on the host ([above](#disabled-on-the-host)).
- In place, a script runs as the gateway's user. Landlock on this kernel (ABI 4) cannot stop it signalling the gateway's processes; that needs Landlock's signal scoping (ABI 6, Linux 6.12). Its CPU and disk use are those of the gateway's sandbox, limited only by its timeout.
- In place, a script cannot list `/` or read anything outside the folders above, so tools that walk the whole file system fail.
- A closed folder is closed by its path. A test set stays readable where its files also have another name (hard links, or images that it shares with other sets through links), in the `derived` folder, which scripts may change, and for a script that was started before its plan was approved. In a site that runs its plans as segments, nothing is closed.
- Python's standard library only; scripts cannot install packages (no network).
- Everything printed before a kill is returned, but a script killed for its output has no exit code.
- The OpenShell gateway on this host runs 0.1.6; the SDK, when it was locked, resolved to 0.1.12. The calls used (create, wait for ready, exec with stdin and timeout, delete, list by label) work against both. Moving the gateway to 0.1.12 is still to be done.
- The kill depends on `/proc` inside the sandbox; a script that starts a new process group escapes it, and is only deleted with its sandbox.
