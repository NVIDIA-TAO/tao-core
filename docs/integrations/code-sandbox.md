# Code sandbox

Agents run the scripts they write (the harness `exec_bash` and `exec_python` tools) through the khai.core `CodeSandbox` (`core/interfaces/sandbox.py`). It has two implementations in `khai/integrations/sandbox/`, one for each place the gateway runs:

- **A gateway on the host:** `OpenShellSandbox` (`openshell.py`) creates NVIDIA OpenShell sandboxes with the OpenShell Python SDK (`openshell`, the `sandbox` extra, part of `apps`; Python 3.11 or later). The next two sections describe it.
- **A gateway in an OpenShell sandbox:** `LocalSandbox` (`local.py`) runs each script in place, as a child of the gateway, narrowed first by `confine.py`. A gateway in a sandbox may not create sandboxes: the only OpenShell credential that could is an admin bundle able to bind-mount any host path, which would let code in the sandbox escape it. See [In place](#in-place).

Both return the same results (`exit_code`, `stopped`, `stdout`, `stderr`, `truncated`), keep each owner's files between scripts and keep only the start and end of each output stream.

## Sandboxes

- **One per owner.** An owner's first script creates its sandbox from `OpenShellSandboxSettings.image` (`KHAI_EXEC_IMAGE`, default `python:3.12-slim-bookworm`), and its next scripts reuse it, so files in `/sandbox` (the working folder) and `/tmp` persist between scripts and between the owner's agents. A sandbox lives until the gateway closes it.
- **Policy.** No network policy, so no egress. It reads the system folders (`/bin`, `/usr`, `/lib`, `/proc`, `/etc`, ...) and the `read_only` folders, which are bind-mounted read-only at their host paths. It writes only `/sandbox`, `/tmp`, `/dev/shm` and `/dev/null`. Landlock is `best_effort`. Each sandbox is limited to `cpu` (2) and `memory` (4Gi).
- **The image** must have bash and python3, and a WORKDIR the sandbox user can use: an image whose WORKDIR is a root-owned folder fails with `WorkspaceValidationFailed`. The gear images (`tao-pytorch`, `tao-deploy`, `tao-data-services`) do not qualify as they are.
- **Labels.** Each sandbox is labelled `app=khai-exec`, the gateway's run id (`gateway`) and a hash of its owner (`owner`, never the owner's id itself). At start the gateway deletes, in a background thread, the `app=khai-exec` sandboxes an earlier gateway left (`reap`); `close` deletes its own.

The factory builds it (`_code_sandbox`) when `config.exec_image` is set (a gateway on the host: `KHAI_DEPLOY_MODE` unset or `host`), the CV service is configured and `openshell` is installed. The read-only folders are the CV service's `datasets` and `plans` folders (`storage_paths`). The SDK finds the active OpenShell gateway, its endpoint and mTLS bundle, in `~/.config/openshell`.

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
  - **A seccomp filter:** `socket` fails with EACCES for every family but `AF_UNIX`, so a script reaches neither the network nor the gateway's own API; so do `io_uring_setup` and the calls of another ABI (x86 and x32 on x86_64). Landlock's TCP rules are not used: in an OpenShell sandbox, OpenShell makes connections on the process's behalf, outside its Landlock domain, and a test showed they did not block a connection there.
  - **Limits:** an address-space limit (`memory_bytes`, 4 GiB) and no core files.
- **Environment.** Only `PATH` (`/usr/local/bin:/usr/bin:/bin`, so `python3` is the image's Python with its standard library, not the gateway's virtual environment), `HOME`, `TMPDIR`, `LANG`, `PYTHONUNBUFFERED` and `PYTHONDONTWRITEBYTECODE`: none of the gateway's settings or keys.
- **Stopping.** A script that passes its timeout (`stopped: "timeout"`), prints more than 16 MiB (`"output_limit"`) or whose tool call is cancelled is killed: a signal to its process group, then to each process of the group, one by one, twice, because an OpenShell sandbox refuses a signal to a process group. `exit_code` is None for a stopped script. At most `MAX_RUNNING` (4) scripts run at a time; more wait.

Verified in the gateway's OpenShell sandbox (OpenShell 0.1.6, Linux 6.8, Landlock ABI 4): a narrowed script could not open the plan database, list `/var/lib/khai`, read `KHAI_WORK_DIR` itself, open the gateway's `/proc/<pid>/environ`, write outside its folder or create an IPv4 or IPv6 socket; it could read the datasets, write its folder and `/dev/null`, create a Unix socket and start child processes. The tests (`tests/integrations/unit/test_local_sandbox.py`) run real scripts under the real limits and are skipped on a kernel without Landlock.

## A folder scripts may change

`KHAI_EXEC_WRITABLE` (`AppConfig.exec_writable`) names one absolute folder, besides an owner's working folder, that scripts may read and change, shared by every owner: where an agent makes a changed copy of a dataset, since the datasets themselves stay read-only. Without it scripts write only their own working folder.

- **Where it may be.** The datasets folder, or a folder inside it (the datasets are then read-write, so an agent could change a source dataset; a subfolder such as `datasets/derived` keeps the sources safe). The factory refuses a folder that does not exist, or that is, holds or is inside the gateway's working folder (`KHAI_WORK_DIR`), its databases, logs or the CV service's state (`plans`, jobs, runner): a script that could change those could change the gateway's own state. `invalid_config` names the setting.
- **In place** (`LocalSandboxSettings.writable`): Landlock gets the folder as a read-write path. A gateway in an OpenShell sandbox must already be allowed to write it: the working folder is mounted read-write, so a folder inside it is; a folder elsewhere needs `KHAI_SANDBOX_MOUNTS` and the policy's `read_write`, or the script's write fails.
- **On the host** (`OpenShellSandboxSettings.writable`): the folder is bind-mounted read-write at its own path and listed in the sandbox policy's `read_write`; it is then not also mounted read-only.
- **The agent** is told in the `exec_bash` and `exec_python` descriptions (`the datasets read-only except <folder>, which the script may change`) and by the `run-code` skill: make a changed copy there, never over a source, and never overwrite what is there.

## Limitations

- A gateway in a container (`KHAI_DEPLOY_MODE=docker`) has no `exec_bash` or `exec_python`.
- In place, a script runs as the gateway's user. Landlock on this kernel (ABI 4) cannot stop it signalling the gateway's processes; that needs Landlock's signal scoping (ABI 6, Linux 6.12). Its CPU and disk use are those of the gateway's sandbox, limited only by its timeout.
- In place, a script cannot list `/` or read anything outside the folders above, so tools that walk the whole file system fail.
- Python's standard library only; scripts cannot install packages (no network).
- Everything printed before a kill is returned, but a script killed for its output has no exit code.
- The OpenShell gateway on this host runs 0.1.6; `uv.lock` resolves the SDK to 0.1.12. The calls used (create, wait for ready, exec with stdin and timeout, delete, list by label) work against both. Moving the gateway to 0.1.12 is still to be done.
- The kill depends on `/proc` inside the sandbox; a script that starts a new process group escapes it, and is only deleted with its sandbox.
