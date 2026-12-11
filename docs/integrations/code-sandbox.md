# Code sandbox

`khai/integrations/sandbox/openshell.py`. `OpenShellSandbox` is the khai.core `CodeSandbox` (`core/interfaces/sandbox.py`) of a gateway that runs on the host: agents run the scripts they write (the harness `exec_bash` and `exec_python` tools) in NVIDIA OpenShell sandboxes, which it creates with the OpenShell Python SDK (`openshell`, the `sandbox` extra, part of `apps`; Python 3.11 or later).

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

## Limitations

- Only a gateway on the host gets sandboxes. A gateway in a container or in an OpenShell sandbox has no `exec_bash` or `exec_python`: running scripts in place, narrowed with Landlock, is not built yet.
- The image has Python's standard library only; scripts cannot install packages (no network).
- Everything printed before a kill is returned, but a script killed for its output has no exit code.
- The OpenShell gateway on this host runs 0.1.6; `uv.lock` resolves the SDK to 0.1.12. The calls used (create, wait for ready, exec with stdin and timeout, delete, list by label) work against both. Moving the gateway to 0.1.12 is still to be done.
- The kill depends on `/proc` inside the sandbox; a script that starts a new process group escapes it, and is only deleted with its sandbox.
