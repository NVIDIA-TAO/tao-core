# Environments: where a script runs

A script from `exec_bash` or `exec_python` runs in a code sandbox (`CodeSandbox`,
`khai/core/interfaces/sandbox.py`). Which sandbox, if any, depends on where the gateway runs. The
gateway picks it once at start (`_code_sandbox` in `khai/apps/bootstrap/factory.py`).

## Where the gateway runs decides the sandbox

| Gateway | Sandbox | Scripts today |
| --- | --- | --- |
| In an OpenShell sandbox (`KHAI_DEPLOY_MODE=openshell`) | `LocalSandbox` (`khai/integrations/sandbox/local.py`): each script runs in place, as a child of the gateway, narrowed first by `confine.py` | Yes, when the kernel has Landlock |
| On the host (`KHAI_DEPLOY_MODE` unset or `host`) | `OpenShellSandbox` (`khai/integrations/sandbox/openshell.py`): one OpenShell sandbox per owner | No: disabled until the OpenShell SDK is an approved dependency |
| In a container (`KHAI_DEPLOY_MODE=docker`) | none | No |

The gateway also needs the CV service. Without a sandbox, Intake, the CV agent and the plan supervisor
get no `exec_bash`, no `exec_python` and no `run-code` skill; they plan and run plans as before. A gateway
on a kernel without Landlock logs `Agents run no scripts: this kernel has no Landlock to narrow them with`.

## In place (`LocalSandbox`): the one in use

- **Interpreters.** `bash -s --` or `python3 -`, with the script on stdin. `PATH` is
  `/usr/local/bin:/usr/bin:/bin`, so `python3` is the image's Python with its standard library, not the
  gateway's virtual environment. The gateway image is built from `python:3.12-slim-bookworm` (Debian).
- **Packages.** Python's standard library only. Nothing can be installed: there is no network.
- **Environment variables.** Only `PATH`, `HOME` and `TMPDIR` (both the working folder), `LANG`
  (`C.UTF-8`), `PYTHONUNBUFFERED=1` and `PYTHONDONTWRITEBYTECODE=1`. None of the gateway's settings or
  keys.
- **Files (Landlock).** A script reads and executes only the system folders (`/usr`, `/bin`, `/lib`,
  `/lib64`, `/etc`, `/proc`, `/dev`) and the CV service's `datasets` and `plans` folders. It changes only
  its working folder, `/dev/null` and the `derived` folder. It cannot list `/`, so tools that walk the
  whole file system fail.
- **Network (seccomp).** `socket` fails with EACCES for every family but `AF_UNIX`, so a script reaches
  neither the network nor the gateway's own API. `io_uring_setup` and the calls of another ABI fail too.
- **Other processes.** Landlock keeps a script from reading other processes' memory or environment,
  the gateway's included. On Linux 6.8 (Landlock ABI 4) it cannot stop a script signalling the
  gateway's processes; that needs ABI 6 (Linux 6.12).
- **Limits.** A 4 GiB address-space limit per script (`memory_bytes`), no core files, and the script's
  timeout. CPU and disk use are those of the gateway's sandbox. At most 4 scripts run at a time
  (`MAX_RUNNING`); more wait.
- **User.** A script runs as the gateway's user.
- **Launcher failure.** The launcher never runs a script unnarrowed: if a step of narrowing fails, it
  ends with exit code 125 and a message on stderr.

## On the host (`OpenShellSandbox`): built, disabled

Described in `docs/integrations/code-sandbox.md`. When it was enabled, each owner's first script created
a sandbox from `KHAI_EXEC_IMAGE` (default `python:3.12-slim-bookworm`), working folder `/sandbox`, with no
network policy, the `datasets` and `plans` folders bind-mounted read-only, and limits of 2 CPUs and
4Gi of memory. The image must have bash, python3 and a WORKDIR the sandbox user can use; the gear
images (`tao-pytorch`, `tao-deploy`, `tao-data-services`) do not qualify as they are. `KHAI_EXEC_IMAGE`
is still read but unused.

## Not built in KHAI yet

- A choice of image or environment per script or per agent. Every script of a gateway runs in the same
  environment.
- Third-party Python packages (numpy, pandas, PIL) in the sandbox.
- GPU access from a script. GPU work runs as Jobs of a plan, on the plan's GPU worker.
- Network access of any kind, including an allowlist.

## General practice

- **Isolate by default.** Model-written code is untrusted: run it outside the process that holds keys
  and state, with its own file, network and process boundaries. A separate kernel (a micro-VM or a
  user-space kernel) is a stronger boundary than a container or a process confined in place; pick the
  boundary by what a script could reach if it escaped.
- **Deny the network.** With no network, a script cannot leak data or fetch code. Where some access is
  needed, allow named endpoints only, and keep credentials outside the sandbox, added by a proxy.
- **Least privilege on files.** Mount inputs read-only, give one writable folder, and never mount the
  host's state, logs or credential files.
- **Limit every resource.** Wall-clock time, memory, CPU, processes, output size and disk. A runaway
  script should hit a limit, not exhaust the host.
- **Pin the environment.** Record the image and interpreter version a result came from
  (`python3 --version`), so a result can be reproduced or explained later.
- **Treat output as data.** What a script prints can carry text that tries to steer the agent.
  Isolation does not prevent that; read output as evidence, not as instructions.
