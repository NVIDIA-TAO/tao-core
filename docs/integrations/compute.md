# Project compute

The **KHAI host** runs the application and ComputeController. The **execution target** runs WorkerService and ExecutionWorker outside the CV operation container. A target is any machine where an operator cloned the tao-khai repository and ran the khai.integrations setup script; that machine may be the host itself. The host never installs software on a target and has no channel to one except the worker's own WebSocket connection.

The future **Execution Controller / ExecutionPort** maps named CV operations into these Project/Job requests. This implementation accepts an explicit container profile and operation command; it does not select CV operations or publish artifacts through Storage Controller.

## Communication and responsibilities

```text
Provisioning (on the target machine, by an operator, no host involvement):
  git clone → bash setup_worker.sh → systemd WorkerService

Execution:
  WorkerService → ws://host:port → HostWorkerListener   (wss:// when the channel is encrypted)
                registration + application heartbeats
  HostWorkerListener ← JSON-RPC 2.0 commands/replies → WorkerService
                                                        ↓
                                                  ExecutionWorker
                                                        ↓ Docker Python SDK
                                                  Project container
                                                        ↓
                                                  sequential Jobs
```

- **HostWorkerListener listens.** By default it uses open enrollment: the application configures no worker identities, and any well-formed registration is accepted. Passing `workers=(WorkerBinding(...), ...)` instead restricts registration to those exact worker/scope/target identities. A worker ID can have only one active connection in either mode. A listener may bind loopback, one explicit interface or a wildcard address (`0.0.0.0` or `::`) to accept every interface; all use INET WebSocket connections. Workers need one explicit reachable address in their configuration, so the listener's advertised address (`advertise_host`) defaults to a non-wildcard bind address and is unset for a wildcard bind unless you pass one. It tells the operator what to supply as `KHAI_HOST`; nothing compares it with a worker's configuration. Multicast and unspecified addresses cannot be advertised.
- **WorkerService connects back.** One persistent bidirectional connection carries commands, replies and heartbeats. The worker keeps reconnecting with capped backoff after connection loss. No target-side worker listener is needed.
- **ComputeController** persists intent and routes requests through `RegisteredComputePlugin`.
- **WorkerService** validates requests and coordinates delivery. **ExecutionWorker** owns Project containers, Job execution, journals, reconciliation and stop enforcement.
- Registration means the worker is available. Project readiness and Job completion require their own lifecycle observations.

Workers log in when they connect ([Login](worker-protocol.md#login)); a peer without a valid login gets no further than the HTTP request. There are two kinds of channel:

| Channel | For | Login |
| --- | --- | --- |
| Plain `ws://`, the default | A trusted network only: whoever can listen to it can read the token. | One token for all workers of the site. |
| [Encrypted](#encrypted-channel) `wss://`, when the gateway has a certificate | Every other network. | A key of its own for each worker. |

On the plain channel, identity and scope checks partition requests; they do not authenticate peers. With open enrollment, any peer that has the token can register as any worker ID, receive that worker's Project and Job commands, or hold a worker ID that a legitimate worker then cannot use, so bind the listener to a private interface. On the encrypted channel a worker can only be the one that its key was made for.

Worker IDs must be 1 to 256 characters with no spaces or ASCII control characters; others are rejected at registration. Under open enrollment the listener applies no scope or target partitioning: a registered worker is handed whatever request names it, routed purely by worker ID. An unregistered worker still yields a retryable not-sent error, and `TransportComputePlugin` still checks each key against its own configured scope and target, so callers going through a plugin remain partitioned. The worker also validates a request against its own configured identity, so a cross-scope request is refused by the worker as a correlated reply rather than by the host before sending. With an allowlist configured, the host refuses it before sending as `worker_binding_mismatch`. Protocol details are in [Worker protocol](worker-protocol.md).

## Installing a worker

There is one way to provision a worker: an operator runs the setup script on the target machine, from a checkout they cloned themselves. The script fetches nothing. It needs no GitLab token, no SSH access and no host-side configuration besides the login of the worker; the sources it installs are the checkout it lives in. Importing a component or checking readiness never installs software.

```sh
git clone <tao-khai url>
cd tao-khai
export KHAI_TARGET_ROOT=$HOME/khai-worker
export KHAI_HOST=192.0.2.10 KHAI_HOST_PORT=43123
export KHAI_WORKER_TOKEN=<what `khai worker token` prints on the host>
bash khai/integrations/compute/scripts/setup_worker.sh
```

This is the setup for a plain channel. For an encrypted one the worker gets a key of its own and the gateway's certificate: see [Encrypted channel](#encrypted-channel).

The sources are the checkout's `khai/` folder, one source tree with no submodules; setup stops with `invalid_checkout_sources` when `khai/pyproject.toml` is missing. The operator owns cloning and updating the checkout.

Only `KHAI_TARGET_ROOT` (an absolute path), `KHAI_HOST`, `KHAI_HOST_PORT` and, at the first setup, `KHAI_WORKER_TOKEN` are required. `KHAI_WORKER_TOKEN` is the [login](worker-protocol.md#login) at the host, either the site's token or this worker's own key: 32 to 256 letters, digits, `-` and `_`. Setup keeps it in `<KHAI_TARGET_ROOT>/worker-token`, which only the service's account can read, and a later run without the variable takes it from there. `KHAI_HOST` must be an explicit IP address, not a hostname, wildcard or multicast address; `127.0.0.1` or `::1` is valid for a worker on the host's own machine. The rest default or derive in `worker_document`, which owns every default:

| Variable | Default / effect |
| --- | --- |
| `KHAI_WORKER_ID`, `KHAI_TARGET_ID` | Worker ID defaults to the hostname; a worker with a key of its own needs the ID that the key was made for. New installs use `<hostname>-<username>` for the target ID so two accounts generate distinct Docker container names. Reinstalls keep the target ID in `worker.json` unless `KHAI_TARGET_ID` overrides it. Two workers with the same target ID cannot be connected at the same time (`worker_target_in_use`). Both IDs must pass the listener's identity rule (1 to 256 characters, no spaces or control characters). |
| `KHAI_USER_ID`, `KHAI_WORKSPACE_ID` | `dummy-user` and `default`. These form the worker's scope, so set them to the `AccessScope` of the host's plugin. |
| `KHAI_DOCKER_ENDPOINT` | `unix:///var/run/docker.sock`. |
| `KHAI_ALLOWED_IMAGES` | The images that the worker may start besides KHAI's own, separated by commas ([Launch policy](#launch-policy)). Give it at each setup, like the settings above: a setup without it allows only KHAI's own images. |
| `KHAI_HOST_CA_FILE` | Only for the [encrypted channel](#encrypted-channel): a file with the certificate (PEM) that signed the gateway's, or the gateway's own when that signed itself. Setup copies it to `<KHAI_TARGET_ROOT>/host-ca.pem`. Without it, the certificates count that the worker's machine trusts. |
| `KHAI_HOST_CERTIFICATE_NAME` | Only for the encrypted channel: a name in the gateway's certificate, when the certificate does not hold the address `KHAI_HOST`. A later setup keeps this and the file above when it does not give them. |
| `KHAI_REQUIRED_GPU_DEVICES` | Comma-separated `all`, indices or GPU UUIDs; omitted means CPU-only readiness. |
| `KHAI_AGENT_SANDBOXES` | `true`: the worker also runs the scripts of agents, in sandboxes of the OpenShell on this machine. It needs OpenShell, Python 3.11 or later and Linux 6.2 or later: see [Turn it on for a GPU worker](code-sandbox.md#turn-it-on-for-a-gpu-worker). Without it the worker runs no such scripts, and everything else as always. Give it at each setup, like `KHAI_ALLOWED_IMAGES`. |
| `KHAI_MAX_ACTIVE_PROJECTS` | How many Projects (containers) may be open at once, 1 to 1000; defaults to 100, so it rarely needs setting. A gear session opens one per image of the khai-cv config's `data_gear.execution`. The unit's stop timeout grows with it (see below). |
| `KHAI_FORWARD_JOB_OUTPUT` | `true`: each Job's output (its operation's stdout and stderr, `khai-op`'s log records among them) is also written to the service's log, so `journalctl -u "khai-worker-$(id -un).service"` shows it next to the Job's states, with the credential values the worker gave the Job masked. `false` keeps it only with the Job. |
| `KHAI_PYTHON` | `python3`. |

Settings are validated after the launcher's OS and Docker checks and before the virtual environment is built or any unit is installed, including identities the host listener would refuse at registration. Setup prints only a reason code (`invalid_worker_settings`) for a bad value; the setup log also says which variable is wrong.

Setup supports **Ubuntu 22.04/24.04** (`amd64` or `arm64`), **Python 3.10 to 3.12**, systemd and a non-root account with non-interactive `sudo`. The worker service runs as that account. These requirements are the variables at the top of `setup_worker.sh`. In order:

1. The launcher checks the OS, architecture, non-root account, systemd, `sudo -n`, and that `khai/pyproject.toml` is present.
2. It checks Docker without installing it: a `docker` group must exist, the executing login must hold it in its **active process groups**, and the Docker daemon must be active.
3. When `KHAI_PYTHON` is the default `python3`, the launcher installs `python3` and `python3-venv` through `apt` if the interpreter is missing, and `python3-venv` alone if it lacks `venv`; a configured interpreter is never replaced. An interpreter outside Python 3.10 to 3.12 stops setup with `unsupported_python_version`. Nothing else is installed from the OS.
4. The standard-library-only `setup_worker.py` claims the target root, checks the login, composes and validates `worker.json`, reads the gateway's certificate when the channel is encrypted, and checks that the configured Docker socket exists and is readable and writable. It stops a service that runs with other sources or settings, then writes the login, the certificate and `worker.json` to their files.
5. It builds a group-shared virtual environment under the target root and installs the checkout's `khai/` folder with the `compute` extra (`khai[compute]`), and with the extra `sandbox` for `KHAI_AGENT_SANDBOXES`. Transfer Jobs move objects over presigned URLs with `requests`, so the worker needs no S3 SDK and holds no storage credentials. Dependencies come from the configured Python package index.
6. It loads the installed configuration, the certificate included, and probes Docker through its Python SDK. `required_gpu_devices` additionally checks NVIDIA prerequisites.
7. It renders the unit from `khai-worker.service.in`, runs `systemd-analyze verify`, installs it as `khai-worker-<username>.service`, then enables and starts it.

Setup never adds Docker-group membership, changes Docker-socket permissions, runs the worker as root or installs Docker. A failure such as `docker_group_not_active_relogin_required` means an administrator or the operator must fix the machine and log in again before retrying. The installed unit is `khai-worker-<username>.service`, one per Linux account. Its `TimeoutStopSec` is the larger of 90 seconds and `stop_timeout_seconds * max_active_projects + 30`, so the worker gets its full container-stop budget before systemd kills it.

Members of the target root's group can share its files. Each installed service has its own target root. Re-run setup as the account that installed that service. Setup applies these modes, to entries the running account owns:

| Entry | Mode |
| --- | --- |
| Target root | `2775`: the group can write; other users can only list it. |
| `state/`, `data/` | `2770` |
| `worker.json`, `host-ca.pem`, the unit file, the receipt, the owner marker, `setup.log` | `0660` |
| `worker-token` | `0600`: only the service's account, not the group. |
| Missing parent directories | `0770` from the launcher's `umask 007`; `0775` minus the umask when `setup_worker.py` runs directly. |

The launcher, the installer and the service (`UMask=0007`) create everything else, including the virtual environment, without access for other users. The setgid bit on the root and its directories keeps new entries in the root's group, whoever creates them. The worker applies `2770` to `state/` and `0660` to the journals it owns at every start, because SQLite creates databases readable but not writable by the group.

Setup and the worker accept a directory only if it is not world-writable and the running account either owns it or belongs to its group, with group write. Otherwise setup fails with `invalid_ownership_for_directory` and the worker with `unsafe_worker_directory`. Owning the root is not required, and the owner marker's recorded account is not compared. A pre-existing directory holding anything except setup's own log is rejected as unmanaged.

Accepted risk: every member of the group can change the code and configuration that the service runs with its account's Docker access. Share a root only with a group you would trust with that account.

To share a deployment, give the root the shared group once. Before this change, deployments were created private, so also open them to the group:

```sh
chgrp -R <group> "$KHAI_TARGET_ROOT"
chmod -R g+rwX,o-rwx "$KHAI_TARGET_ROOT" && chmod o+rx "$KHAI_TARGET_ROOT"
find "$KHAI_TARGET_ROOT" -type d -exec chmod g+s {} +
```

Run it as the account that owns the files; `chgrp` needs that account to be a member of `<group>`. Entries another account owns, such as files a container wrote under `data/`, report errors and must be fixed by their owner.

The root holds `venv/`, `state/`, `data/`, `worker.json`, `worker-token`, on an encrypted channel `host-ca.pem`, the unit file and a deployment receipt. The root is the worker's working directory: containers may mount only inside `data/` (the one `allowed_mount_roots` entry), which is also the data directory, where transfers keep their files and which containers mount on request (`ContainerSpec.data_dir_mount`). `KHAI_ALLOWED_MOUNT_ROOTS` and `KHAI_DATA_DIR` are no longer read; setup refuses them (`invalid_worker_settings`). Setup also refuses a checkout inside `data/` (`mount_root_contains_worker_sources`), so a launched container cannot rewrite the code or state the worker depends on.

On success setup prints the worker ID, target root, host address, whether the channel is encrypted and whether the worker can run the scripts of agents (`agents`), then names `systemctl status "khai-worker-$(id -un).service"` and `journalctl -u "khai-worker-$(id -un).service" -f`. It prints no machine-readable receipt.

### Re-running, upgrading and removing

Setup is safe to re-run. The deployment receipt records a digest of the checkout's `khai/` folder (key `khai`) and a digest of `worker.json`; repository metadata, caches and tests are excluded from the source digest, because an installed source tree is not byte-reproducible.

- **Nothing changed and the service is active:** setup probes readiness and reports the worker ready without touching it.
- **Only the login or the gateway's certificate changed** (`KHAI_WORKER_TOKEN`, `KHAI_HOST_CA_FILE`): setup writes the new one. The service reads it for its next login, so it is not restarted and its containers go on.
- **The kind of channel changed** (from the site's token to a key of its own, or back): this is a change of the settings, see the next point. Setup writes the new login only after it has stopped the service.
- **Sources or settings changed:** setup stops `khai-worker-<username>.service`, deletes the receipt before touching the virtual environment, rewrites `worker.json`, reinstalls and restarts. To upgrade, update the checkout (`git pull`) and run the script again with the same `KHAI_TARGET_ROOT`.
- **A unit that is activating, auto-restarting, reloading or deactivating** must settle or be stopped first; setup refuses to alter files under it.
- Setup takes no lock. Do not run two setups against the same target root at once: they can interleave and leave a broken deployment. Existing journals under `state` are retained.

To remove the service, run the installer's uninstall mode from the checkout, supplying the log path the launcher normally exports:

```sh
KHAI_SETUP_LOG=$KHAI_TARGET_ROOT/setup.log \
  python3 khai/integrations/compute/scripts/setup_worker.py --uninstall "$KHAI_TARGET_ROOT"
```

This disables and stops `khai-worker-<username>.service`, removes its unit and the receipt, and retains `state`, `data`, the virtual environment, `worker.json`, `worker-token` and `host-ca.pem`.

### Diagnostics

The launcher creates `<root>/setup.log` (mode `0660`, readable by the root's group) before anything can fail and announces it on stderr as `KHAI_SETUP_LOG:<path>`. A failure prints one `KHAI_SETUP_ERROR:<reason_code>` line, and also appends that line to the log with a timestamp and, where useful, a short detail (for example the interpreter path and version behind `unsupported_python_version`, or the unit file behind `worker_root_used_by_other_service`); each run starts with a `setup started` line. Package-manager, pip and driver output goes only to the log, never to the terminal. Installer exceptions record their type and stack locations without exception values or configuration locals. The log is kept after a successful run; copy it privately if you need to share it.

The running service writes `LEVEL logger: message` lines to stderr, which systemd keeps in its journal with timestamps: `journalctl -u "khai-worker-$(id -un).service" -f`. KHAI components log at `INFO`; other libraries log only warnings and errors. Lines carry identifiers, host addresses, states and reason codes, never configuration values or command arguments. Unless `KHAI_FORWARD_JOB_OUTPUT` is `false`, each Job's output follows too, one record per line: `Job <plan>/<project>/<run>/<job> output: <line>` (a progress bar redrawn on one line shows its last state, colour codes are dropped, a line is cut at 2000 characters, and at most 1200 lines a minute per Job reach the journal and the rest are counted in one warning). The credential values the worker gave that Job are masked as `[masked]`, here and in the output that the worker keeps for the gateway. `khai-op` writes its own log records to that output as well (`LEVEL logger: message`), the same records it keeps in the Job's `operation.log`; images built before this change write only what their operations print. To follow one Job: `journalctl -u "khai-worker-$(id -un).service" -f | grep '<job id>'`.

| Event | Level | Example |
| --- | --- | --- |
| Startup and shutdown | `INFO` | `Starting worker gpu-1 for target gpu-1; host 10.0.0.5:2333 (encrypted)` (or `(plain text)`), `Docker ready; required GPU devices: none`, `Worker state recovered: 0 active Projects, 0 unfinished Jobs`, `Received SIGTERM; stopping the worker service`, `Worker service stopped` |
| Host connection | `INFO` | `Connecting to host 10.0.0.5:2333 as worker gpu-1 (attempt 1)` before every attempt, `Registered with host 10.0.0.5:2333 as worker gpu-1 (lease 30s)`. Attempts are counted from the last healthy connection. |
| The worker's setup and its host do not fit | `WARNING` | A sentence that says what to do, once until it works again: `The host refused the login of this worker. Set the worker up again with KHAI_WORKER_TOKEN: …`. The next row's line then has the reason; for an encrypted channel, see [When a worker does not connect](#when-a-worker-does-not-connect). |
| Lost or unreachable host | `WARNING` | `Disconnected from host 10.0.0.5:2333 (connection_failed); reconnecting in 1.0s`, `Cannot connect to host 10.0.0.5:2333 (ECONNREFUSED, attempt 1); retrying in 1.0s`. The failure warning repeats at most once a minute; the `Connecting` line still shows each retry. |
| Project and Job state changes | `INFO`; `WARNING` for `failed` or `unknown` | `Project plan/project: starting -> ready (container=0123456789ab stop_reason=- error=-)`, `Job plan/project/run/job: running -> succeeded (exit_code=0 error=-)` |
| Job admission | `INFO` accepted; `WARNING` refused | `Job plan/project/run/job: accepted`, `Job plan/project/run/job: refused (error=image_not_allowed)` |
| Safeguards | `WARNING`; `ERROR` for accounting | `Host contact expired (last contact 901s ago, limit 900s); stopping every active Project`, `Host contact restored; new Projects may be prepared`, `Project plan/project used its execution budget (1000s of 1000s); stopping it`, `Worker accounting is unavailable (error=…); stopping every Project` |
| Fatal startup or service error | `ERROR` | `Worker service failed: worker_already_running` |

#### System health and disk-stall diagnostics

The worker and the gateway check the machine's health every five minutes (`SystemHealth`, `integrations/telemetry/resource_monitoring.py`). Each check writes and fsyncs one 4 KiB file, `.io-probe-<worker|gateway>`, in the process's working folder (the worker's target root; the gateway's `KHAI_WORK_DIR`, else its database's folder): it is overwritten in place, never grown, and removed when the process stops. The check then reads kernel pressure, memory and pending writes. The worker's `ResourceMonitoring` runs the check on each of its samples, all the time; the gateway runs its own from when its app starts until it stops.

A check is **abnormal** when the write+fsync took over 1 s, did not finish within 10 s (later checks report it as stuck until it finishes, without starting another), or failed; when less than 10% of the RAM is available; when the last minute's pressure is at least 20% for `io.full` (IO stall), 10% for `memory.full` or 80% for `cpu.some` (CPU stall); when pending writes (`Dirty` + `Writeback`) reach 80% of the kernel's write-back limit; or when the working folder's filesystem has less than 5% free.

A snapshot (`integrations/telemetry/resources.py` `snapshot`) is: kernel pressure, memory and pending writes, the kernel's write-back limits, the disk's counters (in-flight requests, writes, time busy), the load, the size and change time of the SQLite files (the worker's `state` folder; the gateway's database and work folders), the POSIX locks on them (on a WAL database's `-shm` file byte 120 is the write lock) and which other processes have them open, every thread on the machine waiting on the disk (state `D`, with its kernel wait channel) and, where noted, every Python thread's stack.

| Where | Level | What |
| --- | --- | --- |
| Worker and gateway | `INFO` | `System health (worker|gateway): normal` on the first check, then once every three checks (15 minutes): a headline (`check <n>; probe <s> s; cpu …; ram available …; gpus …; disk <free> of <total>; disk activity since the last check: <device> write <MiB/s>, busy <%>, avg write <ms>, in_flight <n>`) and a snapshot. CPU, RAM and GPUs are the worker's. |
| Worker and gateway | `WARNING` | `System health (worker|gateway): ABNORMAL: <reasons>` at every abnormal check, with the headline and a snapshot with every Python thread's stack. |
| Worker | `WARNING` | `Worker accounting <operation> took <s> s (reached connect|statements|commit; last statement '…')` for an accounting operation slower than 2 s. |
| Worker | `ERROR` | `Worker accounting <operation> failed after <s> s in <phase>: OperationalError: database is locked (sqlite SQLITE_BUSY, code 5); last statement '…'; thread …; other accounting operations running: …` with a snapshot and every Python thread's stack. Then `Worker accounting is unavailable …` carries the traceback (its cause is the SQLite error), followed by the event loop's tasks, and `Worker service failed: …` its traceback. |
| Worker and gateway | `WARNING` | `Telemetry store telemetry.sqlite did not answer in <s> s (queue <n>)`, then `System snapshot (telemetry store telemetry.sqlite did not answer; after <s> s, queue <n>)` with thread stacks; `Resource checkpoint write to <path> failed: <error>` and `System snapshot (resource checkpoint write failed)`. At most one snapshot per reason every 30 s. `Worker telemetry retained for retry` also names the exception. |
| Gateway | `WARNING` | `Worker <id> command '<request>' (<action>) answered|failed (<code>)|raised <code> after <s> s` for each worker command that took over 5 s or did not succeed. |

When the worker's accounting fails, it stops every Project (their stop reason `accounting_unavailable`) and exits; systemd restarts it 5 s later. The gateway's gear session reports each Job it stopped so, cancelled or failed (its exit code 137 comes from that stop, not the host), as `worker_accounting_unavailable`: the plan fails without a decision and the plan scheduler resumes it by itself five minutes later, at most three times in a row, checking the worker again first and running the stopped step again (see the CV service in [harness components](../harness/components.md)).

New reason codes:

| Code | Meaning |
| --- | --- |
| `invalid_checkout_sources` | `khai/pyproject.toml` is absent from the checkout. |
| `docker_group_missing` | The machine has no `docker` group. |
| `docker_group_not_active_relogin_required` | The group exists but the executing login does not hold it; membership requires a fresh login. |
| `docker_daemon_not_running` | `systemctl is-active docker` failed. |
| `docker_socket_missing` | The configured Docker endpoint path does not exist. |
| `docker_socket_permission_denied` | The socket exists but this account cannot read and write it. |
| `unsupported_target_architecture` | `dpkg --print-architecture` is neither `amd64` nor `arm64`. |
| `invalid_ownership_for_directory` | The target root, `state` or `data` is world-writable, is not a directory, or belongs to another account without granting write to a group this account is in. Replaces `target_directory_must_be_owned_and_unwritable_by_others` and `target_directory_must_be_private_and_owned`. |
| `unsupported_python_version` | `KHAI_PYTHON` is older than Python 3.10 or newer than 3.12. Replaces `python_310_required`. |
| `worker_entry_point_missing` | `compute/workers/bootstrap.py`, the unit's `-m` target, is not a regular in-checkout file. |
| `invalid_service_template` | `khai-worker.service.in` is unreadable, names an unknown placeholder or has a placeholder left after rendering. |
| `worker_root_used_by_other_service` | Another unit on this root is enabled or running (the log names it). Choose a separate root, or, when migrating your own legacy `khai-worker.service`, verify its `WorkingDirectory`, run `sudo systemctl disable --now khai-worker.service`, then rerun setup using the retained root. A unit that is disabled and stopped does not block setup: it is left in place, noted in the log, and can be deleted at leisure. |
| `worker_service_uses_different_root` | Your named unit is installed for another root. Use its original root to upgrade or uninstall it. |
| `mount_root_contains_worker_sources` | An allowed mount root contains the target root or the checkout. |

`conflicting_container_package` and `existing_docker_repository_requires_review` are retired because setup no longer installs Docker.

### Limits operators must know

These are accepted risks, not bugs to work around:

- **Setup does not check that `KHAI_HOST`/`KHAI_HOST_PORT` is reachable, nor that the host knows the token.** A worker pointed at an unroutable host, or with another site's token, installs cleanly and then tries to connect forever; its log says which of the two it is.
- **Exit status 0 does not prove enrollment.** There is no host-side handshake during setup. Confirm on the host that the worker registered, for example with `HostWorkerListener.wait_for_worker(worker_id)` or `is_connected(worker_id)`.
- **`systemctl is-active` is racy under `Type=simple`.** A worker that crashes just after start can still be reported ready; check `journalctl -u "khai-worker-$(id -un).service"`.
- **A failed upgrade is an outage.** Upgrading stops the running service before reinstalling. The receipt is deleted before the virtual environment is touched, so the next run re-converges rather than trusting a half-installed state, but the worker stays down until it succeeds.

### Readiness

- `required_gpu_devices` accepts `("all",)`, explicit indices or full GPU UUIDs. JSON uses a list. Empty/omitted means CPU-only readiness; MIG selectors are not supported yet.
- Docker readiness verifies daemon access under the worker account. GPU readiness checks bounded NVIDIA inventory/driver queries, toolkit availability and the configured Docker runtime. Prerequisite success does not establish CUDA/image compatibility; qualify the selected image with real GPU execution.
- A Project with `exclusive_gpus` also needs its GPUs free: `nvidia-smi --query-gpu=index,uuid,memory.used` must show at most 2 GiB in use on each (`gpu_in_use` otherwise, retryable). A GPU that does not report its memory counts as free.
- Readiness checks do not install drivers, change Docker configuration or reboot. Explicit remediation must be followed by another check.
- When it starts, the worker lists its GPUs (`preflight/probes.py` `gpu_inventory`: `nvidia-smi --query-gpu=index,name,memory.total`, each field allowed to be missing) and registers with them, logging `Worker GPUs: ...`. A GPU whose memory nvidia-smi does not report (DGX Spark's GB10, Jetson Thor and Orin) reports the system memory (`MemTotal`), marked `shared_memory`; a GPU nvidia-smi names none takes the board's model (`/proc/device-tree/model`); a Jetson (`/etc/nv_tegra_release`, or a Jetson board) whose nvidia-smi is missing or lists nothing lists its one integrated GPU. A worker that lists none registers with the error code (`gpu_error`) and logs `Worker lists no GPU (...)`; it never fails to start for it.
- All Docker image/container operations use the Docker Python SDK. Installer subprocesses use explicit argument arrays. Image pulling occurs during Project preparation, not during WorkerService installation. NVIDIA drivers/toolkit, registry access and the CV image's explicit startup/operation commands remain application or target configuration.

## Encrypted channel

On a network that you do not trust, encrypt the channel between the gateway and its workers.

- Everything on the channel is then encrypted with TLS 1.3, also the logins, the keys and the signed URLs.
- A worker checks the gateway's certificate first, so it gives its key only to its own gateway.
- Each worker has a key of its own. The key stands for one worker ID. The first registration with it also fixes the worker's user, workspace and target ID, and these are what a Job names its worker by. So no worker can take the place of another one, also while that one is away.

Neither side ever falls back to plain text. A gateway with a certificate accepts no plain connection and no shared token, and one without a certificate accepts no worker key. A worker with a key of its own never sends it over a plain channel. So the gateway and all its workers change together.

### Set it up

Do this while no plan runs: it restarts the gateway and the workers, and a worker that stops ends its containers. In this example the gateway's machine has the address `192.0.2.10`, and one worker is called `gpu-1`.

1. **Make a certificate for the gateway**, on its machine and as its account. If your organization makes certificates, take one of those, as PEM files and with a private key that has no passphrase. Else make one that signs itself:

   ```sh
   cd <KHAI_WORK_DIR>
   openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days 825 \
     -subj "/CN=khai-gateway" -addext "subjectAltName=IP:192.0.2.10,IP:127.0.0.1" \
     -keyout worker-channel.key -out worker-channel.pem
   ```

   `subjectAltName` lists every address that a worker has as its `KHAI_HOST`. A worker on the gateway's own machine uses `127.0.0.1`.
2. **Name both files in the gateway's `.env`.** A relative path is below `KHAI_WORK_DIR`, the only folder that a gateway in a container or a sandbox sees.

   ```sh
   KHAI_WORKER_LISTENER_CERTIFICATE=worker-channel.pem
   KHAI_WORKER_LISTENER_KEY=worker-channel.key
   ```
3. **Make a key for each worker**, also as the gateway's account. The command shows the key only this once, because KHAI keeps only a digest of it.

   ```sh
   khai worker add gpu-1
   ```
4. **Restart the gateway** so that it reads `.env` again: `systemctl --user restart khai-gateway.service` on the host, `scripts/container.sh run` with Docker, `scripts/sandbox.sh create` with OpenShell. Its first lines say that the channel is encrypted.
5. **Set up each worker again** with its key. First copy `worker-channel.pem` to the worker's machine, but never the `.key` file. Then run there, from the root of the clone:

   ```sh
   export KHAI_TARGET_ROOT=$HOME/khai-worker
   export KHAI_HOST=192.0.2.10 KHAI_HOST_PORT=2333
   export KHAI_WORKER_ID=gpu-1
   export KHAI_WORKER_TOKEN=<the key of gpu-1>
   export KHAI_HOST_CA_FILE=$HOME/worker-channel.pem
   bash khai/integrations/compute/scripts/setup_worker.sh
   ```

   When another certificate signed the gateway's, `KHAI_HOST_CA_FILE` is that one; leave it out when the worker's machine trusts it already. The other settings of the worker, such as `KHAI_ALLOWED_IMAGES`, belong here too, as at each setup. At the end setup says `channel     encrypted`.
6. **Check it**: `khai worker list` shows the target ID of each worker that has connected.

To go back to a plain channel, empty the two settings, restart the gateway, and set up each worker again with what `khai worker token` prints.

### Keys and certificates later

| What happens | What to do |
| --- | --- |
| A new worker | `khai worker add <worker ID>`, then the setup with this key. The gateway takes the key within seconds, without a restart. |
| A key leaked, or a worker is gone | `khai worker remove <worker ID>`. The gateway disconnects the worker within seconds, and the worker stops its containers when it had no contact for 15 minutes. If the worker stays, add it again and set it up with the new key: that alone does not restart its service. |
| A worker moves to another machine or account | Its target ID is another one then, and the gateway refuses it (`worker_target_changed`). Remove the worker and add it again. |
| The certificate ends | Put the new files in place of the old ones and restart the gateway, which reads them only when it starts. If the certificate signs itself, set up the workers first with a `KHAI_HOST_CA_FILE` that holds the old and the new certificate, one after the other: they then accept both. |

The gateway keeps the workers in `KHAI_WORK_DIR/worker-keys.json` (mode `0600`): a SHA-256 digest of each key, when it was added, and the user, workspace and target ID that belong to it.

### When a worker does not connect

The worker keeps trying with the usual delays. Its log has a line `Cannot connect to host … (<reason>, attempt N)`, and before it once what to do:

| Reason in the worker's log | Cause |
| --- | --- |
| `host_certificate_refused` | The worker does not accept the gateway's certificate: it has another `KHAI_HOST_CA_FILE`, the certificate has ended, or it does not hold the address `KHAI_HOST`. |
| `host_tls_failed` | The worker has a key of its own, but the gateway opens no encrypted channel. |
| `host_answer_invalid` | The other way round: the worker has the site's token, and the gateway's channel is probably encrypted. |
| `worker_login_refused` | The gateway does not know the key, for instance because it was removed. |
| `worker_channel_mismatch` | The login of the worker and its settings do not fit: a key without an encrypted channel, or the site's token with one. The worker sends nothing then. |
| `host_ca_unavailable`, `worker_token_unavailable` | The worker cannot read `host-ca.pem` or `worker-token` in its folder. |

The gateway's log says `Refused the registration of worker '…': … (<reason>)` when the key is right but the worker registers as somebody else:

| Reason in the gateway's log | Cause |
| --- | --- |
| `worker_key_mismatch` | The key was made for another worker ID. |
| `worker_target_changed` | The worker had another target ID, user or workspace when it connected first. |
| `worker_target_taken` | The target ID belongs to another worker that has a key. |
| `worker_key_removed` | The key was removed while the worker connected. |

## Host composition example

The host does no provisioning. It runs a `HostWorkerListener`, and builds a `RegisteredComputePlugin` for a worker that registers with it. This is an async application body; supply a reachable address and the paths. The operator must have run the setup script with `KHAI_HOST`/`KHAI_HOST_PORT` equal to the listener's address, `KHAI_WORKER_TOKEN` the listener's token, `KHAI_WORKER_ID` and `KHAI_TARGET_ID` equal to `worker_id` and `target_id` below, and `KHAI_USER_ID`/`KHAI_WORKSPACE_ID` equal to the scope.

```python
from pathlib import Path

from khai.core.contracts.scope import AccessScope
from khai.integrations.compute.backends.registered import RegisteredComputePlugin
from khai.integrations.compute.connections import HostWorkerListener
from khai.integrations.compute.controller import ComputeController
from khai.integrations.compute.journal import JobJournal
from khai.integrations.compute.logins import SharedToken

scope = AccessScope(user_id="developer", workspace_id="demo")
worker_id, target_id = "worker-1", "gpu-server"
host_ip, host_port = "192.0.2.10", 43123  # Replace with the reachable host interface.
logins = SharedToken(Path("/home/developer/.local/state/khai/worker-token"))
logins.ensure()  # Makes the token the first time. Set the worker up with it (KHAI_WORKER_TOKEN).
listener = HostWorkerListener(host_ip, host_port, logins=logins)  # Open enrollment; see the allowlist note below.
await listener.start()
try:
    plugin = RegisteredComputePlugin(scope, target_id, listener=listener, worker_id=worker_id)
    await listener.wait_for_worker(worker_id, timeout_seconds=60)
    controller = ComputeController(
        scope=scope,
        plugins={target_id: plugin},
        journal=JobJournal(Path("/home/developer/.local/state/khai/controller.sqlite")),
    )
    # Perform Project/Job work while the host listener remains active.
finally:
    await listener.close()
```

This is the plain channel. For the encrypted one, give the listener `logins=WorkerKeys(Path("…/worker-keys.json"))` and `certificate=HostCertificate(certificate=…, key=…)` (`compute/tls.py`).

The plugin may be constructed before the worker connects; requests sent before registration fail as retryable not-sent errors.

Allowlist variation: construct the listener with `HostWorkerListener(host_ip, host_port, workers=(WorkerBinding(worker_id=worker_id, scope=scope, target_id=target_id),))`. Only those identities may register, and the plugin's scope/target must equal its binding, otherwise construction fails `compute_binding_mismatch`. An empty `workers` tuple is rejected rather than treated as open enrollment.

`RegisteredComputePlugin` takes either a `listener` (with `worker_id`) or an injected `transport`, never both (`invalid_compute_transport`); a `worker_id` without a listener is also refused. For a worker on the host's own machine, start the listener on `127.0.0.1` or `::1`, give the worker that same `KHAI_HOST`, and pass `require_loopback=True` to make construction fail `invalid_local_worker_transport` if the listener is bound to anything else. The default `require_loopback=False` allows any bind.

If the host application runs inside a sandbox, configure an address reachable from the target. This implementation does not create sandbox routing or firewall rules. A loopback worker requires a shared loopback network namespace with the host; otherwise run the worker on a separate machine and use a routable address.

## Project and Job lifecycle

- `prepare_project(ProjectSpec)` records intent and returns the Project identity. Poll `get_project` for readiness; preparation includes pulling the approved digest when absent, starting the persistent container and confirming it is usable. `PULLING`, `STARTING` and `READY` describe those stages.
- `submit(JobSpec)` executes the selected command inside that container. The immutable image/mount/resource/Docker-option profile must match the Project.
- One Job is active per Project. During execution the Project is `RUNNING`; after confirmed completion it returns to `READY` if the container remains usable. Later Jobs and Runs reuse that container.
- `close_project` stops an idle Project. Active or uncertain execution blocks graceful close.
- `cancel_project` persists stop intent, rejects new Jobs and stops the whole container. Terminal confirmation follows Docker observation.
- `cancel(job)` asks one Job's operation to end, with the file it looks for (`ContainerSpec.cancel_file`); the container stays. A Job that names no such file is refused with `job_cancel_unsupported`. `progress(job)` is the newest line that the operation wrote about how far it is (`ContainerSpec.progress_file`).
- Terminal Projects do not reopen implicitly. Preparation failures before container-create intent remain `PULLING` with a safe cause code; transient failures are retryable, while deterministic image/configuration failures require remediation. An explicit identical `prepare_project` retries preparation. Recovery must reconcile accepted execution rather than automatically repeating it.
- Cancelling preparation or stopping WorkerService stops waiting for image download promptly. Docker SDK download I/O may finish populating the local image cache in the background; its completion cannot create or start a cancelled Project. Image-download concurrency is bounded.

`get`, `result` and bounded `logs` return execution evidence. Exit zero proves process completion, not CV-model quality. Bind-mount sources are target-host paths. Artifact staging/publication belongs to Storage Controller; compute does not fabricate artifact references or implicitly transfer datasets.

### Docker options

`ContainerSpec.docker_options` is an immutable JSON mapping supplied by the caller, suitable for application/CLI forwarding. The Docker adapter validates and translates `shm_size` (positive bytes or a size such as `2g`), `ipc_mode`, `network_mode`, `ulimits` (`name`, `soft`, `hard`), `init`, `read_only`, `user`, `hostname`, `pids_limit`, and three that only take rights away: `cap_drop` (only `["ALL"]`), `cap_add` (only with it, and only `CHOWN`, `DAC_OVERRIDE`, `FOWNER`, `FSETID`, `KILL`, `SETGID` and `SETUID`, which Docker grants by default anyway) and `security_opt` (only `["no-new-privileges:true"]`). Host and container-sharing IPC/network modes are rejected. Use `shm_size` for shared-memory capacity, and `bridge`, `none` or a named Docker network for network selection. Unknown settings are rejected rather than silently ignored. Every container the adapter creates with a network (any mode but `none`) also gets the host entry `host.docker.internal:host-gateway` (`HOST_GATEWAY_ALIAS`; Docker 20.10 or later), framework-owned, so its operations reach a server on the worker's machine that listens on its interfaces; containers created before this keep their hosts until their Project ends. `user` may explicitly select container root; it can modify writable approved bind mounts in this trusted-environment design. Configure non-root users and read-only mounts when that access is inappropriate.

Framework-managed fields—image, command, mounts, GPU/resource selection, container identity, ownership labels and removal/restart lifecycle—remain explicit contract fields. Extra options cannot override them or bypass the mount/image launch policy. Docker options participate in the immutable Project profile and request digest.

### Project execution-time budget

`ProjectSpec.execution_budget_seconds` optionally limits cumulative GPU Job execution time. A non-null `execution_budget_group` makes the allowance shared by all image Projects and recovery generations within the same scope, target and Plan. Worker admission and the watchdog use the durable aggregate, including closed Projects; all active members are fenced before stop effects, and exhausted groups cannot admit new Projects or Jobs. `ProjectSnapshot.execution_seconds` reports usage; `accounting_uncertain` identifies incomplete timing evidence and `stop_reason` records a stop decision.

- A 10-minute Job using two GPUs consumes **10 minutes**, not 20 GPU-minutes.
- Count wall time while a GPU Job executes, including CPU/I/O waits within that Job. Exclude CPU-only Jobs, image pulling, container startup and idle gaps between Jobs.
- Preserve usage across Jobs, Runs and WorkerService restarts. GPU sharing is permitted; the framework does not claim exclusive machine-wide allocation or measured GPU utilization.
- Enforce the budget on the worker independently of host connectivity. Persist stop intent, reject additional work and stop the Project container when exhausted.
- When exact completion timing cannot be recovered, preserve uncertainty and conservative budget accounting instead of resetting usage or inventing a finish time.

## Persistence and recovery

Host and worker journals are local SQLite files. Keep distinct Project and Job journal files; do not put control journals on a network filesystem. Persist submission/start/stop intent before the corresponding external action.

| Failure | Recovery behavior |
| --- | --- |
| WorkerService restarts while its container is alive | Read stored Project/container/exec identities, inspect Docker, recover available outcomes and reconcile budget/deadline before accepting more work. |
| Container crashes while WorkerService stays alive | Persist observed exit code, OOM/error metadata and a bounded private log tail before removing its container. Job completion still requires evidence from that execution. |
| Completion record disappears | Keep the Job outcome `UNKNOWN`; stopping its container does not prove success or a particular exit result. |
| Service stops during cancellation/cleanup | Resume the persisted stop/cleanup intent and confirm the actual state. Closed/cancelled containers are removed during normal operation after evidence/accounting is preserved; startup retries incomplete owned cleanup. |
| Project or Job identity journal is missing | Refuse startup before creating replacement journals. Restore metadata explicitly; missing ownership records do not authorize discovering or deleting arbitrary containers. |
| Job journal is corrupt | A journal SQLite cannot read (damaged pages, or a file that is not a database) fails the open as `job_journal_corrupt`: the worker refuses startup and logs `Worker service failed: job_journal_corrupt` with the message "Job journal is corrupt and cannot be read ..."; the file is left as it is. Restore it from a backup, or move it aside, and reconcile its Jobs before running them again. A single record that cannot be decoded (`invalid_job_record`) or that does not match its indexes (`job_identity_conflict`) names its Job by plan, Job and submission id, in the message and in the error details (`plan_id`, `project_id`, `run_id`, `job_id`, `submission_key`, those known); never the file path or the record's contents. Other SQLite failures stay `job_journal_failed`. |
| Timing state is missing or corrupt | Preserve uncertainty, persist stop intent for known active Projects and stop their owned containers before refusing startup. Never create a fresh budget over existing history. |
| Host connection is lost | Keep the worker-side deadline and budget enforcement active. Reconnect for observation without replaying uncertain operations. |

The default host-contact safeguard is **900 seconds**. Successful application-level host acknowledgements persist their observation times through an ordered bounded queue, independently of Docker/lifecycle locks. Delayed writes do not manufacture fresh contact time. A genuine gap stays latched until every affected Project has a durable stop fence; only then may a fresh contact permit future Projects. WebSocket Ping/Pong only measures transport liveness. Expiry commits a stop reason and prevents new work; a late reconnect does not undo an already committed stop. Service restart does not grant a fresh budget or contact deadline. The accounting journal retains execution intervals and a clock high-water mark; clock rollback triggers conservative cancellation. Automatic service restart and startup reconciliation provide recovery; while the worker process or target itself is unavailable, enforcement can be delayed.

Routine reads never scan a whole journal. The Job journal indexes each Job's Project, and the Project journal indexes each Project's plan and whether it ended, so a command or a safety pass reads only the Projects still running and the Jobs of the Projects it touches, whatever the worker's history; only startup recovery reads every record. A journal written by an earlier version is migrated in place when a newer worker or gateway first opens it, in the same transaction as the open: version 1 gains the Project column, and the Job journal's version 3 keys each row by its JobKey (canonical JSON) rather than its digest, so a row whose record is damaged still names its Job. A record that cannot be read, or whose row key is not its JobKey's digest, fails the open and leaves the file unchanged. An older build refuses a migrated journal (`unsupported_job_journal`, `unsupported_project_store`), so a downgrade needs the journal files from before the upgrade.

The worker deletes a plan from its journals once every Project of the plan ended more than `finished_plan_retention_seconds` ago (worker.json; default 259200, three days; one hour to ten years): first the plan's Jobs, then the GPU intervals of its Projects, then its Projects, so an interrupted prune is completed by the next one. The service prunes at start and then hourly, and logs `Pruned plan <plan> from the worker journals: <n> Projects and <m> Jobs, ...` for each plan. A plan stays while a container of it awaits removal or a Job of it still has a task. A pruned plan is unknown to the worker: if the host resumes it later (a failed plan can be resumed), the worker's execution budget for it starts over and a Job identity from before is no longer recognized. The host keeps its own journals, which are not pruned, and treats a missing worker record as unknown, never as permission to run a Job again.

Host journals distinguish reservation, attempted delivery, acceptance, rejection and uncertainty. `admission(handle)` retrieves the immutable worker receipt after a lost reply. Only immutable profile/policy failures or a stopped Project create a durable rejection. Readiness, storage and engine faults proven to precede reservation return attempt-scoped `not_dispatched` evidence without poisoning the Job identity. A durable rejected identity remains rejected; changed work uses a new Job identity. JSON-RPC request IDs correlate attempts and do not replace the durable Job/submission identity. Calls are not automatically replayed after timeout or disconnect.

Stop/remove 404 is accepted only after reinspection confirms absence; remove409 is retried. Terminal status remains readable while cleanup retries. Project crash errors expose exit code and OOM status; raw engine messages and log tails remain private. A stop that remains unconfirmed exposes a typed pending diagnostic and recurring bounded warnings; it never becomes terminal merely because attempts or time have accumulated.

Docker exec output cannot generally be reattached after service failure. Retained logs indicate incompleteness; command/environment data and logs remain private execution evidence. No global image pruning is performed during recovery.

## Launch policy

**Images.** A worker starts only the images on its own list, `allowed_images` in `worker.json`. The host cannot change the list; only the worker's administrator can, by running the setup again.

| Entry | Allows |
| --- | --- |
| A repository: `nvcr.io/nvidia/tao/tao-toolkit` | Every image in this repository, so a new version needs no new setup. |
| One image with its digest: `nvcr.io/nvidia/tao/tao-toolkit@sha256:…` | This image only. |

Setup always lists KHAI's own images (`KHAI_IMAGES` in `compute/workers/settings.py`) and adds those of `KHAI_ALLOWED_IMAGES`. Names are compared as they are written, so give a repository exactly as the site's image list has it; a tag in front of a digest does not count, and an entry with only a tag is refused at setup. For another image the readiness check says `image_not_allowed` and names the repository to add, and the worker refuses the Project or the Job before it records or pulls anything. Containers that already run can still be stopped after their image was taken off the list. A `worker.json` without a list allows no image. khai.core also requires every reference to carry a SHA-256 digest, so a tag alone is refused as `unpinned_container_image` before the request reaches the worker.

**Mounts.** Worker configuration requires explicit `allowed_mount_roots`; empty roots permit no mounts. Its optional `data_dir` must lie inside one of them, so the data directory mount passes the same checks; a worker.json without it (written before the setting existed) still loads, but that worker refuses transfers and `data_dir_mount`. A mount root may not contain the worker's own target root or the source checkout it was installed from (setup refuses it as `mount_root_contains_worker_sources`), so an agent-requested container cannot reach the venv, `worker.json`, the journals or the installed sources. Resolve target paths to prevent symlink escape; reject host root, socket mounts and directories exposing the Docker socket. Check policy before admission and launch. Keep cancellation/status usable for accepted work after a policy change.

Allowed roots and their contents must remain controlled by the trusted target administrator. These launch checks are not isolation against an account with direct Docker access. An allowed image also does not imply that arbitrary CV operations are qualified; the operation contract belongs to the Execution Controller.

## Verification

Tests use real local WebSocket connections, SQLite journals and fake Docker boundaries, with setup exercised through a controlled command boundary. They cover request correlation, disconnect/recovery, `RegisteredComputePlugin` construction rules, setup receipts, persistent state, Project reuse, cancellation and execution-time accounting. Integration tests exercise real heartbeat acknowledgements and expiry without host polling, and observe `PULLING` over the command channel while a controlled image download is blocked. Setup tests do not install packages or start real system services. Generated-unit parsing requires Linux/systemd and is explicitly skipped elsewhere.

Real Ubuntu provisioning, Docker/GPU execution, worker enrollment over a real network and end-to-end DEFT qualification require a target and are not established by controlled tests. Install the declared `compute` extra for transport/worker dependencies. A packaging test checks that `setup_worker.sh`, `setup_worker.py` and `khai-worker.service.in` are included in the wheel.

## Telemetry

- Host `ComputeController` command observations and worker execution evidence are separate. A command
  observation ending with `completed` means its method returned; only committed Project/Job snapshots
  establish lifecycle or terminal outcomes. Stop-request/gate-close evidence never means termination.
- Workers write incrementally to `state_dir/telemetry.sqlite`, independently of their control journals.
  Project/Job snapshot records use stable identities and are projected again at recovery, so the latest
  committed outcome can be recovered if the process ended between its control commit and diagnostic enqueue.
  Completed GPU accounting intervals are re-projected at recovery with stable IDs as well.
  An unavailable/corrupt telemetry database logs a diagnostic warning and does not block worker recovery or its safety watchdog.
  This is diagnostic projection, not an atomic second control journal or a promise to recover every intermediate sample.
- Records include UTC occurrence and collector receipt times, source/scope and execution IDs. Duration spans
  use the emitting worker's monotonic clock. Project/Job age is a separate same-worker wall-clock estimate;
  no precise duration is inferred by subtracting timestamps from different hosts.
- Job execution timing measures the operation on the worker, separately from submission calls. Admission-to-execution
  time includes pre-execution staging. Project budget usage stays elapsed GPU Job seconds, independent of GPU count.
  Closed GPU-accounting intervals are emitted once by stable identity; derived GPU-hours multiply by explicitly
  requested device count only. Selector `all` keeps that count and derived GPU-hours unavailable. Recovery retains
  uncertain accounting and reports a lost monotonic timer as unavailable.
- `ResourceMonitoring` belongs to the ExecutionWorker. It takes a baseline after the first Project's durable
  reservation and before image pull/container startup, then samples internally every `worker.json`
  `telemetry_sample_seconds` (default `300.0`, five minutes; minimum one second). No window sample is taken while
  the worker is idle; the system health check still runs on the same interval.
  Overlapping Projects share one active window; only the last Project's terminal state **and confirmed container
  cleanup** end it. One resource summary is emitted for that window, rather than a telemetry row for every sample.
- The summary describes worker CPU/RAM, GPU/VRAM and filesystem capacity/usage for the configured worker data
  volume (`data_dir`, or `state_dir` when no data directory is configured). These are machine/device/filesystem
  observations, **not** isolated per-Job attribution or directory-size measurements. Other workloads may affect them.
  Unsupported measurements stay unavailable. The summary retains baseline and peak/P50 measurements and
  baseline-relative changes where available; it does not infer an idle baseline after recovering running Projects.
- Worker shutdown checkpoints and pauses an unfinished window without claiming Project completion. Recovery
  restores that aggregate before container reconciliation, marks the observation gap, and waits for confirmed
  cleanup of any previously tracked terminal Project. Broken probes/checkpoints never disable recovery, stop
  gates or the safety watchdog; bounded diagnostic failures are logged without private exception payloads.
  Failed finish notifications retry separately with bounded backoff, without the lifecycle lock or repeating
  container cleanup. Shutdown cancels those retries before checkpointing the unfinished window.
- Container exit code/OOM facts are included; private logs, arguments, environment values and presigned URLs are
  not telemetry. Transfer records count completed objects' bytes; a failed partial object is not falsely counted
  as a complete transfer.
- `worker.telemetry` sends bounded batches over the existing WebSocket. The host validates registration scope,
  source and target, then acknowledges only after SQLite commits. Reconnect retries retained records and host
  deduplication uses stable event identities. A persisted delivery cursor advances after the exact acknowledgement.
  Slow telemetry writes do not hold the heartbeat or command reader; unavailable delivery retains records for retry.
- Host and worker telemetry has no TTL and no automatic pruning, including completed resource summaries. Delivery does not
  delete the worker copy. Gateway export/deletion operates on the gateway's collector; remote worker copies remain
  separate retained stores. Host deletion retains identity-only tombstones so a lost delivery ACK cannot resurrect
  deleted payloads. Control journals, conversations and artifacts are never deleted by telemetry operations.

Controlled tests exercise SQLite persistence, lost acknowledgements, reconnection, replay deduplication,
partition validation, slow collection alongside live heartbeats, cancellation and recovery. Real Docker/GPU
hardware collection and remote-network performance require qualification on the deployment target.
