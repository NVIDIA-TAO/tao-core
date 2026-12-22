# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker-owned OpenShell sandboxes for CPU and GPU Projects."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import shutil
import sqlite3
import stat
import threading
import time
import uuid
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from khai.core.contracts.jobs import ContainerSpec
from khai.core.contracts.worker_channels import validate_target_images
from khai.core.errors import CapabilityError, ConflictError, KhaiError, ProviderError, ValidationError
from khai.core.interfaces.sandbox import MAX_SNAPSHOT_BYTES
from khai.integrations.compute.cpu_jobs import (
    CPU_CREDENTIAL,
    CPU_WORKDIR,
    CpuCommand,
    decode_cpu_command,
    session_command,
    validate_cpu_job,
    validate_cpu_project,
)
from khai.integrations.compute.workers import _cpu_workspace, _openshell_gpu, _openshell_target
from khai.integrations.compute.workers.policy import LaunchPolicy
from khai.integrations.compute.workers.runtime import ContainerObservation, ExecObservation
from khai.integrations.compute.workers.target_policy import admit_target
from khai.integrations.preflight.probes import require_free_gpus
from khai.integrations.sandbox import session_confine as confine
from khai.integrations.sandbox.openshell import (
    MAX_OUTPUT_BYTES,
    PROBE,
    TIMEOUT_EXIT_CODE,
    WORKSPACE,
    OpenShellSandboxSettings,
    OutputCapture,
    sandbox_spec,
)

if TYPE_CHECKING:
    from khai.integrations.compute.target_session import WorkerExchange
    from khai.integrations.compute.workers.gpu_policy import OpenShellGpuLaunchPolicy
    from khai.integrations.compute.workers.target_policy import OpenShellTargetLaunchPolicy

_Exchange = Callable[[str, str, bytes], bytes]
_SESSION_WORKDIR = CPU_WORKDIR + "/work"

# Run as the same sandbox user, before accepting a command. No host checks substitute
# for the limits visible to this process. The launcher also narrows every invocation.
_CPU_PROBE = PROBE + """
if (os.getgid() == 0 or os.getcwd() != '/sandbox' or
        any(pathlib.Path('/dev').glob('nvidia*')) or os.path.exists('/dev/dri') or
        os.path.exists('/var/run/docker.sock') or os.access('/usr', os.W_OK)):
    raise SystemExit(1)
"""


@dataclass(frozen=True, kw_only=True)
class OpenShellLaunchPolicy(LaunchPolicy):
    """Authorize CPU sessions and optional private targets. Callers cannot mount host paths."""

    image: str
    target_images: tuple[str, ...] = ()
    allowed_mount_roots: tuple[Path, ...] = ()
    docker_socket: Path = Path("/var/run/docker.sock")

    def __post_init__(self) -> None:
        super().__post_init__()
        ContainerSpec(image=self.image, argv=("python3",))
        if self.target_images != ():
            validate_target_images(self.target_images)
        if self.allowed_mount_roots or self.data_dir is not None:
            raise ValidationError("invalid_launch_policy", "OpenShell CPU workers cannot mount host paths")

    def validate(self, container: ContainerSpec) -> None:
        if isinstance(container, ContainerSpec) and "openshell_target" in container.docker_options:
            admit_target(container, self.target_images, {}, job=False)
            return
        validate_cpu_project(container, self.image)

    def validate_job(self, container: ContainerSpec) -> None:
        if isinstance(container, ContainerSpec) and "openshell_target" in container.docker_options:
            admit_target(container, self.target_images, {}, job=True)
            return
        validate_cpu_job(container, self.image)

    def check_source(self, source: Path) -> Path:
        raise CapabilityError("mount_source_not_allowed", "OpenShell CPU workers have no host mounts")


def _sandbox_labels(labels: Mapping[str, str]) -> dict[str, str]:
    """Encode full SHA-256 identities within OpenShell's 63-character label limit."""
    encoded = dict(labels)
    for key in ("khai.project", "khai.profile"):
        value = encoded.get(key)
        if value is not None and len(value) == 64:
            encoded[key] = base64.b32encode(bytes.fromhex(value)).decode("ascii").rstrip("=").lower()
    return encoded


def _spec(image: str) -> Any:
    from openshell._proto import openshell_pb2 as wire

    spec = sandbox_spec(OpenShellSandboxSettings(image=image))
    spec.policy.landlock.compatibility = "hard_requirement"
    spec.policy.process.run_as_user = "sandbox"
    spec.policy.process.run_as_group = "sandbox"
    spec.restart_policy = wire.SANDBOX_RESTART_POLICY_NEVER
    # Keep the Project available for the worker's one exec, with an independent
    # upper bound if both the controller and worker disappear.
    spec.command.extend(("python3", "-I", "-B", "-c", "import time; time.sleep(900)"))
    return spec


def _launcher(argv: tuple[str, ...], inputs: int | None = None) -> list[str]:
    rules = {
        "read": confine.SYSTEM_READ,
        "write": [CPU_WORKDIR if inputs is None else _SESSION_WORKDIR, "/dev/null"],
        "memory_bytes": 4 * 1024**3, "supervise": True,
    }
    if inputs is not None:
        rules["snapshot_inputs"] = inputs
    return [
        "python3", "-I", "-B", "-c", Path(confine.__file__).read_text(encoding="utf-8"),
        json.dumps(rules), "--", *argv,
    ]


def _helper() -> list[str]:
    return [
        "python3", "-I", "-S", "-B", "-c", Path(_cpu_workspace.__file__).read_text(encoding="utf-8"),
        str(MAX_SNAPSHOT_BYTES),
    ]


def _capture(client: Any, name: str) -> bytes:
    """Accept only complete output from the post-supervision snapshot helper."""
    data = bytearray()
    with closing(client.exec_stream(
        name, _helper(), workspace=WORKSPACE, workdir=CPU_WORKDIR, no_login_shell=True, timeout_seconds=15,
    )) as events:
        for event in events:
            if hasattr(event, "exit_code"):
                if event.exit_code == 0 and data[64:65] == b"\n":
                    raw = bytes(data[65:])
                    if raw and hashlib.sha256(raw).hexdigest().encode() == data[:64]:
                        return raw
                break
            if event.stream != "stdout" or len(data) + len(event.data) > MAX_SNAPSHOT_BYTES + 65:
                break
            data.extend(event.data)
    raise ProviderError("exec_evidence_lost", "Cannot capture the CPU workspace")


@contextmanager
def _rpc(code: str = "openshell_unavailable") -> Iterator[None]:
    """Keep SDK exceptions and endpoint details out of logs and public errors."""
    try:
        yield
    except KhaiError:
        raise
    except Exception:
        raise ProviderError(code, "OpenShell could not confirm the operation") from None


class _Runtime:
    """Blocking SDK boundary. The Project journal owns stop intent and execution admission.

    The SDK takes names for mutations. Reserve a fresh, unguessable name before creating
    anything. Associate it with the returned immutable ID, and use a dedicated, exclusive
    OpenShell workspace. Never infer a terminal result from disappearance or disconnection.
    """

    requires_confirmed_removal = True
    target_worker = False
    image: str | None = None

    def __init__(
        self, *, policy: OpenShellLaunchPolicy | OpenShellGpuLaunchPolicy | OpenShellTargetLaunchPolicy,
        state_dir: Path, client: Any = None,
    ) -> None:
        self.policy = policy
        self.gpu_devices = getattr(policy, "gpu_devices", None)
        self.target_images = getattr(policy, "target_images", ())
        self._folder = state_dir / "openshell"
        self._client = client
        self._pending: dict[str, tuple[str, CpuCommand] | ContainerSpec] = {}
        self._active: set[str] = set()
        self._lock = threading.Lock()
        self._interrupted = False
        self._target_exchange: WorkerExchange | None = None
        self._transfers: dict[str, threading.Event] = {}
        self._results: dict[str, tuple[str, dict, dict]] = {}
        self._closing: set[str] = set()

    @contextmanager
    def _store(self) -> Iterator[sqlite3.Connection]:
        """Keep identities and exit facts in worker-only storage, never script content."""
        try:
            self._folder.mkdir(mode=0o700, exist_ok=True)
            info = self._folder.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise OSError
            with closing(sqlite3.connect(self._folder / "runtime.sqlite", timeout=5)) as db, db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA foreign_keys=ON")
                db.execute(
                    "CREATE TABLE IF NOT EXISTS sandboxes_v1 ("
                    "project TEXT PRIMARY KEY, name TEXT UNIQUE NOT NULL, labels TEXT NOT NULL,"
                    "sandbox_id TEXT UNIQUE, exec_id TEXT UNIQUE, exit_code INTEGER,"
                    "deleted INTEGER DEFAULT 0)"
                )
                # Preserve the original disposable CPU journal. GPU and target Projects pin a startup
                # profile (never a Job payload) and retain every completed exec separately.
                db.execute(
                    "CREATE TABLE IF NOT EXISTS gpu_bindings_v1 ("
                    "project TEXT PRIMARY KEY REFERENCES sandboxes_v1(project) ON DELETE CASCADE,"
                    "image TEXT NOT NULL, profile TEXT NOT NULL, rules TEXT NOT NULL, instance TEXT)"
                )
                db.execute(
                    "CREATE TABLE IF NOT EXISTS gpu_exits_v1 ("
                    "exec_id TEXT PRIMARY KEY, exit_code INTEGER NOT NULL,"
                    "sandbox_id TEXT NOT NULL REFERENCES sandboxes_v1(sandbox_id) ON DELETE CASCADE)"
                )
                yield db
        except (OSError, sqlite3.Error):
            raise ProviderError("openshell_state_unavailable", "Cannot verify OpenShell state") from None

    def _lookup(self, value: str) -> sqlite3.Row | None:
        with self._store() as db:
            return db.execute(
                "SELECT * FROM sandboxes_v1 LEFT JOIN gpu_bindings_v1 USING(project) "
                "WHERE project=? OR sandbox_id=?", (value, value)
            ).fetchone()

    def forget_removed(self, projects: list[str]) -> None:
        """Retire deletion receipts only after the worker has pruned the corresponding Projects."""
        with self._store() as db:
            db.executemany(
                "DELETE FROM sandboxes_v1 WHERE project=? AND deleted=1",
                [(project,) for project in projects],
            )

    def _connect(self) -> Any:
        with self._lock:
            if self._client is None:
                with _rpc():
                    from openshell import SandboxClient

                    client = SandboxClient.from_active_cluster(timeout=10)
                    host, _, port = getattr(client, "_endpoint", "").rpartition(":")
                    if host not in ("localhost", "127.0.0.1", "[::1]", "::1") or not port.isdecimal():
                        client.close()
                        raise ProviderError("openshell_unavailable", "A local OpenShell gateway is required")
                    self._client = client
            return self._client

    def _health(self) -> None:
        with _rpc():
            from openshell._proto import openshell_pb2 as wire

            if self._connect().health().status != wire.SERVICE_STATUS_HEALTHY:
                raise ProviderError("openshell_unavailable", "The OpenShell service is unhealthy")

    def check_gpus_free(self, gpu_devices: tuple[str, ...]) -> None:
        """Check an exclusive GPU Project against the physical devices of this enrollment."""
        if not gpu_devices:
            return
        if not self.gpu_devices:
            raise CapabilityError("invalid_gpu_devices", "This worker has no enrolled GPUs")
        require_free_gpus(self._uuids(gpu_devices))

    def fetch_image(self, image: str) -> str:
        """This runtime cannot pull or resolve arbitrary workflow images."""
        raise CapabilityError("image_pull_unsupported", "Preload the approved OpenShell image")

    def pull_image(self, profile: ContainerSpec) -> None:
        raise CapabilityError("image_pull_unsupported", "Preload the approved OpenShell image")

    def _get(self, row: sqlite3.Row, *, expected: Any = None) -> Any:
        """Check actual image and labels, and the loaded policy before every launch.

        The public SandboxRef drops the spec. Use the SDK's typed read RPCs, failing
        closed on incompatible clients or services. The cleanup path checks ownership
        even if a later policy change has made the sandbox ineligible for execution.
        """
        with _rpc():
            import grpc
            from openshell._proto import openshell_pb2 as wire

            client = self._connect()
            request = wire.GetSandboxRequest(name=row["name"])
            request.workspace_scope.workspace = WORKSPACE
            try:
                sandbox = client._stub.GetSandbox(request, timeout=10).sandbox
            except grpc.RpcError as error:
                if error.code() == grpc.StatusCode.NOT_FOUND and row["sandbox_id"]:
                    return None
                raise
            meta = sandbox.metadata
            if (
                not meta.id or meta.workspace != WORKSPACE or meta.name != row["name"]
                or (row["sandbox_id"] and meta.id != row["sandbox_id"])
                or any(meta.labels.get(k) != v for k, v in _sandbox_labels(json.loads(row["labels"])).items())
                or sandbox.spec.template.image != (row["image"] or self.image)
            ):
                raise ConflictError("container_identity_conflict", "OpenShell sandbox identity changed")
            if not row["sandbox_id"]:
                # An interrupted create can be reconciled for cleanup only. The worker
                # refuses to run a Project without its original creation receipt.
                with self._store() as db:
                    db.execute(
                        "UPDATE sandboxes_v1 SET sandbox_id=? WHERE name=? AND sandbox_id IS NULL",
                        (meta.id, meta.name),
                    )
            if expected is not None:
                from openshell._proto import sandbox_pb2 as policies

                status = sandbox.status
                spec = sandbox.spec
                # A revision may omit its policy body. GetSandboxConfig returns
                # the effective policy, including any gateway override.
                effective = client._stub.GetSandboxConfig(
                    policies.GetSandboxConfigRequest(name=meta.name, workspace_scope=request.workspace_scope),
                    timeout=10,
                )
                loaded = client._stub.GetSandboxPolicyStatus(
                    wire.GetSandboxPolicyStatusRequest(
                        sandbox=meta.name, workspace_scope=request.workspace_scope,
                    ),
                    timeout=10,
                )
                if (
                    status.phase != wire.SANDBOX_PHASE_READY or status.restart_count
                    or not status.current_policy_version
                    or not effective.configuration_admitted or effective.configuration_error
                    or effective.workspace != WORKSPACE
                    or effective.policy_source != policies.POLICY_SOURCE_SANDBOX
                    or effective.global_policy_version or effective.policy != expected.policy
                    or effective.version != status.current_policy_version
                    or loaded.active_version != status.current_policy_version
                    or loaded.revision.version != loaded.active_version
                    or loaded.revision.status != wire.POLICY_STATUS_LOADED
                    or spec.command != expected.command
                    or spec.providers or spec.tty or spec.environment != expected.environment
                    or spec.resource_requirements != expected.resource_requirements
                    or spec.template != expected.template
                    or spec.restart_policy != expected.restart_policy
                    or (row["profile"] is not None and (
                        not status.main_process_instance_id
                        or row["instance"] not in (None, status.main_process_instance_id)
                    ))
                ):
                    raise CapabilityError("sandbox_policy_failed", "OpenShell launch policy mismatch")
            return sandbox

    def _prepare(
        self, profile: ContainerSpec, name: str, labels: Mapping[str, str], spec: Any,
        rules: str | None = None,
    ) -> tuple[Any, Any]:
        """Persist a reservation before creation. A lost reply never causes another create."""
        app = "khai-gpu" if rules is not None else "khai-cpu"
        if "openshell_target" in profile.docker_options:
            app = "khai-target"
        # OpenShell caps names at 19 characters. Keep 80 random bits and the role in the labels.
        sandbox = "kh-" + base64.b32encode(os.urandom(10)).decode("ascii").lower()
        tags = {**labels, "app": app, "owner": uuid.uuid4().hex}
        with self._store() as db:
            db.execute(
                "INSERT INTO sandboxes_v1 (project,name,labels) VALUES (?,?,?)",
                (name, sandbox, json.dumps(tags)),
            )
            if rules is not None:
                db.execute(
                    "INSERT INTO gpu_bindings_v1(project,image,profile,rules) VALUES (?,?,?,?)",
                    (name, profile.image, json.dumps(profile.to_dict()), rules),
                )
        client = self._connect()
        with _rpc("openshell_outcome_unknown"):
            ref = client.create(workspace=WORKSPACE, name=sandbox, labels=_sandbox_labels(tags), spec=spec)
            if not ref.id or ref.name != sandbox or ref.workspace != WORKSPACE:
                raise ConflictError("container_identity_conflict", "Invalid OpenShell creation receipt")
            with self._store() as db:
                db.execute("UPDATE sandboxes_v1 SET sandbox_id=? WHERE name=?", (ref.id, sandbox))
            client.wait_ready(sandbox, workspace=WORKSPACE, timeout_seconds=20)
            row = self._lookup(ref.id)
            actual = self._get(row, expected=spec) if row is not None else None
            if actual is None:
                raise ProviderError("openshell_unavailable", "OpenShell sandbox disappeared")
            return actual, client

    def inspect_container(self, name_or_id: str) -> ContainerObservation | None:
        row = self._lookup(name_or_id)
        if row is None:
            if name_or_id.startswith("khai-project-"):
                return None
            raise ProviderError("openshell_state_unavailable", "Unknown OpenShell sandbox identity")
        if row["deleted"]:
            self._release_removed(row)
            return None
        sandbox = self._get(row)
        if sandbox is None:
            with self._store() as db:
                db.execute("UPDATE sandboxes_v1 SET deleted=1 WHERE name=?", (row["name"],))
            self._release_removed(self._lookup(name_or_id))
            return None
        from openshell._proto import openshell_pb2 as wire

        image = sandbox.spec.template.image
        return ContainerObservation(
            container_id=sandbox.metadata.id, image_reference=image,
            image_id=image.rsplit("@", 1)[-1], labels=json.loads(row["labels"]),
            running=sandbox.status.phase == wire.SANDBOX_PHASE_READY,
        )

    def start_container(self, container_id: str) -> None:
        raise ConflictError("project_start_uncertain", "OpenShell sandboxes cannot be restarted")

    def stop_container(self, container_id: str, timeout_seconds: int = 10) -> None:
        # A disposable Project has no resume path. Delete directly, including descendants.
        self._delete(container_id, timeout_seconds)

    def remove_container(self, container_id: str) -> None:
        self._delete(container_id, 10)

    def _delete(self, container_id: str, timeout: int) -> None:
        with self._lock:
            if container_id in self._transfers:
                self._transfers[container_id].set()
        self._delete_sandbox(container_id, timeout)
        self._release_removed(self._lookup(container_id))

    def _delete_sandbox(self, container_id: str, timeout: int) -> None:
        row = self._lookup(container_id)
        if row is None or row["sandbox_id"] != container_id:
            raise ConflictError("container_identity_conflict", "Unknown OpenShell sandbox")
        if row["deleted"]:
            return
        with _rpc("openshell_cleanup_pending"):
            client = self._connect()
            if self._get(row) is not None:
                client.delete(row["name"], workspace=WORKSPACE, allow_missing=True)
                client.wait_deleted(
                    row["name"], workspace=WORKSPACE, timeout_seconds=timeout,
                    expected_sandbox_id=container_id,
                )
                if self._get(row) is not None:
                    raise ProviderError("openshell_cleanup_pending", "Sandbox deletion is unconfirmed")
            with self._store() as db:
                db.execute("UPDATE sandboxes_v1 SET deleted=1 WHERE sandbox_id=?", (container_id,))
            with self._lock:
                self._pending.pop(row["exec_id"], None)

    def container_logs(self, container_id: str, *, tail: int = 100, max_bytes: int = 65536) -> bytes:
        raise ProviderError("container_logs_unavailable", "Only private Job output is available")

    def interrupt_streams(self) -> None:
        """Interrupt outstanding reads on shutdown. Reconciliation can still connect to stop Projects."""
        with self._lock:
            for event in self._transfers.values():
                event.set()
            self._interrupted = True
            client, self._client = self._client, None
        if client is not None:
            with _rpc():
                client.close()

    def close(self) -> None:
        """Release the SDK connection. The worker journal owns outstanding cleanup."""
        with self._lock:
            self._pending.clear()
        self.interrupt_streams()

    def create_container(self, profile: ContainerSpec, name: str, labels: Mapping[str, str]) -> str:
        self.check_ready(profile)
        if "openshell_target" in profile.docker_options:
            return self._create_target(profile, name, labels)
        return self._create_verified(profile, name, labels, profile)

    def _uuids(self, devices: tuple[str, ...]) -> tuple[str, ...]:
        return self.policy.gpu_uuids(devices) if devices else ()

    def _create_verified(
        self, profile: ContainerSpec, name: str, labels: Mapping[str, str], mounted: ContainerSpec,
    ) -> str:
        # Retain the exact admitted profile for Job matching. Only the worker
        # can derive additional, private mounts from its own local state.
        uuids = self._uuids(profile.resources.gpu_devices)
        rules = _openshell_gpu.probe_rules(mounted, uuids)
        with _rpc():
            spec = _openshell_gpu.gpu_spec(mounted, uuids)
            sandbox, client = self._prepare(profile, name, labels, spec, rules)
            _openshell_gpu.probe(client, sandbox.metadata.name, mounted, rules)
        # Without this receipt, recovery can only remove the sandbox.
        with self._store() as db:
            db.execute(
                "UPDATE gpu_bindings_v1 SET instance=? WHERE project=? AND instance IS NULL",
                (sandbox.status.main_process_instance_id, name),
            )
        return sandbox.metadata.id

    def create_exec(
        self, container_id: str, spec: ContainerSpec, secrets: Mapping[str, str] | None = None,
    ) -> str:
        self.policy.validate_job(spec)
        if secrets:
            raise ValidationError("invalid_gpu_profile", "Mounted OpenShell Jobs do not accept secrets")
        row = self._lookup(container_id)
        if not row or row["sandbox_id"] != container_id or row["deleted"] or not row["instance"]:
            raise ConflictError("container_identity_conflict", "No prepared OpenShell Project")
        profile = ContainerSpec.from_dict(json.loads(row["profile"]))
        if spec != replace(profile, argv=spec.argv):
            raise ConflictError("container_identity_conflict", "OpenShell Project profile changed")
        exec_id = str(uuid.uuid4())
        with self._store() as db:
            # A claim survives a lost RPC, a restart or an abandoned iterator. Only an
            # immutable exit receipt for the previous Job permits another managed Job.
            claimed = db.execute(
                "UPDATE sandboxes_v1 SET exec_id=? WHERE sandbox_id=? AND deleted=0 "
                "AND exec_id IS ? AND (exec_id IS NULL OR (? AND EXISTS ("
                "SELECT 1 FROM gpu_exits_v1 e WHERE e.exec_id=sandboxes_v1.exec_id "
                "AND e.sandbox_id=sandboxes_v1.sandbox_id)))",
                (exec_id, container_id, row["exec_id"], not spec.docker_options.get("isolated_script")),
            )
            if claimed.rowcount != 1:
                raise ConflictError("gpu_project_busy", "OpenShell Project cannot accept another operation")
        with self._lock:
            self._pending[exec_id] = spec
        return exec_id

    def start_exec(self, exec_id: str) -> Iterator[bytes]:
        """Claim the payload once, after the worker journal has recorded the execution ID."""
        with self._lock:
            job = self._pending.pop(exec_id, None)
            if self._interrupted or not isinstance(job, ContainerSpec):
                raise ProviderError("exec_evidence_lost", "OpenShell operation cannot be replayed")
            self._active.add(exec_id)
        return self._mounted_stream(exec_id, job)

    def _mounted_stream(self, exec_id: str, job: ContainerSpec) -> Iterator[bytes]:
        try:
            with self._store() as db:
                row = db.execute(
                    "SELECT * FROM sandboxes_v1 JOIN gpu_bindings_v1 USING(project) "
                    "WHERE exec_id=? AND deleted=0", (exec_id,),
                ).fetchone()
            if not row or not row["instance"]:
                raise ProviderError("exec_evidence_lost", "OpenShell Project is unavailable")
            profile = ContainerSpec.from_dict(json.loads(row["profile"]))
            self.policy.validate_job(job)
            if job != replace(profile, argv=job.argv):
                raise ConflictError("container_identity_conflict", "OpenShell Project profile changed")
            if "openshell_target" in profile.docker_options:
                code = yield from self._run_target(row, profile, job)
            else:
                code = yield from self._run_operation(row, profile, job)
            with self._store() as db:
                result = db.execute(
                    "INSERT INTO gpu_exits_v1 SELECT exec_id,?,sandbox_id FROM sandboxes_v1 "
                    "WHERE exec_id=? AND deleted=0", (code, exec_id),
                )
                if result.rowcount != 1:
                    raise ProviderError("exec_evidence_lost", "OpenShell Project ended before receipt")
        except Exception:
            raise ProviderError("exec_evidence_lost", "OpenShell execution could not be confirmed") from None
        finally:
            with self._lock:
                self._active.discard(exec_id)

    def _preflight(self, row: sqlite3.Row, profile: ContainerSpec) -> tuple[Any, Any]:
        if self.gpu_devices:
            self.policy.check_inventory()
        uuids = self._uuids(profile.resources.gpu_devices)
        spec = _openshell_gpu.gpu_spec(profile, uuids)
        if (_openshell_gpu.probe_rules(profile, uuids) != row["rules"]
                or self._get(row, expected=spec) is None):
            raise ProviderError("exec_evidence_lost", "OpenShell binding changed")
        client = self._connect()
        _openshell_gpu.probe(client, row["name"], profile, row["rules"])
        if self._get(row, expected=spec) is None:
            raise ProviderError("exec_evidence_lost", "OpenShell sandbox disappeared before dispatch")
        with self._lock:
            if self._interrupted:
                raise ProviderError("exec_evidence_lost", "OpenShell worker is shutting down")
        return client, spec

    def _run_operation(
        self, row: sqlite3.Row, profile: ContainerSpec, job: ContainerSpec,
    ) -> Generator[bytes, None, int]:
        client, spec = self._preflight(row, profile)
        code = yield from _openshell_gpu.stream(client, row["name"], job, row["exec_id"])
        # Wait for the whole stream, including the final event, and ensure the same
        # sandbox still owns this exit. A dropped connection never implies completion.
        if self._get(row, expected=spec) is None:
            raise ProviderError("exec_evidence_lost", "OpenShell sandbox disappeared during dispatch")
        return code

    def inspect_exec(self, exec_id: str) -> ExecObservation:
        """Return a live local stream or a durable exit. Never infer exit from sandbox state."""
        with self._lock:
            active = exec_id in self._active
        with self._store() as db:
            row = db.execute(
                "SELECT sandbox_id,exit_code FROM gpu_exits_v1 WHERE exec_id=? "
                "UNION ALL SELECT sandbox_id,exit_code FROM sandboxes_v1 "
                "WHERE exec_id=? AND (exit_code IS NOT NULL OR (deleted=0 AND ?))",
                (exec_id, exec_id, active),
            ).fetchone()
        if not row:
            raise ProviderError("exec_evidence_lost", "No trusted terminal evidence for OpenShell operation")
        return ExecObservation(
            running=row["exit_code"] is None, exit_code=row["exit_code"], pid=0,
            container_id=row["sandbox_id"],
        )

    def bind_target(self, exchange: WorkerExchange) -> None:
        """Bind once under exclusive worker ownership. Never replay a pre-restart response."""
        with self._lock:
            if (
                not (self.target_worker or self.target_images)
                or self._target_exchange is not None or self._interrupted
                or not all(callable(getattr(exchange, method, None)) for method in ("stage", "publish"))
            ):
                raise ConflictError("invalid_target_channel", "Cannot bind target streams")
            with self._store() as db:
                removed = db.execute("SELECT project,labels FROM sandboxes_v1 WHERE deleted=1").fetchall()
            for row in removed:
                if json.loads(row["labels"])["app"] == "khai-target":
                    self._purge(row["project"])
            self._target_exchange = exchange

    def _root(self, project: str) -> Path:
        return self._folder / ("target-" + hashlib.sha256(project.encode()).hexdigest())

    def _purge(self, project: str) -> None:
        root = self._root(project)
        try:
            if not stat.S_ISDIR(root.lstat().st_mode):
                raise ProviderError("target_cleanup_failed", "Unexpected target storage identity")
            shutil.rmtree(root)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            pass
        except (OSError, RecursionError):
            raise ProviderError("target_cleanup_failed", "Cannot remove target files") from None
        try:
            # A terminated workload can leave unreadable directories. Restore access
            # only on actual directories in its private tree, never on symlink targets.
            for directory, children, _ in os.walk(root, followlinks=False):
                for name in children:
                    path = Path(directory, name)
                    mode = path.lstat().st_mode
                    if stat.S_ISDIR(mode) and mode & 0o700 != 0o700:
                        path.chmod(0o700)
            shutil.rmtree(root)
        except (OSError, RecursionError):
            raise ProviderError("target_cleanup_failed", "Cannot remove target files") from None

    def _create_target(self, profile: ContainerSpec, name: str, labels: Mapping[str, str]) -> str:
        if self._lookup(name):
            raise ConflictError("container_identity_conflict", "Target Project already reserved")
        root = self._root(name)
        try:
            root.mkdir(mode=0o700)
        except OSError:
            raise ProviderError("target_staging_failed", "Cannot reserve private target storage") from None
        try:
            mounted = _openshell_target.mounted(profile, root)
            for mount in mounted.mounts:
                Path(mount.source).mkdir(mode=0o700)
            return self._create_verified(profile, name, labels, mounted)
        except Exception:
            # A reserved name can outlive a lost create reply. Recovery must
            # first verify the sandbox's absence before touching its mounts.
            if self._lookup(name) is None:
                self._purge(name)
            raise

    def _run_target(
        self, row: sqlite3.Row, profile: ContainerSpec, job: ContainerSpec,
    ) -> Generator[bytes, None, int]:
        # No child output goes through the ordinary Job log stream.
        yield from ()
        container_id = row["sandbox_id"]
        digest = job.docker_options["openshell_target"]
        root = self._root(row["project"])
        with self._lock:
            if self._target_exchange is None or self._interrupted:
                raise ProviderError("target_stream_unavailable", "Target channel unavailable")
            self._transfers[container_id] = cancelled = threading.Event()
        try:
            mounted = _openshell_target.mounted(profile, root)
            uuids = self._uuids(job.resources.gpu_devices)
            if _openshell_gpu.probe_rules(mounted, uuids) != row["rules"]:
                raise ProviderError("exec_evidence_lost", "Target mount identity changed before staging")
            message = self._target_exchange.stage(digest, root / "inputs", cancelled=cancelled.is_set)
            _openshell_target.stage_command(root, job, uuids, message)
            client, spec = self._preflight(row, mounted)
            if cancelled.is_set():
                raise ProviderError("exec_evidence_lost", "Target operation cancelled")
            result = _openshell_target.run(
                client, row["name"], row["exec_id"], message["timeout_seconds"], cancelled,
            )
            if self._get(row, expected=spec) is None or cancelled.is_set():
                raise ProviderError("exec_evidence_lost", "Target sandbox disappeared during dispatch")
            with self._lock:
                self._results[container_id] = digest, message, result
            # The durable receipt is for the supervisor. Child failure, timeout
            # and previews travel only through the enrolled target stream.
            return 0
        finally:
            with self._lock:
                self._transfers.pop(container_id, None)
            self._release_removed(self._lookup(container_id))

    def begin_close(self, container_id: str) -> None:
        """Retain output only for an explicit close after a confirmed supervisor exit."""
        with self._lock:
            if container_id in self._results and not self._interrupted:
                self._closing.add(container_id)

    def discard_project(self, container_id: str) -> None:
        with self._lock:
            self._closing.discard(container_id)
            self._results.pop(container_id, None)
        self._release_removed(self._lookup(container_id))

    def finish_project(self, container_id: str) -> None:
        """Consume the publication token once. Never read output from a live sandbox."""
        row = self._lookup(container_id)
        if not row or not row["deleted"] or row["sandbox_id"] != container_id:
            raise ProviderError("openshell_cleanup_pending", "Target sandbox deletion is unconfirmed")
        with self._lock:
            if container_id not in self._closing or self._target_exchange is None:
                return
            self._closing.remove(container_id)
            digest, message, result = self._results.pop(container_id)
            self._transfers[container_id] = cancelled = threading.Event()
        try:
            if not self._interrupted:
                self._target_exchange.publish(
                    digest, message, result, self._root(row["project"]) / "work", cancelled=cancelled.is_set,
                )
        finally:
            with self._lock:
                self._transfers.pop(container_id, None)
                self._purge(row["project"])

    def _release_removed(self, row: sqlite3.Row | None) -> None:
        if row and row["deleted"] and json.loads(row["labels"])["app"] == "khai-target":
            with self._lock:
                identity = row["sandbox_id"]
                if identity not in self._closing and identity not in self._transfers:
                    self._results.pop(identity, None)
                    self._purge(row["project"])


class OpenShellGpuRuntime(_Runtime):
    """A one-shot script, private target or managed GPU sandbox."""

    def __init__(
        self, *, policy: OpenShellGpuLaunchPolicy | OpenShellTargetLaunchPolicy,
        state_dir: Path, client: Any = None,
    ) -> None:
        super().__init__(policy=policy, state_dir=state_dir, client=client)

    def check_prerequisites(self, gpu_devices: tuple[str, ...] = ()) -> None:
        """Verify the host inventory and SDK. Actual CDI assignment is verified in the workload."""
        self.policy.gpu_uuids(gpu_devices or tuple(self.gpu_devices))
        self.policy.check_inventory()
        if not confine.supported():
            raise CapabilityError("openshell_unsupported", "OpenShell requires Landlock ABI 3 or newer")
        self._health()

    def check_ready(self, profile: ContainerSpec) -> None:
        self.policy.validate(profile)
        _openshell_gpu.shm_bytes(profile)
        self.check_prerequisites(profile.resources.gpu_devices)

    def check_pull_access(self, profile: ContainerSpec) -> None:
        """Readiness omits mounts. Do not claim cache access until actual Project preparation."""
        if "openshell_target" in profile.docker_options:
            self.policy.validate(profile)
        elif profile.image not in (*self.policy.images, getattr(self.policy, "script_image", None)):
            raise CapabilityError("image_not_allowed", "Image is not approved on this GPU worker")
        raise CapabilityError("image_check_unsupported", "OpenShell verifies the image at preparation")


class OpenShellTargetRuntime(OpenShellGpuRuntime):
    """Dedicated target worker retained for existing deployments."""

    target_worker = True

    def __init__(
        self, *, policy: OpenShellTargetLaunchPolicy, state_dir: Path, client: Any = None,
    ) -> None:
        super().__init__(policy=policy, state_dir=state_dir, client=client)


class OpenShellRuntime(_Runtime):
    """One disposable worker-owned OpenShell sandbox per isolated CPU Project."""

    def __init__(
        self, *, image: str, state_dir: Path, client: Any = None,
        target_images: tuple[str, ...] = (),
    ) -> None:
        policy = OpenShellLaunchPolicy(image=image, target_images=target_images)
        self.image = policy.image
        super().__init__(policy=policy, state_dir=state_dir, client=client)
        self._exchange: _Exchange | None = None

    def bind_session(self, exchange: _Exchange) -> None:
        """Bind the per-Job stream before the worker starts serving."""
        with self._lock:
            if self._exchange is not None or not callable(exchange) or self._interrupted:
                raise ConflictError("invalid_cpu_channel", "Cannot bind CPU session streams")
            self._exchange = exchange

    def check_prerequisites(self, gpu_devices: tuple[str, ...] = ()) -> None:
        """Require the local service, SDK and kernel support. Never pull an image here."""
        if gpu_devices or not confine.supported():
            raise CapabilityError("openshell_unsupported", "Expected CPU only and Landlock ABI 3 or newer")
        self._health()

    def check_ready(self, profile: ContainerSpec) -> None:
        self.policy.validate(profile)
        self.check_prerequisites(profile.resources.gpu_devices)

    def check_pull_access(self, profile: ContainerSpec) -> None:
        self.policy.validate(profile)
        # The SDK has no read-only cache inspection. Report this probe as unsupported.
        raise CapabilityError("image_check_unsupported", "OpenShell verifies the image at preparation")

    def create_container(self, profile: ContainerSpec, name: str, labels: Mapping[str, str]) -> str:
        """Persist a reservation before creation. A lost reply never causes another create."""
        if isinstance(profile, ContainerSpec) and "openshell_target" in profile.docker_options:
            return super().create_container(profile, name, labels)
        self.check_ready(profile)
        sandbox, client = self._prepare(profile, name, labels, _spec(self.image))
        with _rpc("openshell_outcome_unknown"):
            for command in (["python3", "-I", "-B", "-c", _CPU_PROBE], _launcher(("true",))):
                probe = client.exec(
                    sandbox.metadata.name, command, workdir=CPU_WORKDIR, workspace=WORKSPACE,
                    no_login_shell=True, timeout_seconds=5,
                )
                if probe.exit_code != 0:
                    raise CapabilityError("sandbox_policy_failed", "CPU isolation checks failed")
            return sandbox.metadata.id

    def create_exec(
        self, container_id: str, spec: ContainerSpec, secrets: Mapping[str, str] | None = None
    ) -> str:
        if isinstance(spec, ContainerSpec) and "openshell_target" in spec.docker_options:
            return super().create_exec(container_id, spec, secrets)
        digest = validate_cpu_job(spec, self.image)
        if not secrets or set(secrets) != {CPU_CREDENTIAL}:
            raise ValidationError("invalid_cpu_command", "Missing private CPU command")
        try:
            payload = base64.b64decode(secrets[CPU_CREDENTIAL], validate=True)
        except (ValueError, binascii.Error):
            raise ValidationError("invalid_cpu_command", "Invalid private CPU command") from None
        command = decode_cpu_command(payload, digest)
        exec_id = uuid.uuid4().hex
        with self._store() as db:
            claimed = db.execute(
                "UPDATE sandboxes_v1 SET exec_id=? WHERE sandbox_id=? AND exec_id IS NULL AND deleted=0 "
                "AND NOT EXISTS (SELECT 1 FROM gpu_bindings_v1 WHERE project=sandboxes_v1.project)",
                (exec_id, container_id),
            )
            if claimed.rowcount != 1:
                raise ConflictError("cpu_project_used", "A CPU Project accepts exactly one command")
        with self._lock:
            self._pending[exec_id] = digest, command
        return exec_id

    def start_exec(self, exec_id: str) -> Iterator[bytes]:
        """Claim once. The worker records the execution ID before calling this method."""
        with self._lock:
            pending = self._pending.pop(exec_id, None)
            if self._interrupted or pending is None:
                raise ProviderError("exec_evidence_lost", "CPU operation cannot be replayed")
            self._active.add(exec_id)
        if isinstance(pending, ContainerSpec):
            return self._mounted_stream(exec_id, pending)
        return self._stream(exec_id, *pending)

    def _restore(self, client: Any, row: sqlite3.Row, kind: str, digest: str, data: bytes) -> int:
        """Verify before sending and have the sandbox verify again after reassembly."""
        if (
            type(data) is not bytes or not 0 < len(data) <= MAX_SNAPSHOT_BYTES
            or hashlib.sha256(data).hexdigest() != digest
        ):
            raise ValidationError("invalid_cpu_snapshot", "CPU snapshot does not match this Job")
        helper = _helper()
        chunk = _cpu_workspace.CHUNK_BYTES
        for start in range(0, len(data), chunk):
            if self._get(row, expected=_spec(self.image)) is None:
                break
            result = client.exec(
                row["name"], [*helper, kind, digest, str(start), str(len(data))],
                workspace=WORKSPACE, workdir=CPU_WORKDIR, no_login_shell=True,
                stdin=data[start:start + chunk], timeout_seconds=15,
            )
            if result.exit_code != 0 or result.stderr:
                break
            if start + chunk >= len(data):
                for count in range(9 if kind == "inputs" else 1):
                    if result.stdout == f"ready:{count}\n":
                        return count
                break
            if result.stdout != "more\n":
                break
        raise ProviderError("exec_evidence_lost", "Cannot stage the CPU workspace")

    def _stream(self, exec_id: str, digest: str, command: CpuCommand) -> Iterator[bytes]:
        try:
            with self._store() as db:
                row = db.execute(
                    "SELECT * FROM sandboxes_v1 LEFT JOIN gpu_bindings_v1 USING(project) "
                    "WHERE exec_id=? AND profile IS NULL", (exec_id,),
                ).fetchone()
            if not row or row["deleted"] or self._get(row, expected=_spec(self.image)) is None:
                raise ProviderError("exec_evidence_lost", "CPU sandbox is unavailable")
            streams = {"stdout": OutputCapture(), "stderr": OutputCapture()}
            started = time.monotonic()
            code = None
            client = self._connect()
            with self._lock:
                if self._interrupted:
                    raise ProviderError("exec_evidence_lost", "CPU worker is shutting down")
                exchange = self._exchange if command.session else None
            inputs = None
            if command.session:
                if exchange is None:
                    raise ProviderError("exec_evidence_lost", "CPU session channel is unavailable")
                command = session_command(command, exchange(digest, "command", b""))
                self._restore(client, row, "workspace", command.snapshot_sha256,
                              exchange(digest, "workspace", b""))
                inputs = self._restore(client, row, "inputs", command.inputs_sha256,
                                       exchange(digest, "inputs", b""))
                if self._get(row, expected=_spec(self.image)) is None:
                    raise ProviderError("exec_evidence_lost", "CPU sandbox disappeared before launch")
            with closing(client.exec_stream(
                row["name"], _launcher(command.argv, inputs), workspace=WORKSPACE,
                workdir=_SESSION_WORKDIR if command.session else CPU_WORKDIR,
                no_login_shell=True, stdin=command.stdin, timeout_seconds=command.timeout_seconds,
            )) as events:
                for event in events:
                    if hasattr(event, "exit_code"):
                        code = event.exit_code
                        break
                    data = bytes(event.data)
                    streams[event.stream].add(data)
                    if sum(stream.size for stream in streams.values()) > MAX_OUTPUT_BYTES:
                        # Abandoning a stream cannot confirm the command has stopped.
                        raise ProviderError("exec_evidence_lost", "CPU output limit exceeded")
                    if exchange is not None and data:
                        exchange(digest, event.stream, data)
            if type(code) is not int:
                raise ProviderError("exec_evidence_lost", "No CPU exit observation")
            if exchange is not None:
                # 124 and 125 can also be a user exit, but cannot prove supervisor cleanup.
                if (code in (TIMEOUT_EXIT_CODE, confine.FAILED)
                        or self._get(row, expected=_spec(self.image)) is None):
                    raise ProviderError("exec_evidence_lost", "Cannot confirm CPU process cleanup")
                # The gateway publishes this candidate only after verified Project deletion.
                exchange(digest, "commit", _capture(client, row["name"]))
            # Only the trusted worker builds this frame. Script output cannot supply a status.
            frame = {
                "schema": "khai.cpu-result.v1", "exit_code": code, "stopped": None,
                "duration_ms": int((time.monotonic() - started) * 1000),
                "truncated": any(stream.omitted for stream in streams.values()),
                **{key: stream.text() for key, stream in streams.items()},
                **{key + "_bytes": stream.size for key, stream in streams.items()},
            }
            yield (json.dumps(frame) + "\n").encode()
            # The consumer appended the complete frame to the Job journal. Only now allow
            # status polling to observe an exit. An earlier crash leaves unknown evidence.
            with self._store() as db:
                db.execute("UPDATE sandboxes_v1 SET exit_code=? WHERE exec_id=?", (code, exec_id))
        except Exception:
            raise ProviderError("exec_evidence_lost", "CPU execution could not be confirmed") from None
        finally:
            with self._lock:
                self._active.discard(exec_id)
