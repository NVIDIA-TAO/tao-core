# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone target setup: stdlib only, run from the checkout it installs.

The operator clones the repository holding the khai folder and runs
``setup_worker.sh``, which validates the machine and hands over here. Nothing in
this module fetches sources, installs Docker or contacts a host.
"""

import hashlib
import json
import os
import pathlib
import pwd
import re
import socket
import ssl
import stat
import subprocess
import sys
import tempfile
import time
import traceback
from urllib.parse import urlsplit

SYSTEMD_UNIT_DIR = pathlib.Path("/etc/systemd/system")
UNIT_TEMPLATE_NAME = "khai-worker.service.in"
PLACEHOLDER = re.compile(r"\{\{([A-Z_]+)\}\}")
# The root's group shares the deployment: members may write it, and other users may
# only list the root. Setgid keeps new entries in the root's group whoever creates
# them; mkdir ignores it, so it is applied by chmod. Matches the launcher.
TARGET_ROOT_MODE = 0o2775
SHARED_DIRECTORY_MODE = 0o2770
SHARED_FILE_MODE = 0o660

# Digest inputs identify a deployment. Repository, cache and test directories
# are excluded so the digest tracks installable content only.
DIGEST_SKIPPED = frozenset({".git", "__pycache__", ".venv", "tests"})
ENTRY_POINT = pathlib.PurePosixPath("integrations/compute/workers/bootstrap.py")

# Worker defaults that govern shutdown. ``settings.worker_document`` omits them,
# so the installer applies the same defaults WorkerConfiguration declares.
DEFAULT_STOP_TIMEOUT_SECONDS = 10
DEFAULT_MAX_ACTIVE_PROJECTS = 100
MINIMUM_STOP_TIMEOUT_SECONDS = 90
STOP_TIMEOUT_MARGIN_SECONDS = 30

READINESS_TIMEOUT_SECONDS = 90
MAXIMUM_REASON_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")


def fail(code, detail=None):
    """Report a safe reason code and stop installation.

    The code, and ``detail`` when given, also go to the setup log, so every failure leaves a trace
    there; stderr keeps only the code.
    """
    log_line("KHAI_SETUP_ERROR:" + code + (f" ({detail})" if detail else ""))
    print("KHAI_SETUP_ERROR:" + code, file=sys.stderr)
    raise SystemExit(1)


def log_line(text):
    """Append one timestamped line to the setup log; a missing or unwritable log is skipped."""
    if not os.environ.get("KHAI_SETUP_LOG", "").startswith("/"):
        return
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try:
        with diagnostic_log() as log:
            log.write(f"{stamp} {text}\n".encode("utf-8", errors="replace"))
    except (OSError, SystemExit):
        pass


def checkout_root():
    """Return the khai folder (the project root and ``khai`` package) this installer belongs to."""
    return pathlib.Path(__file__).resolve().parents[3]


def diagnostic_log():
    """Open the group-shared log the launcher created, without following symlinks."""
    location = os.environ.get("KHAI_SETUP_LOG", "")
    if not location.startswith("/"):
        fail("missing_setup_log_path")
    flags = os.O_CREAT | os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW
    descriptor = os.open(location, flags, SHARED_FILE_MODE)
    if os.fstat(descriptor).st_uid == os.getuid():
        os.fchmod(descriptor, SHARED_FILE_MODE)
    return os.fdopen(descriptor, "ab")


def log_setup_exception(error):
    """Retain exception locations without messages, source lines or local values."""
    frames = traceback.extract_tb(error.__traceback__)
    lines = ["Setup exception (values omitted):\n"]
    lines.extend(f"  {frame.filename}:{frame.lineno} in {frame.name}\n" for frame in frames)
    lines.append(type(error).__name__ + "\n")
    try:
        with diagnostic_log() as log:
            log.write("".join(lines).encode("utf-8", errors="replace"))
    except (OSError, SystemExit):
        # Keep the original safe failure if the diagnostic filesystem is broken.
        # Never fall back to printing an exception or the deployment to stderr.
        pass


def run_command(argv, *, check=True, capture=False):
    """Run an explicit command and retain its diagnostics privately."""
    # Diagnostics stay in a protected target file; never echo raw provider output.
    with diagnostic_log() as log:
        result = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE if capture else log,
            stderr=log if capture else subprocess.STDOUT,
            check=False,
        )
        if capture and result.stdout:
            log.write(result.stdout)
    if check and result.returncode:
        fail("target_command_failed")
    return result


def command(argv, *, check=True):
    """Run a command and return its exit status."""
    return run_command(argv, check=check).returncode


def service_state(service_id):
    """Distinguish stable stopped units from in-flight systemd transitions."""
    result = run_command(
        [
            "systemctl",
            "show",
            "--property=LoadState",
            "--property=ActiveState",
            "--property=SubState",
            service_id,
        ],
        check=False,
        capture=True,
    )
    try:
        fields = dict(line.split("=", 1) for line in result.stdout.decode("ascii").splitlines())
    except (UnicodeError, ValueError):
        fail("worker_service_state_unavailable")
    if set(fields) != {"LoadState", "ActiveState", "SubState"}:
        fail("worker_service_state_unavailable")
    if fields["LoadState"] == "not-found" and fields["ActiveState"] == "inactive":
        return "inactive"
    if result.returncode or fields["LoadState"] != "loaded":
        fail("worker_service_state_unavailable")
    state = fields["ActiveState"]
    if state not in ("active", "inactive", "failed") or fields["SubState"] == "auto-restart":
        fail("worker_service_transitioning_stop_service_first")
    return state


def service_name():
    """Name the system unit after the actual installing account, independent of its shell environment."""
    login = pwd.getpwuid(os.getuid()).pw_name
    suffix = re.sub(rb"[^a-zA-Z0-9_.:-]", lambda m: br"\x" + m.group().hex().encode(), os.fsencode(login))
    return f"khai-worker-{suffix.decode('ascii')}.service"


def check_service_root(root, name):
    """Keep each installed worker unit paired with exactly one deployment directory.

    Another unit on the same root blocks setup only while it is in use (enabled, or not stopped): a
    unit that was disabled and stopped, such as a legacy ``khai-worker.service``, is left in place and
    noted in the setup log, so its file need not be deleted by hand.
    """
    working_directory = "WorkingDirectory=" + unit_directory(str(root))
    for unit in (SYSTEMD_UNIT_DIR / "khai-worker.service", *SYSTEMD_UNIT_DIR.glob("khai-worker-*.service")):
        try:
            lines = unit.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:  # absent legacy unit, or a concurrent uninstall
            continue
        same_root = working_directory in lines or working_directory.rstrip("/") in lines
        if unit.name == name and not same_root:
            fail("worker_service_uses_different_root", f"{unit} has another WorkingDirectory")
        if unit.name != name and same_root:
            if unit_in_use(unit.name):
                fail(
                    "worker_root_used_by_other_service",
                    f"{unit} uses this root and is enabled or running;"
                    f" stop and disable it (sudo systemctl disable --now {unit.name}) or choose another root",
                )
            log_line(f"ignoring {unit}: it uses this root but is disabled and stopped")


def unit_in_use(service_id):
    """Whether a unit is enabled or not stopped; an unreadable state counts as in use."""
    result = run_command(
        ["systemctl", "show", "--property=UnitFileState", "--property=ActiveState", service_id],
        check=False,
        capture=True,
    )
    try:
        fields = dict(line.split("=", 1) for line in result.stdout.decode("ascii").splitlines())
    except (UnicodeError, ValueError):
        return True
    if result.returncode or "UnitFileState" not in fields or "ActiveState" not in fields:
        return True
    return fields["ActiveState"] not in ("inactive", "failed") or fields["UnitFileState"] not in (
        "disabled",
        "masked",
        "masked-runtime",
    )


def require_docker_socket(endpoint):
    """Check the configured Docker socket without starting or installing anything."""
    try:
        path = pathlib.Path(urlsplit(endpoint).path)
    except ValueError:
        fail("invalid_worker_settings")
    if not path.exists():
        fail("docker_socket_missing")
    if not os.access(path, os.R_OK | os.W_OK):
        fail("docker_socket_permission_denied")


def readiness_probe(interpreter, configuration):
    """Check the configured transport and runtime without exposing diagnostics."""
    # Only a sanitized KhaiError code may leave this subprocess. Diagnostics
    # from drivers, credentials and package providers are never forwarded.
    probe = (
        "from khai.integrations.compute.workers.bootstrap import (\n"
        " create_runtime, load_configuration, worker_ssl_context)\n"
        "from khai.core.errors import KhaiError\n"
        "from pathlib import Path\nimport sys\nr = None\ntry:\n"
        " c = load_configuration(Path(sys.argv[1]))\n"
        " if c.host_tls is not None:\n  c.host_tls.context()\n"
        " worker_ssl_context(c)\n"
        " r = create_runtime(c)\n"
        " r.check_prerequisites(c.readiness_devices)\n"
        "except KhaiError as error:\n print(error.code)\n raise SystemExit(1)\n"
        "finally:\n"
        " if r is not None:\n  r.close()\n"
    )
    try:
        with diagnostic_log() as log:
            result = subprocess.run(
                [interpreter, "-c", probe, str(configuration)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=log,
                timeout=READINESS_TIMEOUT_SECONDS,
                check=False,
            )
            if result.stdout:
                log.write(result.stdout)
    except (OSError, subprocess.TimeoutExpired):
        fail("readiness_probe_unavailable")
    if result.returncode:
        code = result.stdout.decode("ascii", errors="ignore").strip()
        fail(code if MAXIMUM_REASON_CODE.fullmatch(code) else "readiness_probe_failed")


def sandbox_state(interpreter, configuration):
    """What the installed worker says about running the scripts of agents: the same look at this machine as
    when its service starts. It only reports: the worker does all its other work without sandboxes too."""
    probe = (
        "import asyncio, sys\nfrom pathlib import Path\n"
        "from khai.integrations.compute.workers.bootstrap import load_configuration\n"
        "from khai.integrations.compute.workers.docker import DockerRuntime\n"
        "from khai.integrations.compute.workers.sandboxes import unavailable\n"
        "r = DockerRuntime(load_configuration(Path(sys.argv[1])).docker_endpoint)\n"
        "try:\n print(asyncio.run(unavailable(r.info, seconds=0)) or '')\n"
        "finally:\n r.close()\n"
    )
    try:
        with diagnostic_log() as log:
            result = subprocess.run(
                [interpreter, "-c", probe, str(configuration)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=log,
                timeout=READINESS_TIMEOUT_SECONDS,
                check=False,
            )
    except (OSError, subprocess.TimeoutExpired):
        return "not known, see the setup log"
    if result.returncode:
        return "not known, see the setup log"
    why = result.stdout.decode("utf-8", errors="replace").strip()
    return f"run no scripts here: {why}" if why else "may run scripts here, in OpenShell sandboxes"


def atomic_write(path, content, mode=SHARED_FILE_MODE):
    """Replace a setup file, shared with the root's group by default, after flushing its complete content."""
    if path.is_symlink():
        fail("unsafe_target_path")
    descriptor, temporary = tempfile.mkstemp(prefix=".khai-", dir=path.parent)
    try:
        os.fchmod(descriptor, mode)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        pathlib.Path(temporary).unlink(missing_ok=True)


def shared_with_this_account(observed):
    """Whether this account may write the entry and no one outside its owner and group can.

    The worker's entry point applies the same rule to its state directory.
    """
    if observed.st_mode & stat.S_IWOTH:
        return False
    if observed.st_uid == os.getuid():
        return True
    in_group = observed.st_gid in {os.getegid(), *os.getgroups()}
    return in_group and bool(observed.st_mode & stat.S_IWGRP)


def shared_directory(path, mode):
    """Require a directory shared with this account, applying ``mode`` if this account owns it.

    Another member of the directory's group may own it, so any member can re-run setup.
    """
    observed = path.lstat()
    if not stat.S_ISDIR(observed.st_mode) or not shared_with_this_account(observed):
        fail("invalid_ownership_for_directory")
    if observed.st_uid == os.getuid():
        path.chmod(mode)


def group_directory(path):
    """Create or adopt a directory under the root, shared with the root's group only."""
    try:
        path.mkdir(mode=SHARED_DIRECTORY_MODE)
    except FileExistsError:
        pass
    shared_directory(path, SHARED_DIRECTORY_MODE)


def unit_argument(value, *, exec_expand=False):
    """Escape one argument using systemd unit syntax."""
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        fail("invalid_service_path")
    if exec_expand:
        value = value.replace("$", "$$")
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%") + '"'


def unit_directory(value):
    """Render an absolute WorkingDirectory without ExecStart argument quoting."""
    # WorkingDirectory accepts one raw path, not ExecStart's quoted arguments.
    # A trailing slash preserves a directory name ending in whitespace or a
    # backslash without introducing trailing whitespace or line continuation.
    if not value.startswith("/") or any(ord(char) < 32 or ord(char) == 127 for char in value):
        fail("invalid_service_path")
    return value.replace("%", "%%").rstrip("/") + "/"


def render_unit(values, *, docker_required=True):
    """Substitute escaped values into the shipped unit template.

    Values arrive already escaped for their position; this only places them. A
    placeholder with no value, or any delimiter surviving substitution, is a
    template defect rather than something to install into /etc.
    """
    values = {
        **values,
        "RUNTIME_DEPENDENCIES": "After=docker.service\nRequires=docker.service" if docker_required else "",
    }
    template_path = pathlib.Path(__file__).resolve().parent / UNIT_TEMPLATE_NAME
    try:
        template = template_path.read_text(encoding="utf-8")
    except OSError:
        fail("invalid_service_template")

    def placed(match):
        name = match.group(1)
        if name not in values:
            fail("invalid_service_template")
        return values[name]

    rendered = PLACEHOLDER.sub(placed, template)
    if "{{" in rendered or "}}" in rendered:
        fail("invalid_service_template")
    return rendered


def stop_timeout_seconds(configuration):
    """Allow the worker its full container-stop budget before systemd kills it."""
    per_container = configuration.get("stop_timeout_seconds", DEFAULT_STOP_TIMEOUT_SECONDS)
    projects = configuration.get("max_active_projects", DEFAULT_MAX_ACTIVE_PROJECTS)
    if type(per_container) is not int or type(projects) is not int:
        fail("invalid_worker_settings")
    budget = per_container * projects + STOP_TIMEOUT_MARGIN_SECONDS
    return max(MINIMUM_STOP_TIMEOUT_SECONDS, budget)


def source_digest(tree):
    """Return a stable digest of a source tree's installable contents.

    Built packages are not byte-reproducible, so a deployment is identified by
    the sources themselves rather than by artifacts or repository metadata.
    """
    digest = hashlib.sha256()
    for path in sorted(tree.rglob("*")):
        if any(part in DIGEST_SKIPPED for part in path.relative_to(tree).parts):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        digest.update(str(path.relative_to(tree)).encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).hexdigest().encode())
        digest.update(b"\0")
    return digest.hexdigest()


def settings_module():
    """This checkout's ``khai.integrations.compute.workers.settings``.

    It uses the standard library only, so it imports under whatever interpreter the
    machine provides, before any environment is built.
    """
    # The khai package is this folder, so its parent makes it importable.
    parent = str(checkout_root().parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    try:
        import khai.integrations.compute.workers.settings as settings
    except ImportError:
        fail("invalid_checkout_sources")
    return settings


def service_version():
    """The version of the worker service in this checkout."""
    settings_module()  # makes the checkout importable
    from khai.core.worker_version import WORKER_SERVICE_VERSION

    return WORKER_SERVICE_VERSION


def host_certificate(root, configuration):
    """The certificate that this worker checks its gateway with: the one in KHAI_HOST_CA_FILE, else the
    worker's copy from the setup before. None: those that this machine trusts, or a plain channel."""
    copy = (configuration.get("host_tls") or {}).get("ca_file")
    if copy is None:
        return None
    given = os.environ.get("KHAI_HOST_CA_FILE", "").strip() or copy
    try:
        content = pathlib.Path(given).read_bytes()
        ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).load_verify_locations(cafile=given)
    except OSError:  # also what the TLS library raises
        fail("invalid_khai_host_ca_file", f"{given} holds no certificate (PEM)")
    if b"PRIVATE KEY" in content:
        fail("invalid_khai_host_ca_file", f"{given} holds a private key, which no worker needs")
    return content


def install_certificate(configuration, certificate):
    """Write what this worker checks its gateway with, where that is new.

    The service reads the file for each attempt to connect, so another one alone needs no restart, which
    would stop the containers that the worker runs now.
    """
    if certificate is not None:
        install_when_new(pathlib.Path(configuration["host_tls"]["ca_file"]), certificate, SHARED_FILE_MODE)


def install_when_new(path, content, mode):
    """Write ``content`` to ``path``, unless it is there and open to nobody else already."""
    try:
        closed = path.stat().st_mode & 0o777 & ~mode == 0
        if closed and not path.is_symlink() and path.read_bytes() == content:
            return
    except OSError:  # there is none yet, or another account of the group installed it
        pass
    atomic_write(path, content, mode)


def keep_earlier_settings(environment, earlier):
    """Fill in what the environment does not give and the setup before knew: the target ID, whether the
    channel is encrypted, and how the worker then checks the certificate of its gateway.

    So a worker with the encrypted channel never gets the plain one unless KHAI_HOST_TLS=false asks for it.
    """

    def missing(name):
        return not environment.get(name, "").strip()

    if earlier is None:
        # The Docker container name includes target_id. Two installs sharing a daemon must
        # get distinct container names even when both gateways submit the same Project key.
        earlier = {"target_id": f"{socket.gethostname()}-{pwd.getpwuid(os.getuid()).pw_name}"}
    if missing("KHAI_TARGET_ID"):
        environment["KHAI_TARGET_ID"] = earlier["target_id"]
    tls = earlier.get("host_tls")
    if tls is None:
        return
    if missing("KHAI_HOST_TLS"):
        environment["KHAI_HOST_TLS"] = "true"
    if environment["KHAI_HOST_TLS"].strip().lower() in ("0", "false", "no", "off"):
        return
    for name, field in (("KHAI_HOST_CA_FILE", "ca_file"), ("KHAI_HOST_CERTIFICATE_NAME", "name")):
        if missing(name):
            environment[name] = tls.get(field) or ""


def report_ignored_settings():
    """Say which settings of an earlier version are given and change nothing any more."""
    for note in settings_module().ignored_settings(os.environ):
        log_line(note)
        print(f"Note: {note}", file=sys.stderr)
    os.environ.pop("KHAI_WORKER_TOKEN", None)  # it may still be a secret of an older gateway


def worker_configuration(root):
    """Compose and validate worker settings from the environment.

    The full contract check runs later through the readiness probe, which still happens before any
    service is installed.
    """
    checkout = checkout_root()
    settings = settings_module()
    try:
        environment = dict(os.environ)
        environment["KHAI_TARGET_ROOT"] = str(root)
        previous = root / "worker.json"
        old = None
        if previous.is_file() and not previous.is_symlink():
            old = json.loads(previous.read_bytes())
            if old.get("runtime", "docker") != environment.get("KHAI_WORKER_RUNTIME", "docker"):
                fail("worker_runtime_change_requires_new_root")
        keep_earlier_settings(environment, old)
        configuration = settings.worker_document(environment, hostname=socket.gethostname())
        # Reject incompatible profiles before stopping the service or replacing worker.json.
        # Bootstrap independently verifies this marker on every startup.
        if configuration.get("runtime") in ("openshell", "openshell-gpu", "openshell-target"):
            expected = settings.gpu_runtime_marker(configuration)
            if old and old.get("transport", "mtls") != configuration.get("transport", "mtls"):
                fail("worker_runtime_change_requires_new_root")
            if old and (old.get("target_images") or configuration.get("target_images")):
                # A new worker can have a configuration before its first startup creates a marker.
                if settings.gpu_runtime_marker(old) != expected:
                    fail("worker_runtime_change_requires_new_root")
            state = root / "state"
            marker = state / settings.RUNTIME_MARKER_NAME
            if marker.is_symlink() or (marker.exists() and not marker.is_file()):
                fail("worker_runtime_change_requires_new_root")
            if marker.is_file():
                with marker.open("rb") as stream:
                    if stream.read(len(expected) + 1) != expected:
                        fail("worker_runtime_change_requires_new_root")
            elif any(os.path.lexists(state / name) for name in settings.RUNTIME_STATE_ENTRIES):
                fail("worker_runtime_change_requires_new_root")
    except settings.SettingsError as error:  # it names the setting at fault
        fail("invalid_worker_settings", str(error))
    except Exception as error:  # noqa: BLE001 - reported as a setup code, never as a stack
        log_setup_exception(error)
        fail("invalid_worker_settings")
    if configuration.get("state_dir") != str(root / "state"):
        fail("invalid_deployment_configuration")
    require_unreachable_sources(configuration, root, checkout)
    return configuration


def require_unreachable_sources(configuration, root, checkout):
    """Keep the deployment and its sources outside every approved mount root.

    A mount root containing either would let a launched container rewrite the
    code this machine installs or the state it depends on.
    """
    protected = (root.resolve(), checkout.resolve())
    roots = [*configuration.get("allowed_mount_roots", ()), *configuration.get("mount_roots", ())]
    if configuration.get("script_root"):
        roots.append(configuration["script_root"])
    for value in roots:
        mount_root = pathlib.Path(value).resolve()
        if any(path == mount_root or path.is_relative_to(mount_root) for path in protected):
            fail("mount_root_contains_worker_sources")


def setup(root_text, python_executable):
    """Validate the target root, then update its worker deployment."""
    root = prepare_root(root_text)
    install_deployment(root, python_executable)


def prepare_root(root_text):
    """Claim the worker root before either onboarding or worker setup creates files in it."""
    root = pathlib.Path(root_text)
    if not root.is_absolute() or root == pathlib.Path("/") or ".." in root.parts:
        fail("invalid_target_root")

    check_service_root(root, service_name())
    # Reject symlinks in every existing ancestor, including user-controlled ones.
    current = pathlib.Path(root.anchor)
    for part in root.parts[1:]:
        current /= part
        if current.is_symlink():
            fail("unsafe_target_path")
        if not current.exists():
            current.mkdir(mode=TARGET_ROOT_MODE)

    shared_directory(root, TARGET_ROOT_MODE)
    claim_target_root(root)
    for child in ("state", "data"):
        group_directory(root / child)
    return root


# Files the launcher creates before this installer can claim the directory.
PRE_EXISTING_NAMES = frozenset({"setup.log"})


def claim_target_root(root):
    """Adopt an empty deployment root, or confirm setup already manages it.

    The marker records the account that first claimed the root. Any member of the root's
    group may re-run setup, so later runs do not compare it with their own account.
    """
    owner_marker = root / ".khai-setup-owner"
    if not owner_marker.exists():
        if any(item.name not in PRE_EXISTING_NAMES for item in root.iterdir()):
            fail("unmanaged_target_directory")
        atomic_write(owner_marker, str(os.getuid()).encode())
    if owner_marker.is_symlink() or not owner_marker.is_file():
        fail("unmanaged_target_directory")


def require_entry_point(checkout):
    """Confirm the unit's ``-m`` target exists as a regular file inside the checkout."""
    entry_point = checkout / ENTRY_POINT
    if (
        entry_point.is_symlink()
        or not entry_point.is_file()
        or not entry_point.resolve().is_relative_to(checkout.resolve())
    ):
        fail("worker_entry_point_missing")


def deployment_receipt(checkout, configuration_bytes):
    """Identify a deployment by its sources and its canonical configuration."""
    if not (checkout / "pyproject.toml").is_file():
        fail("invalid_checkout_sources")
    return json.dumps(
        {
            "khai": source_digest(checkout),
            "worker.json": hashlib.sha256(configuration_bytes).hexdigest(),
        },
        sort_keys=True,
    ).encode()


def install_environment(root, checkout, python_executable, *, openshell=False):
    """Build the virtual environment and install exactly this checkout."""
    virtualenv = root / "venv"
    if virtualenv.is_symlink():
        fail("unsafe_target_path")
    if not virtualenv.exists():
        command([python_executable, "-m", "venv", str(virtualenv)])
    interpreter = str(virtualenv / "bin/python")
    pip = [interpreter, "-m", "pip", "install", "--disable-pip-version-check", "--no-input"]
    # Workers move objects over presigned URLs with requests (compute extra), so they need
    # no S3 SDK. The OpenShell SDK (sandbox extra) runs the scripts of agents. Pip leaves it out for an older
    # Python; where it cannot be installed for another reason, the worker does its other work without it.
    # An enrolled OpenShell worker can do nothing without its SDK, so fail early there.
    if command([*pip, f"{checkout}[compute,sandbox]"], check=openshell):
        log_line("could not install khai[compute,sandbox]; trying without the OpenShell SDK")
        command([*pip, f"{checkout}[compute]"])
    # A source checkout can retain its package version while its contents change.
    # Resolve dependencies above, then reinstall exactly this tree without letting
    # the resolver substitute another KHAI release.
    command([*pip, "--force-reinstall", "--no-deps", str(checkout)])
    return interpreter


def install_service(root, configuration, interpreter):
    """Render, verify and install the unit, then enable and start it."""
    unit = render_unit(
        {
            "SERVICE_USER": str(os.getuid()),
            "SERVICE_GROUP": str(os.getgid()),
            "WORKING_DIR": unit_directory(str(root)),
            "PYTHON": unit_argument(interpreter, exec_expand=True),
            "CONFIG": unit_argument(str(root / "worker.json"), exec_expand=True),
            "TIMEOUT_STOP_SEC": str(stop_timeout_seconds(configuration)),
        },
        docker_required=configuration.get("runtime", "docker") == "docker",
    )
    name = service_name()
    unit_path = root / name
    atomic_write(unit_path, unit.encode())
    # Verify after the interpreter exists and before installing or starting the
    # unit. This checks syntax, executable paths and required dependencies on
    # the target's own systemd version; it does not start any service.
    command(["systemd-analyze", "--man=no", "verify", str(unit_path)])
    command(
        [
            "sudo",
            "-n",
            "install",
            "-o",
            "root",
            "-g",
            "root",
            "-m",
            "0644",
            str(unit_path),
            str(SYSTEMD_UNIT_DIR / name),
        ]
    )
    command(["sudo", "-n", "systemctl", "daemon-reload"])


def report_ready(root, configuration, started=True):
    """Print an operator-facing summary of the installed deployment. ``started``: the service started just
    now, so it has seen the same machine as this report."""
    name = service_name()
    agents = configuration.get("runtime") or sandbox_state(
        str(root / "venv/bin/python"), root / "worker.json"
    )
    if not started:
        agents += f" (a change since the service started counts after: sudo systemctl restart {name})"
    print("KHAI worker ready.")
    print(f"  service     {name}")
    print(f"  version     {service_version()}")
    print(f"  worker id   {configuration['worker_id']}")
    print(f"  target root {root}")
    print(f"  host        {configuration['host']}:{configuration['host_port']}")
    encrypted = "host_tls" in configuration or (
        configuration.get("runtime") and configuration.get("transport") != "ws"
    )
    print(f"  channel     {'encrypted' if encrypted else 'plain text, only for a trusted network'}")
    print(f"  agents      {agents}")
    print(f"  status      systemctl status {name}")
    print(f"  logs        journalctl -u {name} -f")


def install_deployment(root, python_executable):
    """Install an explicit deployment into a validated target root."""
    unit = service_name()
    checkout = checkout_root()
    require_entry_point(checkout)
    report_ignored_settings()
    configuration = worker_configuration(root)
    certificate = host_certificate(root, configuration)
    openshell = configuration.get("runtime") in ("openshell", "openshell-gpu", "openshell-target")
    if not openshell:
        require_docker_socket(configuration["docker_endpoint"])
    configuration_bytes = json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode()
    receipt_path = root / ".deployment.json"
    receipt = deployment_receipt(checkout, configuration_bytes)

    installed = {"worker.json": configuration_bytes}
    unchanged = (
        not receipt_path.is_symlink()
        and receipt_path.is_file()
        and receipt_path.read_bytes() == receipt
        and all(
            not (root / name).is_symlink()
            and (root / name).is_file()
            and (root / name).read_bytes() == content
            for name, content in installed.items()
        )
    )
    if service_state(unit) == "active":
        if unchanged:
            install_certificate(configuration, certificate)
            readiness_probe(str(root / "venv/bin/python"), root / "worker.json")
            report_ready(root, configuration, started=False)
            return
        # Upgrading replaces the code this service is running. Stop it first, and
        # drop the receipt before anything mutates, so an interrupted upgrade
        # always re-converges instead of describing a state that never existed.
        command(["sudo", "-n", "systemctl", "stop", unit])
    receipt_path.unlink(missing_ok=True)

    install_certificate(configuration, certificate)
    for name, content in installed.items():
        atomic_write(root / name, content)
    interpreter = install_environment(root, checkout, python_executable, openshell=openshell)
    readiness_probe(interpreter, root / "worker.json")
    install_service(root, configuration, interpreter)
    atomic_write(receipt_path, receipt)
    command(["sudo", "-n", "systemctl", "enable", "--now", unit])
    command(["systemctl", "is-active", "--quiet", unit])
    report_ready(root, configuration)


def uninstall(root_text):
    """Stop and remove the worker service, preserving its state directory."""
    root = pathlib.Path(root_text)
    if not root.is_absolute() or root == pathlib.Path("/") or ".." in root.parts:
        fail("invalid_target_root")
    name = service_name()
    check_service_root(root, name)
    command(["sudo", "-n", "systemctl", "disable", "--now", name], check=False)
    command(["sudo", "-n", "rm", "-f", str(SYSTEMD_UNIT_DIR / name)])
    command(["sudo", "-n", "systemctl", "daemon-reload"])
    (root / ".deployment.json").unlink(missing_ok=True)
    print(f"Removed {name}. State retained at {root / 'state'}.")


def main():
    """Install from this checkout, or remove a previously installed service."""
    try:
        arguments = sys.argv[1:]
        if len(arguments) == 2 and arguments[0] == "--uninstall":
            uninstall(arguments[1])
        elif len(arguments) == 2 and arguments[0] == "--claim-root":
            prepare_root(arguments[1])
        elif len(arguments) == 2:
            setup(*arguments)
        else:
            fail("invalid_setup_arguments")
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        log_setup_exception(error)
        fail("invalid_deployment_or_target_state")


if __name__ == "__main__":
    main()
