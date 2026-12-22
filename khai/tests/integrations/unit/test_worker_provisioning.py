# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Manual worker provisioning: a checkout's khai folder, installed onto the machine it is on.

The installer is exercised against a real minimal checkout built on disk. ``setup_worker.py`` is
standard-library only, so it is exec'd into a namespace and its functions are called directly;
``subprocess.run`` is replaced by a small model of systemd and pip so no test installs anything.
"""

import ast
import json
import os
import pwd
import shutil
import stat
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from channel_support import certificate

from khai.core.worker_version import WORKER_SERVICE_VERSION
from khai.integrations.compute.tls import HostTls
from khai.integrations.compute.workers import settings as worker_settings
from khai.integrations.compute.workers.bootstrap import WorkerConfiguration, load_configuration

REPO_ROOT = Path(__file__).resolve().parents[3]  # khai/: the project root and the `khai` package
PACKAGE_DIR = REPO_ROOT / "integrations"
SCRIPTS_DIR = PACKAGE_DIR / "compute" / "scripts"
WORKERS_DIR = PACKAGE_DIR / "compute" / "workers"
CHECKOUT_SCRIPTS = Path("integrations/compute/scripts")
CHECKOUT_WORKERS = Path("integrations/compute/workers")
SHIPPED_SCRIPTS = ("setup_worker.sh", "setup_worker.py", "khai-worker.service.in")
SERVICE_NAME = f"khai-worker-{pwd.getpwuid(os.getuid()).pw_name}.service"
PYTHON = "python3"
SECRET = "configuration-value-that-must-not-leak"
TOKEN = "the-token-of-an-older-gateway-0123456789"


# ---- the checkout and the machine ---------------------------------------------------------------


def build_checkout(base):
    """Create the smallest tree the installer accepts, using the real scripts and entry point."""
    checkout = base / "checkout"
    scripts = checkout / CHECKOUT_SCRIPTS
    workers = checkout / CHECKOUT_WORKERS
    scripts.mkdir(parents=True)
    workers.mkdir(parents=True)
    for name in SHIPPED_SCRIPTS:
        shutil.copy(SCRIPTS_DIR / name, scripts / name)
    shutil.copy(WORKERS_DIR / "bootstrap.py", workers / "bootstrap.py")
    (checkout / "pyproject.toml").write_text('[project]\nname = "khai"\n')
    return checkout


def load_installer(checkout):
    """Exec the checkout's installer so ``checkout_root()`` and the unit template resolve there."""
    script = checkout / CHECKOUT_SCRIPTS / "setup_worker.py"
    namespace = {"__name__": "setup_worker_under_test", "__file__": str(script)}
    exec(compile(script.read_text(), str(script), "exec"), namespace)
    return namespace


@pytest.fixture
def checkout(tmp_path):
    return build_checkout(tmp_path.resolve())


@pytest.fixture
def installer(checkout):
    return load_installer(checkout)


@contextmanager
def failing_with(capsys, code):
    """Require the installer to stop with exactly one safe reason code on stderr."""
    with pytest.raises(SystemExit) as caught:
        yield
    assert caught.value.code == 1
    assert capsys.readouterr().err == f"KHAI_SETUP_ERROR:{code}\n"


def result(returncode=0, stdout=b""):
    return SimpleNamespace(returncode=returncode, stdout=stdout)


def show_output(load, active, sub):
    return f"LoadState={load}\nActiveState={active}\nSubState={sub}\n".encode()


class FakeSystem:
    """Stand-in for ``subprocess.run`` modelling just enough of systemd, venv, pip and Docker."""

    def __init__(self, real_run):
        self.real_run = real_run
        self.calls = []
        self.active = False
        self.transition = None
        self.probe_code = None
        self.verify_fails = False
        self.verify_with_systemd = False
        self.watch = None
        # Other units' (UnitFileState, ActiveState); a unit not listed is enabled.
        self.units = {}
        self.sandbox_answer = ""  # why the installed worker can run no agents' scripts; None: it fails

    def __call__(self, argv, **kwargs):
        self.calls.append(list(argv))
        assert kwargs["stdin"] == subprocess.DEVNULL
        if self.watch:
            self.watch(argv)
        if argv[:2] == ["systemctl", "show"] and "--property=UnitFileState" in argv:
            file_state, active = self.units.get(argv[-1], ("enabled", "inactive"))
            return result(0, f"UnitFileState={file_state}\nActiveState={active}\n".encode())
        if argv[:2] == ["systemctl", "show"]:
            return self.show()
        if argv[:3] == ["systemctl", "is-active", "--quiet"]:
            return result(0 if self.active else 3)
        if argv[1:3] == ["-m", "venv"]:
            self.create_venv(Path(argv[3]))
        if argv[:4] == ["sudo", "-n", "systemctl", "enable"]:
            self.active = True
        if argv[:4] == ["sudo", "-n", "systemctl", "stop"]:
            self.active = False
        if "-c" in argv and "unavailable" in argv[-2]:
            return result(int(self.sandbox_answer is None), (self.sandbox_answer or "").encode() + b"\n")
        if "-c" in argv:
            return result(1 if self.probe_code else 0, (self.probe_code or "").encode())
        if argv[0] == "systemd-analyze":
            return self.verify(argv, kwargs)
        return result()

    def show(self):
        state = self.transition or ("active" if self.active else "inactive")
        sub = "auto-restart" if state == "activating" else "running" if self.active else "dead"
        return result(0, show_output("loaded", state, sub))

    def verify(self, argv, kwargs):
        if self.verify_with_systemd:
            return self.real_run(argv, **kwargs)
        return result(1 if self.verify_fails else 0)

    @staticmethod
    def create_venv(virtualenv):
        (virtualenv / "bin").mkdir(parents=True)
        interpreter = virtualenv / "bin" / "python"
        interpreter.write_text("#!/bin/sh\nexit 0\n")
        interpreter.chmod(0o700)

    def commands_named(self, *prefix):
        return [argv for argv in self.calls if argv[: len(prefix)] == list(prefix)]

    def index_of(self, *prefix):
        return next(i for i, argv in enumerate(self.calls) if argv[: len(prefix)] == list(prefix))


@dataclass
class Machine:
    """A target machine: an operator's checkout, an owned deployment root and a fake system."""

    base: Path
    root: Path
    checkout: Path
    installer: dict
    system: FakeSystem
    unit_dir: Path

    @property
    def log(self):
        return self.root / "setup.log"

    @property
    def receipt(self):
        return self.root / ".deployment.json"

    def install(self):
        self.installer["setup"](str(self.root), PYTHON)


@pytest.fixture
def machine(tmp_path, checkout, installer, monkeypatch):
    """Environment the shell launcher would leave behind: a group-shared root holding the log."""
    base = tmp_path.resolve()
    for name in [name for name in os.environ if name.startswith("KHAI_")]:
        monkeypatch.delenv(name)
    root = base / "home" / "khai-worker"
    root.mkdir(parents=True)
    root.chmod(0o2775)
    os.close(os.open(root / "setup.log", os.O_CREAT | os.O_WRONLY, 0o660))
    docker_socket = base / "docker.sock"
    docker_socket.touch()
    unit_dir = base / "systemd"
    unit_dir.mkdir()

    for name, value in {
        "KHAI_TARGET_ROOT": str(root),
        "KHAI_HOST": "192.0.2.10",
        "KHAI_HOST_PORT": "43123",
        "KHAI_WORKER_ID": "worker-1",
        "KHAI_TARGET_ID": "target-1",
        "KHAI_DOCKER_ENDPOINT": f"unix://{docker_socket}",
        "KHAI_SETUP_LOG": str(root / "setup.log"),
    }.items():
        monkeypatch.setenv(name, value)
    # The installer prepends the checkout's src directory to sys.path.
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(installer, "SYSTEMD_UNIT_DIR", unit_dir)
    system = FakeSystem(subprocess.run)
    monkeypatch.setattr(subprocess, "run", system)
    return Machine(base, root, checkout, installer, system, unit_dir)


# ---- claiming the deployment root ---------------------------------------------------------------


def test_claim_adopts_a_root_holding_only_the_launcher_files(installer, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "setup.log").touch()

    installer["claim_target_root"](root)

    assert (root / ".khai-setup-owner").read_text() == str(os.getuid())


@pytest.mark.parametrize("stray", ["notes.txt", "state", ".hidden", ".setup.lock"])
def test_claim_refuses_a_root_holding_any_other_file(installer, tmp_path, capsys, stray):
    root = tmp_path / "root"
    root.mkdir()
    (root / "setup.log").touch()
    (root / stray).touch()

    with failing_with(capsys, "unmanaged_target_directory"):
        installer["claim_target_root"](root)

    assert not (root / ".khai-setup-owner").exists()


def test_claim_is_idempotent_for_an_adopted_root(installer, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    installer["claim_target_root"](root)
    (root / "state").mkdir()

    installer["claim_target_root"](root)


def test_claim_accepts_a_root_another_group_member_claimed(installer, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / ".khai-setup-owner").write_text(str(os.getuid() + 1))
    (root / "state").mkdir()

    installer["claim_target_root"](root)

    assert (root / ".khai-setup-owner").read_text() == str(os.getuid() + 1)


@pytest.mark.parametrize("kind", ["symlink", "directory"])
def test_claim_refuses_a_marker_that_is_not_a_regular_file(installer, tmp_path, capsys, kind):
    root = tmp_path / "root"
    root.mkdir()
    marker = root / ".khai-setup-owner"
    if kind == "symlink":
        (tmp_path / "elsewhere").write_text(str(os.getuid()))
        marker.symlink_to(tmp_path / "elsewhere")
    else:
        marker.mkdir()

    with failing_with(capsys, "unmanaged_target_directory"):
        installer["claim_target_root"](root)


# ---- source and deployment digests --------------------------------------------------------------


@pytest.mark.parametrize("ignored", [".git", "__pycache__", ".venv", "tests"])
def test_source_digest_ignores_repository_cache_and_test_content(installer, tmp_path, ignored):
    tree = tmp_path / "tree"
    (tree / "src").mkdir(parents=True)
    (tree / "src" / "module.py").write_text("value = 1\n")
    before = installer["source_digest"](tree)

    for location in (tree / ignored, tree / "src" / ignored):
        location.mkdir()
        (location / "noise").write_text("changes freely")

    assert installer["source_digest"](tree) == before


def test_source_digest_tracks_content_names_and_ignores_symlinks(installer, tmp_path):
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "module.py").write_text("value = 1\n")
    original = installer["source_digest"](tree)

    (tree / "link.py").symlink_to(tree / "module.py")
    assert installer["source_digest"](tree) == original

    (tree / "module.py").write_text("value = 2\n")
    changed = installer["source_digest"](tree)
    assert changed != original

    (tree / "module.py").rename(tree / "renamed.py")
    assert installer["source_digest"](tree) not in (original, changed)


def test_receipt_key_set_is_exact(installer, checkout):
    receipt = json.loads(installer["deployment_receipt"](checkout, b"{}"))

    assert set(receipt) == {"khai", "worker.json"}


@pytest.mark.parametrize("changed", ["core/contracts.py", "integrations/added.py"])
def test_receipt_changes_when_only_the_sources_change(installer, checkout, changed):
    before = json.loads(installer["deployment_receipt"](checkout, b"{}"))
    (checkout / changed).parent.mkdir(parents=True, exist_ok=True)
    (checkout / changed).write_text("changed = True\n")

    after = json.loads(installer["deployment_receipt"](checkout, b"{}"))

    assert after["khai"] != before["khai"]
    assert after["worker.json"] == before["worker.json"]


def test_receipt_changes_when_only_the_configuration_changes(installer, checkout):
    before = json.loads(installer["deployment_receipt"](checkout, b"{}"))

    after = json.loads(installer["deployment_receipt"](checkout, b'{"host_port":2}'))

    assert after["worker.json"] != before["worker.json"]
    assert after["khai"] == before["khai"]


def test_receipt_fails_without_a_checkout_project_file(installer, checkout, capsys):
    (checkout / "pyproject.toml").unlink()

    with failing_with(capsys, "invalid_checkout_sources"):
        installer["deployment_receipt"](checkout, b"{}")


# ---- the worker entry point ---------------------------------------------------------------------


def test_entry_point_accepts_a_regular_file_inside_the_checkout(installer, checkout):
    installer["require_entry_point"](checkout)


def entry_point(checkout):
    return checkout / CHECKOUT_WORKERS / "bootstrap.py"


def test_entry_point_fails_when_absent(installer, checkout, capsys):
    entry_point(checkout).unlink()

    with failing_with(capsys, "worker_entry_point_missing"):
        installer["require_entry_point"](checkout)


def test_entry_point_fails_when_a_directory(installer, checkout, capsys):
    entry_point(checkout).unlink()
    entry_point(checkout).mkdir()

    with failing_with(capsys, "worker_entry_point_missing"):
        installer["require_entry_point"](checkout)


def test_entry_point_fails_when_a_symlink_inside_the_checkout(installer, checkout, capsys):
    target = checkout / "real_bootstrap.py"
    entry_point(checkout).rename(target)
    entry_point(checkout).symlink_to(target)

    with failing_with(capsys, "worker_entry_point_missing"):
        installer["require_entry_point"](checkout)


def test_entry_point_fails_when_a_symlink_to_a_file_outside_the_checkout(
    installer, checkout, tmp_path, capsys
):
    outside = tmp_path / "outside.py"
    outside.write_text("print('not the worker')\n")
    entry_point(checkout).unlink()
    entry_point(checkout).symlink_to(outside)

    with failing_with(capsys, "worker_entry_point_missing"):
        installer["require_entry_point"](checkout)


def test_entry_point_fails_when_its_directory_is_a_symlink_leaving_the_checkout(
    installer, checkout, tmp_path, capsys
):
    outside = tmp_path / "outside_workers"
    shutil.move(checkout / CHECKOUT_WORKERS, outside)
    (checkout / CHECKOUT_WORKERS).symlink_to(outside)

    with failing_with(capsys, "worker_entry_point_missing"):
        installer["require_entry_point"](checkout)


# ---- the unit template --------------------------------------------------------------------------

UNIT_VALUES = {
    "SERVICE_USER": "1001",
    "SERVICE_GROUP": "1002",
    "WORKING_DIR": "/srv/worker/",
    "PYTHON": '"/srv/worker/venv/bin/python"',
    "CONFIG": '"/srv/worker/worker.json"',
    "TIMEOUT_STOP_SEC": "123",
}


def replace_template(checkout, text):
    (checkout / CHECKOUT_SCRIPTS / "khai-worker.service.in").write_text(text)


def test_render_unit_substitutes_every_placeholder(installer):
    unit = installer["render_unit"](UNIT_VALUES)

    assert "{{" not in unit and "}}" not in unit
    assert "User=1001\nGroup=1002\n" in unit
    assert "WorkingDirectory=/srv/worker/\n" in unit
    assert (
        'ExecStart="/srv/worker/venv/bin/python" -m khai.integrations.compute.workers.bootstrap'
        ' --config "/srv/worker/worker.json"\n'
    ) in unit
    assert "TimeoutStopSec=123\n" in unit


def test_render_unit_fails_on_a_placeholder_without_a_value(installer, checkout, capsys):
    template = (checkout / CHECKOUT_SCRIPTS / "khai-worker.service.in").read_text()
    replace_template(checkout, template + "Environment={{UNKNOWN_SETTING}}\n")

    with failing_with(capsys, "invalid_service_template"):
        installer["render_unit"](UNIT_VALUES)


def test_render_unit_fails_when_a_known_value_is_missing(installer, capsys):
    values = {name: value for name, value in UNIT_VALUES.items() if name != "PYTHON"}

    with failing_with(capsys, "invalid_service_template"):
        installer["render_unit"](values)


@pytest.mark.parametrize("leftover", ["{{lowercase}}", "{{ SPACED }}", "stray }} brace"])
def test_render_unit_fails_when_a_delimiter_survives(installer, checkout, capsys, leftover):
    template = (checkout / CHECKOUT_SCRIPTS / "khai-worker.service.in").read_text()
    replace_template(checkout, template + f"Description={leftover}\n")

    with failing_with(capsys, "invalid_service_template"):
        installer["render_unit"](UNIT_VALUES)


def test_render_unit_fails_when_the_template_is_missing(installer, checkout, capsys):
    (checkout / CHECKOUT_SCRIPTS / "khai-worker.service.in").unlink()

    with failing_with(capsys, "invalid_service_template"):
        installer["render_unit"](UNIT_VALUES)


def test_unit_argument_quotes_spaces_quotes_and_percent(installer):
    assert installer["unit_argument"]('a b"c%d\\e') == '"a b\\"c%%d\\\\e"'


def test_unit_argument_doubles_dollar_only_for_exec_expansion(installer):
    assert installer["unit_argument"]("$HOME/path", exec_expand=True) == '"$$HOME/path"'
    assert installer["unit_argument"]("$HOME/path") == '"$HOME/path"'


@pytest.mark.parametrize("path", ['/a b"c%d\\e', "/with space ", "/with-backslash\\"])
def test_unit_directory_preserves_the_literal_path_without_command_quotes(installer, path):
    assert installer["unit_directory"](path) == path.replace("%", "%%") + "/"


@pytest.mark.parametrize("path", ["relative", "/line\nbreak", "/line\rbreak", "/nul\x00"])
def test_unit_directory_rejects_relative_or_control_character_paths(installer, capsys, path):
    with failing_with(capsys, "invalid_service_path"):
        installer["unit_directory"](path)


@pytest.mark.parametrize("value", ["line\nbreak", "tab\tvalue", "del\x7f"])
def test_unit_argument_rejects_control_characters(installer, capsys, value):
    with failing_with(capsys, "invalid_service_path"):
        installer["unit_argument"](value)


HOSTILE_ROOT_NAME = 'w%n "quoted" back\\slash $HOME'


def hostile_root(machine):
    root = machine.base / HOSTILE_ROOT_NAME
    root.mkdir(mode=0o700)
    machine.system.create_venv(root / "venv")
    return root


def test_hostile_target_root_is_escaped_in_the_rendered_unit(machine):
    root = hostile_root(machine)

    machine.installer["install_service"](root, {}, str(root / "venv" / "bin" / "python"))

    unit = (root / SERVICE_NAME).read_text()
    escaped = f'{machine.base}/w%%n \\"quoted\\" back\\\\slash $$HOME'
    assert f'WorkingDirectory={machine.base}/w%%n "quoted" back\\slash $HOME/\n' in unit
    assert (
        f'ExecStart="{escaped}/venv/bin/python" -m khai.integrations.compute.workers.bootstrap'
        f' --config "{escaped}/worker.json"\n'
    ) in unit
    assert "{{" not in unit


@pytest.mark.skipif(shutil.which("systemd-analyze") is None, reason="systemd-analyze is not installed")
@pytest.mark.parametrize("name", ["worker target", "percent%n", "tail space "])
def test_rendered_unit_passes_real_systemd_verification(machine, name):
    root = machine.base / name
    root.mkdir(mode=0o700)
    machine.system.create_venv(root / "venv")
    # Verification resolves Requires=docker.service from the unit's own directory.
    (root / "docker.service").write_text(
        "[Unit]\nDescription=Test dependency only\nDefaultDependencies=no\n"
        "[Service]\nType=oneshot\nExecStart=/bin/true\nRemainAfterExit=yes\n"
    )
    machine.system.verify_with_systemd = True

    machine.installer["install_service"](root, {}, str(root / "venv" / "bin" / "python"))

    unit_path = root / SERVICE_NAME
    # The defect the escaping prevents: a quoted WorkingDirectory is rejected by the same parser.
    unit_path.write_text(
        "".join(
            "WorkingDirectory=" + machine.installer["unit_argument"](str(root)) + "\n"
            if line.startswith("WorkingDirectory=")
            else line
            for line in unit_path.read_text().splitlines(keepends=True)
        )
    )
    with pytest.raises(SystemExit):
        machine.installer["command"](["systemd-analyze", "--man=no", "verify", str(unit_path)])


@pytest.mark.skipif(shutil.which("systemd-analyze") is None, reason="systemd-analyze is not installed")
@pytest.mark.parametrize("name", ["dollar$HOME", 'double"quote', "back\\slash"])
def test_interpreter_path_systemd_cannot_execute_is_never_installed(machine, capsys, name):
    root = machine.base / name
    root.mkdir(mode=0o700)
    machine.system.create_venv(root / "venv")
    machine.system.verify_with_systemd = True

    with failing_with(capsys, "target_command_failed"):
        machine.installer["install_service"](root, {}, str(root / "venv" / "bin" / "python"))

    assert machine.system.commands_named("sudo") == []


# ---- configuration-derived values ---------------------------------------------------------------


def test_stop_timeout_covers_the_default_projects_and_never_goes_below_the_minimum(installer):
    assert installer["stop_timeout_seconds"]({}) == 10 * 100 + 30
    assert installer["stop_timeout_seconds"]({"max_active_projects": 1}) == 90


def test_the_installer_applies_the_workers_own_defaults(installer):
    assert installer["DEFAULT_MAX_ACTIVE_PROJECTS"] == WorkerConfiguration.max_active_projects == 100
    assert installer["DEFAULT_STOP_TIMEOUT_SECONDS"] == WorkerConfiguration.stop_timeout_seconds


def test_stop_timeout_covers_every_projects_container_stop_budget(installer):
    configuration = {"stop_timeout_seconds": 100, "max_active_projects": 3}

    assert installer["stop_timeout_seconds"](configuration) == 330


@pytest.mark.parametrize(
    "configuration",
    [
        {"stop_timeout_seconds": "10"},
        {"stop_timeout_seconds": 1.5},
        {"stop_timeout_seconds": True},
        {"max_active_projects": "3"},
        {"max_active_projects": None},
    ],
)
def test_stop_timeout_rejects_non_integer_settings(installer, capsys, configuration):
    with failing_with(capsys, "invalid_worker_settings"):
        installer["stop_timeout_seconds"](configuration)


@pytest.fixture
def layout(tmp_path):
    """Sibling directories for the deployment root, the checkout and unrelated data."""
    base = tmp_path.resolve()
    paths = SimpleNamespace(
        root=base / "deployment", checkout=base / "sources", data=base / "data", base=base
    )
    for path in (paths.root, paths.checkout, paths.data):
        path.mkdir()
    return paths


def test_unreachable_sources_passes_when_mount_roots_are_elsewhere(installer, layout):
    configuration = {"allowed_mount_roots": [str(layout.data)]}

    installer["require_unreachable_sources"](configuration, layout.root, layout.checkout)
    installer["require_unreachable_sources"]({}, layout.root, layout.checkout)


@pytest.mark.parametrize("contained", ["root", "checkout"])
@pytest.mark.parametrize("mount", ["itself", "parent"])
def test_unreachable_sources_fails_when_a_mount_root_contains_either(
    installer, layout, capsys, contained, mount
):
    protected = getattr(layout, contained)
    mount_root = protected if mount == "itself" else layout.base
    configuration = {"allowed_mount_roots": [str(layout.data), str(mount_root)]}

    with failing_with(capsys, "mount_root_contains_worker_sources"):
        installer["require_unreachable_sources"](configuration, layout.root, layout.checkout)


def test_docker_socket_accepts_a_readable_writable_path(installer, tmp_path):
    socket_path = tmp_path / "docker.sock"
    socket_path.touch()

    installer["require_docker_socket"](f"unix://{socket_path}")


def test_docker_socket_missing(installer, tmp_path, capsys):
    with failing_with(capsys, "docker_socket_missing"):
        installer["require_docker_socket"](f"unix://{tmp_path}/absent.sock")


def test_docker_socket_present_but_unusable_by_this_account(installer, tmp_path, capsys, monkeypatch):
    socket_path = tmp_path / "docker.sock"
    socket_path.touch()
    monkeypatch.setattr(os, "access", lambda path, mode: False)

    with failing_with(capsys, "docker_socket_permission_denied"):
        installer["require_docker_socket"](f"unix://{socket_path}")


def test_docker_socket_rejects_a_malformed_endpoint(installer, capsys):
    with failing_with(capsys, "invalid_worker_settings"):
        installer["require_docker_socket"]("unix://[unterminated")


def test_two_accounts_can_install_and_remove_workers_independently(machine, monkeypatch):
    other_root = machine.base / "second-worker"
    monkeypatch.delenv("KHAI_TARGET_ID")
    machine.install()
    first_unit = machine.unit_dir / SERVICE_NAME
    shutil.copyfile(machine.root / SERVICE_NAME, first_unit)
    first_id = json.loads((machine.root / "worker.json").read_bytes())["target_id"]
    machine.system.calls.clear()
    machine.system.active = False
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: SimpleNamespace(pw_name="second-user"))
    machine.installer["setup"](str(other_root), PYTHON)
    second_name = "khai-worker-second-user.service"
    assert (other_root / second_name).is_file()
    assert json.loads((other_root / "worker.json").read_bytes())["target_id"] != first_id
    assert machine.system.commands_named("sudo", "-n", "systemctl", "enable", "--now", second_name)
    machine.installer["uninstall"](str(other_root))
    assert all(SERVICE_NAME not in " ".join(call) for call in machine.system.calls)
    assert first_unit.read_bytes() == (machine.root / SERVICE_NAME).read_bytes()


def test_upgrade_preserves_existing_target_identity(machine, monkeypatch):
    machine.install()
    monkeypatch.delenv("KHAI_TARGET_ID")
    machine.install()
    assert json.loads((machine.root / "worker.json").read_bytes())["target_id"] == "target-1"


def test_install_and_uninstall_refuse_a_unit_for_a_different_root(machine, capsys):
    (machine.unit_dir / SERVICE_NAME).write_text("WorkingDirectory=/another/root/\n")
    with failing_with(capsys, "worker_service_uses_different_root"):
        machine.install()
    with failing_with(capsys, "worker_service_uses_different_root"):
        machine.installer["uninstall"](str(machine.root))
    assert machine.system.calls == []


# ---- diagnostics --------------------------------------------------------------------------------


@pytest.mark.parametrize("value", [None, "", "setup.log", "relative/setup.log"])
def test_diagnostic_log_requires_an_absolute_path(installer, capsys, monkeypatch, value):
    monkeypatch.delenv("KHAI_SETUP_LOG", raising=False)
    if value is not None:
        monkeypatch.setenv("KHAI_SETUP_LOG", value)

    with failing_with(capsys, "missing_setup_log_path"):
        installer["diagnostic_log"]()


def test_diagnostic_log_appends_for_the_group_only(installer, tmp_path, monkeypatch):
    log = tmp_path / "setup.log"
    log.touch(mode=0o600)
    monkeypatch.setenv("KHAI_SETUP_LOG", str(log))

    for text in (b"first\n", b"second\n"):
        with installer["diagnostic_log"]() as stream:
            stream.write(text)

    assert log.read_bytes() == b"first\nsecond\n"
    assert stat.S_IMODE(log.stat().st_mode) == 0o660


def test_diagnostic_log_does_not_follow_a_symlink(installer, tmp_path, monkeypatch):
    other = tmp_path / "other"
    other.write_text("unchanged")
    log = tmp_path / "setup.log"
    log.symlink_to(other)
    monkeypatch.setenv("KHAI_SETUP_LOG", str(log))

    with pytest.raises(OSError):
        installer["diagnostic_log"]()

    assert other.read_text() == "unchanged"


@pytest.mark.parametrize("error_type", [OSError, ValueError, KeyError, subprocess.SubprocessError])
def test_failure_keeps_frames_without_values_in_the_private_log(
    machine, monkeypatch, capsys, error_type
):
    def exploding_run(argv, **kwargs):
        raise error_type(SECRET)

    monkeypatch.setattr(subprocess, "run", exploding_run)
    monkeypatch.setattr(sys, "argv", ["setup_worker.py", str(machine.root), PYTHON])

    with pytest.raises(SystemExit) as caught:
        machine.installer["main"]()

    text = machine.log.read_text()
    assert caught.value.code == 1
    assert "run_command" in text and "exploding_run" in text and error_type.__name__ in text
    assert "setup_worker.py" in text
    assert SECRET not in text
    assert stat.S_IMODE(machine.log.stat().st_mode) == 0o660
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "KHAI_SETUP_ERROR:invalid_deployment_or_target_state\n"


def test_failure_does_not_follow_a_diagnostic_symlink(machine, monkeypatch, capsys):
    other = machine.base / "unrelated"
    other.write_text("unchanged")
    machine.log.unlink()
    machine.log.symlink_to(other)
    monkeypatch.setattr(sys, "argv", ["setup_worker.py", str(machine.root), PYTHON])

    with pytest.raises(SystemExit):
        machine.installer["main"]()

    assert other.read_text() == "unchanged"
    assert capsys.readouterr().err == "KHAI_SETUP_ERROR:invalid_deployment_or_target_state\n"


# ---- atomic writes and subprocess-backed state --------------------------------------------------


@pytest.fixture
def workdir(tmp_path):
    directory = tmp_path / "work"
    directory.mkdir()
    return directory


def test_atomic_write_replaces_content_and_leaves_no_temporary_file(installer, workdir):
    target = workdir / "worker.json"
    target.write_bytes(b"old")

    installer["atomic_write"](target, b"new")

    assert target.read_bytes() == b"new"
    assert stat.S_IMODE(target.stat().st_mode) == 0o660
    assert list(workdir.iterdir()) == [target]


def test_atomic_write_refuses_a_symlink_destination(installer, workdir, capsys):
    other = workdir / "other"
    other.write_text("unchanged")
    target = workdir / "worker.json"
    target.symlink_to(other)

    with failing_with(capsys, "unsafe_target_path"):
        installer["atomic_write"](target, b"new")

    assert other.read_text() == "unchanged"


def test_atomic_write_failure_keeps_the_previous_content(installer, workdir, monkeypatch):
    target = workdir / "worker.json"
    target.write_bytes(b"old")

    def refuse(source, destination):
        raise OSError("replace refused")

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(OSError):
        installer["atomic_write"](target, b"new")

    assert target.read_bytes() == b"old"
    assert list(workdir.iterdir()) == [target]


@pytest.mark.parametrize(
    "stdout,returncode,state",
    [
        (show_output("loaded", "active", "running"), 0, "active"),
        (show_output("loaded", "inactive", "dead"), 0, "inactive"),
        (show_output("loaded", "failed", "failed"), 0, "failed"),
        (show_output("not-found", "inactive", "dead"), 4, "inactive"),
    ],
)
def test_service_state_reports_stable_states(machine, monkeypatch, stdout, returncode, state):
    monkeypatch.setattr(subprocess, "run", lambda argv, **kwargs: result(returncode, stdout))

    assert machine.installer["service_state"](SERVICE_NAME) == state


@pytest.mark.parametrize(
    "stdout",
    [
        show_output("loaded", "activating", "auto-restart"),
        show_output("loaded", "active", "auto-restart"),
        show_output("loaded", "deactivating", "stop-sigterm"),
        show_output("loaded", "reloading", "reload"),
    ],
)
def test_service_state_refuses_transitional_units(machine, monkeypatch, capsys, stdout):
    monkeypatch.setattr(subprocess, "run", lambda argv, **kwargs: result(0, stdout))

    with failing_with(capsys, "worker_service_transitioning_stop_service_first"):
        machine.installer["service_state"](SERVICE_NAME)


@pytest.mark.parametrize(
    "stdout,returncode",
    [
        (b"not key value pairs\n", 0),
        (b"LoadState=loaded\nActiveState=active\n", 0),
        (b"LoadState=loaded\nActiveState=active\nSubState=running\nExtra=1\n", 0),
        ("LoadState=loaded\nActiveState=activé\nSubState=x\n".encode(), 0),
        (show_output("loaded", "active", "running"), 1),
        (show_output("masked", "inactive", "dead"), 0),
        (b"", 1),
    ],
)
def test_service_state_fails_closed_on_unreadable_output(
    machine, monkeypatch, capsys, stdout, returncode
):
    monkeypatch.setattr(subprocess, "run", lambda argv, **kwargs: result(returncode, stdout))

    with failing_with(capsys, "worker_service_state_unavailable"):
        machine.installer["service_state"](SERVICE_NAME)


def probe_returning(outcome):
    """Build a ``subprocess.run`` that yields ``outcome``, raising it when it is an exception."""

    def fake_run(argv, **kwargs):
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    return fake_run


def test_readiness_probe_passes_when_the_probe_exits_cleanly(machine, monkeypatch):
    monkeypatch.setattr(subprocess, "run", probe_returning(result(0)))

    machine.installer["readiness_probe"]("/venv/bin/python", machine.root / "worker.json")


def test_readiness_probe_runs_the_installed_interpreter_against_the_configuration(machine):
    machine.installer["readiness_probe"]("/venv/bin/python", machine.root / "worker.json")

    argv = machine.system.calls[0]
    assert argv[0] == "/venv/bin/python" and argv[1] == "-c"
    assert argv[-1] == str(machine.root / "worker.json")
    assert "load_configuration" in argv[2] and "create_runtime(c)" in argv[2]
    assert argv[2].index("worker_ssl_context(c)") < argv[2].index("create_runtime(c)")


def test_readiness_probe_forwards_a_well_formed_reason_code(machine, monkeypatch, capsys):
    monkeypatch.setattr(subprocess, "run", probe_returning(result(1, b"nvidia_driver_unavailable\n")))

    with failing_with(capsys, "nvidia_driver_unavailable"):
        machine.installer["readiness_probe"]("/venv/bin/python", machine.root / "worker.json")

    assert b"nvidia_driver_unavailable" in machine.log.read_bytes()


@pytest.mark.parametrize(
    "stdout",
    [
        b"",
        b"Traceback (most recent call last)",
        b"UPPER_CASE",
        b"9starts_with_digit",
        b"a" * 65,
        b"x; rm -rf /",
    ],
)
def test_readiness_probe_replaces_an_unsafe_reason_with_a_generic_code(
    machine, monkeypatch, capsys, stdout
):
    monkeypatch.setattr(subprocess, "run", probe_returning(result(1, stdout)))

    with failing_with(capsys, "readiness_probe_failed"):
        machine.installer["readiness_probe"]("/venv/bin/python", machine.root / "worker.json")


@pytest.mark.parametrize(
    "error", [subprocess.TimeoutExpired(cmd="probe", timeout=90), FileNotFoundError("no interpreter")]
)
def test_readiness_probe_reports_an_unavailable_probe(machine, monkeypatch, capsys, error):
    monkeypatch.setattr(subprocess, "run", probe_returning(error))

    with failing_with(capsys, "readiness_probe_unavailable"):
        machine.installer["readiness_probe"]("/venv/bin/python", machine.root / "worker.json")


# ---- command-line handling ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["/srv/worker"],
        ["--uninstall"],
        ["/srv/worker", PYTHON, "extra"],
        ["/checkout/src", "/srv/worker", PYTHON],
        ["--uninstall", "/srv/worker", "extra"],
    ],
)
def test_main_rejects_the_wrong_number_of_arguments(installer, monkeypatch, capsys, arguments):
    monkeypatch.setattr(sys, "argv", ["setup_worker.py", *arguments])
    routed = []
    monkeypatch.setitem(installer, "setup", lambda *args: routed.append(("setup", args)))
    monkeypatch.setitem(installer, "uninstall", lambda *args: routed.append(("uninstall", args)))

    with failing_with(capsys, "invalid_setup_arguments"):
        installer["main"]()

    assert routed == []


def test_main_routes_uninstall_to_removal(installer, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["setup_worker.py", "--uninstall", "/srv/worker"])
    routed = []
    monkeypatch.setitem(installer, "setup", lambda *args: routed.append(("setup", args)))
    monkeypatch.setitem(installer, "uninstall", lambda *args: routed.append(("uninstall", args)))

    installer["main"]()

    assert routed == [("uninstall", ("/srv/worker",))]


def test_main_routes_root_and_python_to_setup(installer, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["setup_worker.py", "/srv/worker", PYTHON])
    routed = []
    monkeypatch.setitem(installer, "setup", lambda *args: routed.append(("setup", args)))
    monkeypatch.setitem(installer, "uninstall", lambda *args: routed.append(("uninstall", args)))

    installer["main"]()

    assert routed == [("setup", ("/srv/worker", PYTHON))]


def test_uninstall_removes_the_service_and_keeps_state(machine, capsys):
    (machine.root / "state").mkdir()
    (machine.root / "state" / "journal").write_text("kept")
    machine.receipt.write_text("{}")

    machine.installer["uninstall"](str(machine.root))

    unit = str(machine.unit_dir / SERVICE_NAME)
    assert machine.system.calls == [
        ["sudo", "-n", "systemctl", "disable", "--now", SERVICE_NAME],
        ["sudo", "-n", "rm", "-f", unit],
        ["sudo", "-n", "systemctl", "daemon-reload"],
    ]
    assert not machine.receipt.exists()
    assert (machine.root / "state" / "journal").read_text() == "kept"
    assert SERVICE_NAME in capsys.readouterr().out


@pytest.mark.parametrize("root", ["relative", "/srv/../etc"])
def test_uninstall_rejects_an_unsafe_root_before_any_command(machine, capsys, root):
    with failing_with(capsys, "invalid_target_root"):
        machine.installer["uninstall"](root)

    assert machine.system.calls == []


# ---- installing onto the machine ----------------------------------------------------------------


def test_install_creates_group_only_state_and_data_but_no_package_directory(machine):
    machine.install()

    for name in ("state", "data"):
        directory = machine.root / name
        assert directory.is_dir()
        assert stat.S_IMODE(directory.stat().st_mode) == 0o2770
        assert directory.stat().st_uid == os.getuid()
    assert not (machine.root / "packages").exists()


def test_installed_service_creates_files_for_its_group_only(machine):
    machine.install()

    assert "\nUMask=0007\n" in (machine.root / SERVICE_NAME).read_text()


def test_install_reports_a_human_readable_summary(machine, capsys):
    machine.install()

    output = capsys.readouterr().out
    assert output.startswith("KHAI worker ready.\n")
    for expected in (
        SERVICE_NAME,
        "worker-1",
        str(machine.root),
        "192.0.2.10:43123",
        f"systemctl status {SERVICE_NAME}",
    ):
        assert expected in output
    assert not output.lstrip().startswith("{")


def test_install_writes_group_configuration_and_a_receipt_of_exactly_the_deployed_sources(machine):
    machine.install()

    configuration = json.loads((machine.root / "worker.json").read_text())
    assert stat.S_IMODE((machine.root / "worker.json").stat().st_mode) == 0o660
    assert configuration["worker_id"] == "worker-1"
    assert configuration["host"] == "192.0.2.10" and configuration["host_port"] == 43123
    assert configuration["state_dir"] == str(machine.root / "state")
    assert configuration["allowed_mount_roots"] == [str(machine.root / "data")]
    assert set(json.loads(machine.receipt.read_text())) == {"khai", "worker.json"}


# ---- settings of an earlier version ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "value"), [("KHAI_WORKER_TOKEN", TOKEN), ("KHAI_ALLOWED_IMAGES", "nvcr.io/nvidia/tao:latest")]
)
def test_a_setting_that_is_no_longer_read_is_named_and_changes_nothing(
    machine, monkeypatch, capsys, name, value
):
    machine.install()
    before = deployed_files(machine.root)
    machine.system.calls.clear()
    capsys.readouterr()
    monkeypatch.setenv(name, value)

    machine.install()

    assert capsys.readouterr().err.count(f"Note: {name} is ignored: ") == 1
    assert f"{name} is ignored: " in machine.log.read_text()
    assert deployed_files(machine.root) == before
    assert machine.system.commands_named("sudo") == []  # the service runs on


def test_a_token_of_an_older_gateway_is_kept_nowhere(machine, monkeypatch, capsys):
    seen = []
    machine.system.watch = lambda argv: seen.append("KHAI_WORKER_TOKEN" in os.environ)
    monkeypatch.setenv("KHAI_WORKER_TOKEN", TOKEN)

    machine.install()

    assert not any(TOKEN.encode() in content for content in deployed_files(machine.root).values())
    assert TOKEN not in machine.log.read_text() + "".join(capsys.readouterr())
    assert seen and not any(seen)


def test_the_setup_says_which_version_of_the_worker_service_it_installed(machine, capsys):
    machine.install()
    assert f"version     {WORKER_SERVICE_VERSION}\n" in capsys.readouterr().out


# ---- the encrypted channel ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def gateway_certificate(tmp_path_factory):
    return certificate(tmp_path_factory.mktemp("gateway"), "192.0.2.10")


@pytest.fixture
def encrypted(machine, monkeypatch, gateway_certificate):
    """The machine, for a worker with the encrypted channel."""
    monkeypatch.setenv("KHAI_HOST_CA_FILE", str(gateway_certificate.certificate))
    return machine


def worker_json(machine):
    return json.loads((machine.root / "worker.json").read_text())


def test_an_encrypted_worker_gets_a_copy_of_the_certificate(encrypted, gateway_certificate, capsys):
    encrypted.install()

    copy = encrypted.root / "host-ca.pem"
    assert copy.read_bytes() == gateway_certificate.certificate.read_bytes()
    assert stat.S_IMODE(copy.stat().st_mode) == 0o660
    assert worker_json(encrypted)["host_tls"] == {"ca_file": str(copy), "name": None}
    installed = load_configuration(encrypted.root / "worker.json")
    assert installed.host_tls == HostTls(ca_file=copy)
    assert "channel     encrypted" in capsys.readouterr().out


def test_a_worker_without_these_settings_is_told_that_its_channel_is_plain(machine, capsys):
    machine.install()

    assert "host_tls" not in worker_json(machine)
    assert "channel     plain text, only for a trusted network" in capsys.readouterr().out


def test_without_a_certificate_the_worker_uses_those_that_its_machine_trusts(encrypted, monkeypatch):
    monkeypatch.delenv("KHAI_HOST_CA_FILE")
    monkeypatch.setenv("KHAI_HOST_CERTIFICATE_NAME", "gateway.example.com")

    encrypted.install()

    assert worker_json(encrypted)["host_tls"] == {"ca_file": None, "name": "gateway.example.com"}
    assert not (encrypted.root / "host-ca.pem").exists()


def test_a_later_setup_keeps_how_the_worker_checks_its_gateway(encrypted, monkeypatch, capsys):
    monkeypatch.setenv("KHAI_HOST_CERTIFICATE_NAME", "gateway.example.com")
    encrypted.install()
    before = deployed_files(encrypted.root)
    for name in ("KHAI_HOST_CA_FILE", "KHAI_HOST_CERTIFICATE_NAME"):
        monkeypatch.delenv(name)
    encrypted.system.calls.clear()

    encrypted.install()

    assert deployed_files(encrypted.root) == before
    assert encrypted.system.commands_named("sudo") == []


def test_another_certificate_is_installed_without_touching_the_running_service(
    encrypted, monkeypatch, tmp_path
):
    encrypted.install()
    newer = certificate(tmp_path / "newer", "192.0.2.10").certificate
    monkeypatch.setenv("KHAI_HOST_CA_FILE", str(newer))
    encrypted.system.calls.clear()

    encrypted.install()

    assert (encrypted.root / "host-ca.pem").read_bytes() == newer.read_bytes()
    assert encrypted.system.commands_named("sudo") == []


@pytest.mark.parametrize("content", [None, "", "no certificate"], ids=["no file", "empty", "other text"])
def test_a_file_without_a_certificate_stops_the_setup(encrypted, monkeypatch, capsys, tmp_path, content):
    given = tmp_path / "given.pem"
    if content is not None:
        given.write_text(content)
    monkeypatch.setenv("KHAI_HOST_CA_FILE", str(given))

    with failing_with(capsys, "invalid_khai_host_ca_file"):
        encrypted.install()

    assert f"{given} holds no certificate" in encrypted.log.read_text()
    assert encrypted.system.calls == [] and not (encrypted.root / "host-ca.pem").exists()


def test_the_private_key_of_the_gateway_is_never_copied_to_a_worker(
    encrypted, monkeypatch, capsys, tmp_path, gateway_certificate
):
    both = tmp_path / "both.pem"
    both.write_text(gateway_certificate.certificate.read_text() + gateway_certificate.key.read_text())
    monkeypatch.setenv("KHAI_HOST_CA_FILE", str(both))

    with failing_with(capsys, "invalid_khai_host_ca_file"):
        encrypted.install()

    assert "holds a private key" in encrypted.log.read_text()
    assert not any(b"PRIVATE KEY" in content for content in deployed_files(encrypted.root).values())


def test_only_an_explicit_setting_goes_back_to_the_plain_channel(encrypted, monkeypatch, capsys):
    encrypted.install()
    monkeypatch.delenv("KHAI_HOST_CA_FILE")
    monkeypatch.setenv("KHAI_HOST_TLS", "false")

    encrypted.install()

    assert "host_tls" not in worker_json(encrypted)
    assert "channel     plain text" in capsys.readouterr().out


def test_settings_that_ask_for_both_channels_stop_the_setup(encrypted, monkeypatch, capsys):
    """The admin gave a certificate, so the worker must not end up on the plain channel."""
    monkeypatch.setenv("KHAI_HOST_TLS", "false")

    with failing_with(capsys, "invalid_worker_settings"):
        encrypted.install()

    assert "KHAI_HOST_TLS" in encrypted.log.read_text()
    assert encrypted.system.calls == []


def test_an_upgrade_from_the_version_with_a_login_keeps_the_encrypted_channel(
    encrypted, monkeypatch, capsys
):
    encrypted.install()
    former = worker_json(encrypted)
    former |= {"schema_version": 3, "token_file": str(encrypted.root / "worker-token"), "allowed_images": []}
    (encrypted.root / "worker.json").write_text(json.dumps(former))
    monkeypatch.delenv("KHAI_HOST_CA_FILE")

    encrypted.install()

    new = worker_json(encrypted)
    assert new["schema_version"] == 4 and not {"token_file", "allowed_images"} & set(new)
    assert new["host_tls"] == former["host_tls"] and new["target_id"] == former["target_id"]


def test_the_readiness_check_finds_a_damaged_copy_of_the_certificate(encrypted):
    encrypted.install()
    probe = next(argv for argv in encrypted.system.calls if "-c" in argv)  # the next one is about sandboxes
    (encrypted.root / "host-ca.pem").write_text("damaged")

    checked = encrypted.system.real_run([sys.executable, *probe[1:]], capture_output=True, text=True)

    assert (checked.returncode, checked.stdout) == (1, "host_ca_unavailable\n")


def _set_openshell_environment(monkeypatch):
    monkeypatch.delenv("KHAI_DOCKER_ENDPOINT")
    monkeypatch.setenv("KHAI_WORKER_RUNTIME", "openshell")
    monkeypatch.setenv("KHAI_WORKER_IMAGE", "registry.invalid/cpu@sha256:" + "f" * 64)
    for field in ("CA", "CERT", "KEY"):
        monkeypatch.setenv(f"KHAI_WORKER_TLS_{field}", f"/srv/khai/{field}.pem")


@pytest.mark.parametrize("runtime,version", [("openshell", 3), ("openshell-gpu", 4), ("openshell-target", 5)])
def test_openshell_installs_sdk_without_direct_docker_requirements(machine, monkeypatch, runtime, version):
    _set_openshell_environment(monkeypatch)
    monkeypatch.setenv("KHAI_WORKER_RUNTIME", runtime)
    if runtime == "openshell-gpu":
        monkeypatch.setenv("KHAI_WORKER_GPU_MAP", '{"0":"GPU-11111111-1111-1111-1111-111111111111"}')
        monkeypatch.setenv("KHAI_WORKER_GPU_ROOT", "/srv/scripts")
    elif runtime == "openshell-target":
        monkeypatch.delenv("KHAI_WORKER_IMAGE")
        monkeypatch.setenv("KHAI_WORKER_IMAGES", json.dumps(["registry.invalid/model@sha256:" + "a" * 64]))
    machine.install()
    config = json.loads((machine.root / "worker.json").read_text())
    assert config["runtime"] == runtime and config["schema_version"] == version
    assert "docker_endpoint" not in config and "data_dir" not in config
    assert any(
        "install" in call and call[-1] == str(machine.checkout) + "[compute,sandbox]"
        for call in machine.system.calls
    )
    assert "docker.service" not in (machine.root / SERVICE_NAME).read_text()
    assert machine.system.active


@pytest.mark.parametrize("first", ["mtls", "ws"])
def test_transport_change_cannot_overwrite_an_installed_worker(machine, monkeypatch, capsys, first):
    _set_openshell_environment(monkeypatch)

    def set_transport(mode):
        monkeypatch.setenv("KHAI_WORKER_TRANSPORT", mode)
        for field in ("CA", "CERT", "KEY"):
            if mode == "ws":
                monkeypatch.delenv(f"KHAI_WORKER_TLS_{field}")
            else:
                monkeypatch.setenv(f"KHAI_WORKER_TLS_{field}", f"/srv/khai/{field}.pem")

    set_transport(first)
    machine.install()
    machine.install()
    configuration = json.loads((machine.root / "worker.json").read_text())
    if first == "ws":
        assert configuration["transport"] == "ws"
        assert not any(key.startswith("tls_") for key in configuration)
    original = deployed_files(machine.root)
    machine.system.calls.clear()
    set_transport("ws" if first == "mtls" else "mtls")
    with failing_with(capsys, "worker_runtime_change_requires_new_root"):
        machine.install()
    assert machine.system.active and machine.system.calls == []
    assert deployed_files(machine.root) == original


@pytest.mark.parametrize("runtime", ["openshell-gpu", "openshell-target"])
def test_reinstall_cannot_rebind_gpu_devices_under_a_live_service(machine, monkeypatch, capsys, runtime):
    from khai.integrations.compute.workers.settings import gpu_runtime_marker

    _set_openshell_environment(monkeypatch)
    monkeypatch.setenv("KHAI_WORKER_RUNTIME", runtime)
    monkeypatch.setenv("KHAI_WORKER_GPU_MAP", '{"0":"GPU-11111111-1111-1111-1111-111111111111"}')
    if runtime == "openshell-target":
        monkeypatch.delenv("KHAI_WORKER_IMAGE")
        monkeypatch.setenv("KHAI_WORKER_IMAGES", json.dumps(["registry.invalid/model@sha256:" + "a" * 64]))
    else:
        monkeypatch.setenv("KHAI_WORKER_GPU_ROOT", "/srv/scripts")
    machine.install()
    config = json.loads((machine.root / "worker.json").read_text())
    marker = machine.root / "state" / ".khai-runtime-v1"
    marker.parent.mkdir(exist_ok=True)
    marker.write_bytes(gpu_runtime_marker(config))
    machine.install()
    machine.system.calls.clear()
    original = deployed_files(machine.root)
    monkeypatch.setenv("KHAI_WORKER_GPU_MAP", '{"0":"GPU-22222222-2222-2222-2222-222222222222"}')
    with failing_with(capsys, "worker_runtime_change_requires_new_root"):
        machine.install()
    assert machine.system.active and machine.system.calls == []
    assert deployed_files(machine.root) == original


@pytest.mark.parametrize("runtime", ["openshell", "openshell-gpu"])
@pytest.mark.parametrize("change", ["enable", "disable", "replace", "replace-before-startup"])
def test_reinstall_preserves_target_image_grants(machine, monkeypatch, capsys, runtime, change):
    from khai.integrations.compute.workers.settings import gpu_runtime_marker

    _set_openshell_environment(monkeypatch)
    if runtime == "openshell-gpu":
        monkeypatch.setenv("KHAI_WORKER_RUNTIME", runtime)
        monkeypatch.setenv("KHAI_WORKER_GPU_MAP", '{"0":"GPU-11111111-1111-1111-1111-111111111111"}')
        monkeypatch.setenv("KHAI_WORKER_GPU_ROOT", "/srv/scripts")
    images = ["edge@sha256:" + "a" * 64, "model@sha256:" + "b" * 64]
    name = "KHAI_WORKER_TARGET_IMAGES"
    if change != "enable":
        monkeypatch.setenv(name, json.dumps(images[::-1]))
    machine.install()
    config = json.loads((machine.root / "worker.json").read_text())
    if change != "enable":
        assert config["runtime"] == runtime and config["schema_version"] == 6
        assert config["target_images"] == images
        monkeypatch.setenv(name, json.dumps(images))
    if change != "replace-before-startup":
        marker = machine.root / "state" / ".khai-runtime-v1"
        marker.parent.mkdir(exist_ok=True)
        marker.write_bytes(gpu_runtime_marker(config))
    machine.install()
    machine.system.calls.clear()
    original = deployed_files(machine.root)
    if change == "disable":
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, json.dumps(images[:1]))
    with failing_with(capsys, "worker_runtime_change_requires_new_root"):
        machine.install()
    assert machine.system.active and machine.system.calls == []
    assert deployed_files(machine.root) == original


@pytest.mark.parametrize("marker", [None, b"openshell\n"])
def test_reinstall_checks_target_grants_against_surviving_state(machine, monkeypatch, capsys, marker):
    _set_openshell_environment(monkeypatch)
    monkeypatch.setenv("KHAI_WORKER_TARGET_IMAGES", json.dumps(["edge@sha256:" + "a" * 64]))
    machine.install()
    state = machine.root / "state"
    state.mkdir(exist_ok=True)
    (state / "projects.sqlite").touch()
    if marker:
        (state / ".khai-runtime-v1").write_bytes(marker)
    machine.system.calls.clear()
    original = deployed_files(machine.root)
    with failing_with(capsys, "worker_runtime_change_requires_new_root"):
        machine.install()
    assert machine.system.active and machine.system.calls == []
    assert deployed_files(machine.root) == original


@pytest.mark.parametrize("started_openshell", [True, False])
def test_reinstall_cannot_change_the_runtime_of_existing_journals(
    machine, monkeypatch, capsys, started_openshell
):
    if started_openshell:
        _set_openshell_environment(monkeypatch)
    machine.install()
    machine.system.calls.clear()
    original = deployed_files(machine.root)
    if started_openshell:
        for name in ("RUNTIME", "IMAGE", "TLS_CERT", "TLS_CA", "TLS_KEY"):
            monkeypatch.delenv(f"KHAI_WORKER_{name}")
    else:
        _set_openshell_environment(monkeypatch)
    with failing_with(capsys, "worker_runtime_change_requires_new_root"):
        machine.install()
    assert machine.system.calls == []
    assert deployed_files(machine.root) == original


def test_install_registers_the_named_service_running_as_the_installing_account(machine):
    machine.install()

    unit = (machine.root / SERVICE_NAME).read_text()
    root = machine.root
    assert f"User={os.getuid()}\nGroup={os.getgid()}\n" in unit
    assert f"WorkingDirectory={root}/\n" in unit
    assert (
        f'ExecStart="{root}/venv/bin/python" -m khai.integrations.compute.workers.bootstrap'
        f' --config "{root}/worker.json"\n'
    ) in unit
    assert "TimeoutStopSec=1030\n" in unit  # 10 s for each of the 100 containers it may hold, + 30
    assert machine.system.commands_named("sudo", "-n", "install") == [
        [
            *("sudo", "-n", "install", "-o", "root", "-g", "root", "-m", "0644"),
            str(root / SERVICE_NAME),
            str(machine.unit_dir / SERVICE_NAME),
        ]
    ]
    assert machine.system.commands_named("sudo", "-n", "systemctl", "enable", "--now", SERVICE_NAME)
    assert machine.system.active


def test_install_builds_the_environment_from_exactly_this_checkout(machine):
    machine.install()

    checkout = str(machine.checkout)
    resolve, reinstall = (argv for argv in machine.system.calls if argv[1:4] == ["-m", "pip", "install"])
    assert resolve[-2:] == ["--no-input", f"{checkout}[compute,sandbox]"]
    assert resolve.count("--force-reinstall") == 0
    assert reinstall[-3:] == ["--force-reinstall", "--no-deps", checkout]


@pytest.mark.parametrize(
    "said, shown",
    [
        ("", "may run scripts here, in OpenShell sandboxes"),
        ("no OpenShell gateway was found", "run no scripts here: no OpenShell gateway was found"),
    ],
)
def test_every_worker_gets_the_openshell_sdk_and_says_whether_it_can_run_agents_scripts(
    machine, capsys, said, shown
):
    machine.system.sandbox_answer = said

    machine.install()

    resolve = next(argv for argv in machine.system.calls if argv[1:4] == ["-m", "pip", "install"])
    assert resolve[-1] == f"{machine.checkout}[compute,sandbox]"
    assert "agent_sandboxes" not in worker_json(machine)
    assert f"  agents      {shown}\n" in capsys.readouterr().out

    machine.install()  # nothing has changed, so the service runs on, and may have seen another machine
    assert f"  agents      {shown} (a change since the service started" in capsys.readouterr().out


def test_a_worker_is_installed_without_the_openshell_sdk_where_there_is_none(machine, monkeypatch):
    def without_sdk(argv, **kwargs):
        done = machine.system(argv, **kwargs)
        return result(1) if str(argv[-1]).endswith("[compute,sandbox]") else done

    monkeypatch.setattr(subprocess, "run", without_sdk)
    machine.install()

    installed = [argv[-1] for argv in machine.system.calls if argv[1:4] == ["-m", "pip", "install"]]
    checkout = str(machine.checkout)
    assert installed == [f"{checkout}[compute,sandbox]", f"{checkout}[compute]", checkout]
    assert b"trying without the OpenShell SDK" in machine.log.read_bytes()


def test_a_worker_whose_sandboxes_nobody_can_check_is_installed_all_the_same(machine, capsys):
    """It does all its other work without them."""
    machine.system.sandbox_answer = None

    machine.install()

    output = capsys.readouterr().out
    assert output.startswith("KHAI worker ready.\n") and "agents      not known, see the setup log" in output


def test_the_check_of_the_sandboxes_asks_the_installed_worker(machine, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(machine.base / "no-openshell-here"))
    monkeypatch.delenv("OPENSHELL_GATEWAY", raising=False)
    machine.install()
    (probe,) = (argv for argv in machine.system.calls if "-c" in argv and "unavailable" in argv[-2])

    no_docker = (  # a test asks none
        "from khai.integrations.compute.workers import docker\n"
        "docker.DockerRuntime = type('Docker', (), {'__init__': lambda self, endpoint: None,"
        " 'info': lambda self: {}, 'close': lambda self: None})\n"
    )
    argv = [sys.executable, "-c", no_docker + probe[-2], probe[-1]]
    checked = machine.system.real_run(argv, capture_output=True, text=True)

    assert checked.returncode == 0, checked.stderr
    assert checked.stdout.strip() in (
        "no OpenShell gateway was found",
        "the OpenShell SDK is not installed (khai[sandbox], with Python 3.11 or later)",
        "its Linux is too old for OpenShell, which needs 6.2 or later",
    )


def test_install_fetches_and_installs_nothing_but_python_packages(machine):
    machine.install()

    programs = {argv[0] for argv in machine.system.calls}
    flattened = " ".join(" ".join(argv) for argv in machine.system.calls)
    assert programs.isdisjoint({"git", "curl", "wget", "ssh", "scp", "docker", "apt-get", "dpkg"})
    assert "apt-get" not in flattened and "get.docker.com" not in flattened


def test_install_probes_readiness_before_the_unit_exists_and_verifies_before_installing_it(machine):
    machine.install()

    system = machine.system
    probe = next(i for i, argv in enumerate(system.calls) if "-c" in argv)
    pip = max(i for i, argv in enumerate(system.calls) if argv[1:4] == ["-m", "pip", "install"])
    verify = system.index_of("systemd-analyze", "--man=no", "verify")
    install = system.index_of("sudo", "-n", "install")
    enable = system.index_of("sudo", "-n", "systemctl", "enable")
    assert pip < probe < verify < install < enable


def test_repeating_an_unchanged_install_only_probes_the_running_service(machine, capsys):
    machine.install()
    capsys.readouterr()
    machine.system.calls.clear()

    machine.install()

    state, ready, sandboxes = machine.system.calls
    assert state[:2] == ["systemctl", "show"]
    for probe in (ready, sandboxes):
        assert probe[0] == str(machine.root / "venv" / "bin" / "python") and "-c" in probe
    assert machine.system.commands_named("sudo") == []
    assert capsys.readouterr().out.startswith("KHAI worker ready.")


def test_unchanged_install_with_failing_readiness_neither_restarts_nor_reports_ready(machine, capsys):
    machine.install()
    capsys.readouterr()
    machine.system.calls.clear()
    machine.system.probe_code = "nvidia_driver_unavailable"

    with failing_with(capsys, "nvidia_driver_unavailable"):
        machine.install()

    assert machine.system.commands_named("sudo") == []
    assert machine.system.active


def deployed_files(root):
    """Map every deployed file to its content, excluding the append-only diagnostic log."""
    return {
        path: path.read_bytes()
        for path in root.rglob("*")
        if path.is_file() and path.name != "setup.log"
    }


def change_port(machine, monkeypatch):
    monkeypatch.setenv("KHAI_HOST_PORT", "43124")


def change_core_sources(machine, monkeypatch):
    (machine.checkout / "core").mkdir(exist_ok=True)
    (machine.checkout / "core" / "contracts.py").write_text("changed = True\n")


def change_integrations_sources(machine, monkeypatch):
    (machine.checkout / "integrations" / "added.py").write_text("changed = True\n")


@pytest.mark.parametrize("change", [change_port, change_core_sources, change_integrations_sources])
def test_changed_deployment_stops_the_service_and_drops_the_receipt_before_reinstalling(
    machine, monkeypatch, capsys, change
):
    machine.install()
    capsys.readouterr()
    machine.system.calls.clear()
    receipt_present_at_pip = []

    def observe(argv):
        if argv[1:3] == ["-m", "pip"]:
            receipt_present_at_pip.append(machine.receipt.exists())

    machine.system.watch = observe
    previous_receipt = machine.receipt.read_bytes()
    change(machine, monkeypatch)

    machine.install()

    system = machine.system
    stop = system.index_of("sudo", "-n", "systemctl", "stop", SERVICE_NAME)
    first_pip = next(i for i, argv in enumerate(system.calls) if argv[1:3] == ["-m", "pip"])
    assert stop < first_pip
    assert receipt_present_at_pip == [False, False]
    assert machine.receipt.read_bytes() != previous_receipt
    assert system.active
    assert capsys.readouterr().out.startswith("KHAI worker ready.")


@pytest.mark.parametrize("state", ["activating", "deactivating", "reloading"])
def test_transitional_service_blocks_a_changed_deployment_without_touching_files(
    machine, monkeypatch, capsys, state
):
    machine.install()
    capsys.readouterr()
    before = deployed_files(machine.root)
    machine.system.calls.clear()
    machine.system.transition = state
    monkeypatch.setenv("KHAI_HOST_PORT", "43124")

    with failing_with(capsys, "worker_service_transitioning_stop_service_first"):
        machine.install()

    assert [argv[:2] for argv in machine.system.calls] == [["systemctl", "show"]]
    assert deployed_files(machine.root) == before


def test_failed_readiness_probe_installs_and_starts_nothing(machine, capsys):
    machine.system.probe_code = "nvidia_driver_unavailable"

    with failing_with(capsys, "nvidia_driver_unavailable"):
        machine.install()

    assert machine.system.commands_named("sudo") == []
    assert list(machine.unit_dir.iterdir()) == []
    assert not machine.receipt.exists()
    assert not machine.system.active


def test_failed_unit_verification_installs_and_starts_nothing(machine, capsys):
    machine.system.verify_fails = True

    with failing_with(capsys, "target_command_failed"):
        machine.install()

    assert machine.system.commands_named("systemd-analyze")
    assert machine.system.commands_named("sudo") == []
    assert not machine.receipt.exists()
    assert not machine.system.active


@pytest.mark.parametrize(
    "name", ["khai-worker.service", "khai-worker-3f9a1c.service", "khai-worker-other.service"]
)
def test_unit_using_same_root_stops_installation_before_any_environment_change(machine, capsys, name):
    (machine.unit_dir / name).write_text(f"WorkingDirectory={machine.root}/\n")

    with failing_with(capsys, "worker_root_used_by_other_service"):
        machine.install()

    assert not any(argv[1:3] == ["-m", "pip"] for argv in machine.system.calls)
    assert not (machine.root / "worker.json").exists()
    assert not (machine.root / "venv").exists()


@pytest.mark.parametrize("states", [("disabled", "active"), ("enabled", "failed"), ("static", "inactive")])
def test_another_unit_on_the_root_that_is_enabled_or_running_stops_setup(machine, capsys, states):
    (machine.unit_dir / "khai-worker.service").write_text(f"WorkingDirectory={machine.root}\n")
    machine.system.units["khai-worker.service"] = states

    with failing_with(capsys, "worker_root_used_by_other_service"):
        machine.install()

    assert "KHAI_SETUP_ERROR:worker_root_used_by_other_service (" in machine.log.read_text()
    assert "sudo systemctl disable --now khai-worker.service" in machine.log.read_text()
    assert not (machine.root / "venv").exists()


@pytest.mark.parametrize("states", [("disabled", "inactive"), ("disabled", "failed"), ("masked", "inactive")])
def test_a_disabled_stopped_unit_on_the_root_does_not_stop_setup(machine, states):
    """A legacy unit the operator disabled needs no manual ``rm``: setup notes it and carries on."""
    legacy = machine.unit_dir / "khai-worker.service"
    legacy.write_text(f"WorkingDirectory={machine.root}\n")
    machine.system.units["khai-worker.service"] = states

    machine.install()

    assert machine.receipt.exists() and machine.system.active
    assert legacy.exists()
    assert f"ignoring {legacy}: it uses this root but is disabled and stopped" in machine.log.read_text()


def test_every_installer_failure_is_written_to_the_setup_log(machine, capsys):
    (machine.root / "user-data").write_text("keep")

    with failing_with(capsys, "unmanaged_target_directory"):
        machine.install()

    assert machine.log.read_text().rstrip().endswith("KHAI_SETUP_ERROR:unmanaged_target_directory")


def test_unmanaged_root_is_left_untouched(machine, capsys):
    stray = machine.root / "user-data"
    stray.write_text("keep")

    with failing_with(capsys, "unmanaged_target_directory"):
        machine.install()

    assert stray.read_text() == "keep"
    assert machine.system.calls == []
    assert not (machine.root / "state").exists()


def test_missing_entry_point_is_reported_before_settings_are_read(machine, monkeypatch, capsys):
    (machine.checkout / CHECKOUT_WORKERS / "bootstrap.py").unlink()
    monkeypatch.delenv("KHAI_HOST")

    with failing_with(capsys, "worker_entry_point_missing"):
        machine.install()

    assert machine.system.calls == []
    assert not (machine.root / "worker.json").exists()


def test_invalid_worker_identity_fails_before_anything_is_installed(machine, monkeypatch, capsys):
    monkeypatch.setenv("KHAI_WORKER_ID", "has space")

    with failing_with(capsys, "invalid_worker_settings"):
        machine.install()

    assert machine.system.calls == []
    assert not (machine.root / "worker.json").exists()


def test_the_log_says_which_setting_is_wrong(machine, monkeypatch, capsys):
    monkeypatch.setenv("KHAI_HOST_TLS", "maybe")

    with failing_with(capsys, "invalid_worker_settings"):
        machine.install()

    assert machine.system.calls == []
    assert "KHAI_SETUP_ERROR:invalid_worker_settings (KHAI_HOST_TLS must be" in machine.log.read_text()


def test_missing_docker_socket_fails_before_anything_is_installed(machine, monkeypatch, capsys):
    monkeypatch.setenv("KHAI_DOCKER_ENDPOINT", f"unix://{machine.base}/absent.sock")

    with failing_with(capsys, "docker_socket_missing"):
        machine.install()

    assert machine.system.calls == []


def test_a_retired_mount_root_setting_is_refused_before_anything_is_installed(machine, monkeypatch, capsys):
    monkeypatch.setenv("KHAI_ALLOWED_MOUNT_ROOTS", str(machine.checkout))

    with failing_with(capsys, "invalid_worker_settings"):
        machine.install()

    assert machine.system.calls == []


def test_missing_project_file_fails_before_the_service_is_inspected(machine, capsys):
    (machine.checkout / "pyproject.toml").unlink()

    with failing_with(capsys, "invalid_checkout_sources"):
        machine.install()

    assert machine.system.calls == []


@pytest.mark.parametrize("root", ["relative", "/", "/srv/../worker"])
def test_setup_rejects_an_unsafe_root(machine, capsys, root):
    with failing_with(capsys, "invalid_target_root"):
        machine.installer["setup"](root, PYTHON)


def test_setup_rejects_a_symlink_in_the_root_path(machine, capsys):
    link = machine.base / "link"
    link.symlink_to(machine.root)

    with failing_with(capsys, "unsafe_target_path"):
        machine.installer["setup"](str(link), PYTHON)

    assert machine.system.calls == []


@pytest.mark.parametrize("mode", [0o755, 0o775])
def test_setup_accepts_a_root_writable_by_its_group(machine, mode):
    machine.root.chmod(mode)

    machine.install()

    assert machine.system.active


@pytest.mark.parametrize("mode", [0o757, 0o777])
def test_setup_refuses_a_world_writable_root(machine, capsys, mode):
    machine.root.chmod(mode)

    with failing_with(capsys, "invalid_ownership_for_directory"):
        machine.install()

    assert machine.system.calls == []


def test_setup_creates_a_missing_root_and_parent_its_group_can_write(machine):
    root = machine.base / "shared" / "khai-worker"
    previous_umask = os.umask(0o002)
    try:
        machine.installer["setup"](str(root), PYTHON)
    finally:
        os.umask(previous_umask)

    assert stat.S_IMODE(root.parent.stat().st_mode) == 0o775
    assert stat.S_IMODE(root.stat().st_mode) == 0o2775
    assert machine.system.active


def test_setup_restores_the_shared_mode_of_a_private_root_it_owns(machine):
    machine.root.chmod(0o700)

    machine.install()

    assert stat.S_IMODE(machine.root.stat().st_mode) == 0o2775


@pytest.fixture
def another_account(monkeypatch):
    """Make every entry this test creates look owned by a different member of its group."""
    real_uid = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: real_uid + 1)


def test_a_directory_another_group_member_owns_is_shared_when_the_group_can_write(
    installer, tmp_path, another_account
):
    directory = tmp_path / "root"
    directory.mkdir()
    directory.chmod(0o2770)

    installer["shared_directory"](directory, 0o2775)

    assert stat.S_IMODE(directory.stat().st_mode) == 0o2770


@pytest.mark.parametrize("mode", [0o755, 0o2750])
def test_a_directory_another_member_owns_is_refused_when_the_group_cannot_write(
    installer, tmp_path, capsys, another_account, mode
):
    directory = tmp_path / "root"
    directory.mkdir()
    directory.chmod(mode)

    with failing_with(capsys, "invalid_ownership_for_directory"):
        installer["shared_directory"](directory, 0o2775)


def test_a_directory_in_a_group_this_account_lacks_is_refused(
    installer, tmp_path, capsys, monkeypatch, another_account
):
    directory = tmp_path / "root"
    directory.mkdir()
    directory.chmod(0o2770)
    other_gid = directory.stat().st_gid + 1
    monkeypatch.setattr(os, "getegid", lambda: other_gid)
    monkeypatch.setattr(os, "getgroups", lambda: [other_gid])

    with failing_with(capsys, "invalid_ownership_for_directory"):
        installer["shared_directory"](directory, 0o2775)


# ---- the shell launcher -------------------------------------------------------------------------

STUB_PROGRAMS = {
    "sudo": "exit 0",
    "id": 'case "$1" in -u) echo "$STUB_UID" ;; -G) echo "$STUB_GROUPS" ;; esac',
    "getent": 'case "$STUB_DOCKER_GROUP" in present) echo docker:x:999: ;; *) exit 2 ;; esac',
    "systemctl": '[ "$STUB_DOCKER_ACTIVE" = yes ]',
    "dpkg": 'echo "$STUB_ARCH"',
}
GOOD_MACHINE = {
    "STUB_UID": "1000",
    "STUB_GROUPS": "1000 999",
    "STUB_DOCKER_GROUP": "present",
    "STUB_DOCKER_ACTIVE": "yes",
    "STUB_ARCH": "amd64",
}


def run_launcher(checkout, environment):
    script = checkout / CHECKOUT_SCRIPTS / "setup_worker.sh"
    return subprocess.run(
        ["bash", str(script)],
        env={"PATH": os.environ["PATH"], **environment},
        capture_output=True,
        text=True,
        timeout=30,
        cwd=checkout,
        check=False,
    )


def test_launcher_is_valid_shell_syntax(checkout):
    script = checkout / CHECKOUT_SCRIPTS / "setup_worker.sh"

    assert subprocess.run(["bash", "-n", str(script)], capture_output=True).returncode == 0


@pytest.mark.parametrize(
    "target_root,code",
    [
        (None, "missing_khai_target_root"),
        ("", "missing_khai_target_root"),
        ("rel/root", "khai_target_root_must_be_absolute"),
    ],
)
def test_launcher_checks_the_target_root_before_touching_the_machine(
    checkout, tmp_path, target_root, code
):
    environment = {} if target_root is None else {"KHAI_TARGET_ROOT": target_root}
    home = tmp_path / "home"
    home.mkdir()

    outcome = run_launcher(checkout, {**environment, "HOME": str(home)})

    assert outcome.returncode == 1
    assert outcome.stderr == f"KHAI_SETUP_ERROR:{code}\n"
    assert list(home.iterdir()) == []


def supports_launcher_gates():
    """The launcher gates on Ubuntu 22.04/24.04 with systemd before the checks under test."""
    try:
        fields = dict(
            line.split("=", 1)
            for line in Path("/etc/os-release").read_text().splitlines()
            if "=" in line
        )
    except OSError:
        return False
    return (
        fields.get("ID") == "ubuntu"
        and fields.get("VERSION_ID", "").strip('"') in ("22.04", "24.04")
        and Path("/run/systemd/system").is_dir()
    )


@pytest.fixture
def stubbed_machine(tmp_path):
    """Put stub system programs ahead of the real ones so host state cannot leak into the gates."""
    if not supports_launcher_gates():
        pytest.skip("launcher gates need an Ubuntu 22.04/24.04 host running systemd")
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    for name, body in STUB_PROGRAMS.items():
        program = stubs / name
        program.write_text(f"#!/bin/sh\n{body}\n")
        program.chmod(0o755)
    return {"PATH": f"{stubs}:{os.environ['PATH']}", "KHAI_TARGET_ROOT": str(tmp_path / "root")}


@pytest.mark.parametrize(
    "override,code",
    [
        ({"STUB_UID": "0"}, "worker_must_use_nonroot_account"),
        ({"STUB_ARCH": "armhf"}, "unsupported_target_architecture"),
        ({"STUB_DOCKER_GROUP": "absent"}, "docker_group_missing"),
        ({"STUB_GROUPS": "1000"}, "docker_group_not_active_relogin_required"),
        ({"STUB_DOCKER_ACTIVE": "no"}, "docker_daemon_not_running"),
        ({}, "invalid_checkout_sources"),
    ],
    ids=[
        "root",
        "architecture",
        "no-docker-group",
        "group-not-active",
        "daemon-stopped",
        "no-project-file",
    ],
)
def test_launcher_gate_stops_with_its_reason_code(checkout, stubbed_machine, override, code):
    (checkout / "pyproject.toml").unlink()
    environment = {**GOOD_MACHINE, **stubbed_machine, **override}

    outcome = run_launcher(checkout, environment)

    assert outcome.returncode == 1
    assert outcome.stderr.endswith(f"KHAI_SETUP_ERROR:{code}\n")


def test_launcher_creates_a_root_parent_and_log_its_group_can_use(checkout, stubbed_machine, tmp_path):
    (checkout / "pyproject.toml").unlink()
    root = tmp_path / "parent" / "root"
    environment = {**GOOD_MACHINE, **stubbed_machine, "KHAI_TARGET_ROOT": str(root)}

    outcome = run_launcher(checkout, environment)

    assert outcome.stderr.endswith("KHAI_SETUP_ERROR:invalid_checkout_sources\n")
    assert stat.S_IMODE(root.parent.stat().st_mode) == 0o770
    assert stat.S_IMODE(root.stat().st_mode) == 0o2775
    assert stat.S_IMODE((root / "setup.log").stat().st_mode) == 0o660


def stub_python(directory, version):
    """Write an interpreter that reports ``version`` and lacks ``venv``.

    A version the launcher accepts therefore stops at the venv check, before the installer runs.
    """
    program = directory / "python"
    program.write_text(f'#!/bin/sh\ncase "$2" in *version_info*) echo {version} ;; *) exit 1 ;; esac\n')
    program.chmod(0o755)
    return program


@pytest.mark.parametrize(
    "version,code",
    [
        ("3.9", "unsupported_python_version"),
        ("3.10", "configured_python_venv_missing"),
        ("3.12", "configured_python_venv_missing"),
        ("3.13", "unsupported_python_version"),
    ],
)
def test_launcher_accepts_python_310_through_312(checkout, stubbed_machine, tmp_path, version, code):
    python = stub_python(tmp_path, version)
    environment = {**GOOD_MACHINE, **stubbed_machine, "KHAI_PYTHON": str(python)}

    outcome = run_launcher(checkout, environment)

    assert outcome.returncode == 1
    assert outcome.stderr.endswith(f"KHAI_SETUP_ERROR:{code}\n")


@pytest.mark.parametrize(
    "version,code",
    [("3.10", "unsupported_python_version"), ("3.11", "configured_python_venv_missing")],
)
@pytest.mark.parametrize("runtime", ["openshell", "openshell-gpu", "openshell-target"])
def test_openshell_launcher_requires_sdk_python_without_docker(
    checkout, stubbed_machine, tmp_path, version, code, runtime
):
    environment = {
        **GOOD_MACHINE,
        **stubbed_machine,
        "KHAI_PYTHON": str(stub_python(tmp_path, version)),
        "KHAI_WORKER_RUNTIME": runtime,
        "STUB_DOCKER_GROUP": "absent",
        "STUB_DOCKER_ACTIVE": "no",
    }
    outcome = run_launcher(checkout, environment)
    assert outcome.returncode == 1
    assert outcome.stderr.endswith(f"KHAI_SETUP_ERROR:{code}\n")


def test_launcher_writes_its_failure_and_the_interpreter_to_the_setup_log(
    checkout, stubbed_machine, tmp_path
):
    python = stub_python(tmp_path, "3.13")
    environment = {**GOOD_MACHINE, **stubbed_machine, "KHAI_PYTHON": str(python)}

    run_launcher(checkout, environment)

    log = (Path(stubbed_machine["KHAI_TARGET_ROOT"]) / "setup.log").read_text()
    assert f"setup started: KHAI_TARGET_ROOT={stubbed_machine['KHAI_TARGET_ROOT']}" in log
    assert (
        f"KHAI_SETUP_ERROR:unsupported_python_version ({python} is Python 3.13;"
        " Python 3.10 to 3.12 is supported; set KHAI_PYTHON to one)"
    ) in log


# ---- packaging and import hygiene ---------------------------------------------------------------


def test_package_data_ships_the_launcher_installer_and_unit_template():
    tomllib = pytest.importorskip("tomllib")
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    patterns = pyproject["tool"]["setuptools"]["package-data"]["khai.integrations"]

    shipped = {
        path.relative_to(PACKAGE_DIR).as_posix()
        for pattern in patterns
        for path in PACKAGE_DIR.glob(pattern)
    }

    assert {f"compute/scripts/{name}" for name in SHIPPED_SCRIPTS} <= shipped


def test_installer_imports_only_the_standard_library_at_module_level():
    tree = ast.parse((SCRIPTS_DIR / "setup_worker.py").read_text())

    imported = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module)

    assert imported
    assert all(name.split(".")[0] in sys.stdlib_module_names for name in imported), imported


def test_installer_reaches_framework_code_only_through_the_dependency_free_settings_module():
    tree = ast.parse((SCRIPTS_DIR / "setup_worker.py").read_text())

    deferred = [node for node in ast.walk(tree) if node not in tree.body]
    modules = {node.module for node in deferred if isinstance(node, ast.ImportFrom)}
    modules |= {alias.name for node in deferred if isinstance(node, ast.Import) for alias in node.names}

    # Both need the standard library only, as the next tests check.
    assert modules == {"khai.integrations.compute.workers.settings", "khai.core.worker_version"}


def test_settings_module_imports_nothing_outside_the_standard_library():
    """A single khai.core or third-party import here breaks every installation."""
    tree = ast.parse(Path(worker_settings.__file__).read_text())
    names = [node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    names += [
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    ]

    assert names
    assert all(name in sys.stdlib_module_names for name in names), sorted(set(names))


def test_the_version_of_the_worker_service_is_known_without_khai_dependencies():
    outcome = subprocess.run(
        [sys.executable, "-S", "-c", "from khai.core.worker_version import *; print(WORKER_SERVICE_VERSION)"],
        env={"PYTHONPATH": str(REPO_ROOT.parent), "PATH": os.environ.get("PATH", "")},
        capture_output=True,
        text=True,
    )
    assert (outcome.returncode, outcome.stdout) == (0, f"{WORKER_SERVICE_VERSION}\n"), outcome.stderr


def test_worker_defaults_compose_under_an_interpreter_without_khai_dependencies():
    """The installer composes worker.json before any environment exists.

    It runs under whatever interpreter the machine provides, which has neither khai.core nor its
    third-party dependencies, so the defaults must import with only the source tree on the path.
    """
    script = (
        "import json\n"
        "from khai.integrations.compute.workers.settings import worker_document\n"
        "print(json.dumps(worker_document({\n"
        "    'KHAI_TARGET_ROOT': '/opt/khai-worker',\n"
        "    'KHAI_HOST': '192.0.2.10',\n"
        "    'KHAI_HOST_PORT': '2333',\n"
        "}, hostname='gpu-node-7')))\n"
    )

    outcome = subprocess.run(
        # -S drops site-packages, reproducing a bare target interpreter.
        [sys.executable, "-S", "-c", script],
        env={"PYTHONPATH": str(REPO_ROOT.parent), "PATH": os.environ.get("PATH", "")},
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert outcome.returncode == 0, outcome.stderr
    document = json.loads(outcome.stdout)
    assert document["worker_id"] == document["target_id"] == "gpu-node-7"
    assert document["state_dir"] == "/opt/khai-worker/state"
    assert document["allowed_mount_roots"] == ["/opt/khai-worker/data"]
