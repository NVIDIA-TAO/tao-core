# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Target mount admission is explicit and independent of Docker.

Any image reference is launched: the approved-image allowlist was removed, and khai.core
still requires a digest, so there is no image check left in this policy.
"""

import os
import socket
import tempfile
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from khai.core.contracts.jobs import BindMount, ContainerSpec, DataMount
from khai.core.errors import CapabilityError, ValidationError
from khai.integrations.compute.workers.policy import LaunchPolicy

IMAGE = "registry.invalid/cv@sha256:" + "a" * 64


@pytest.fixture
def policy(tmp_path):
    directory = tmp_path.resolve() / "data"
    directory.mkdir()
    return LaunchPolicy(
        allowed_mount_roots=(directory,),
        docker_socket=tmp_path.resolve() / "engine" / "docker.sock",
    )


def container(*sources, image=IMAGE):
    return ContainerSpec(
        image=image,
        argv=("operation",),
        mounts=tuple(
            BindMount(source=str(source), target=f"/input/{index}")
            for index, source in enumerate(sources)
        ),
    )


def test_constructor_performs_no_target_filesystem_access(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Policy configuration must not inspect client filesystem paths")

    monkeypatch.setattr(Path, "resolve", forbidden)
    monkeypatch.setattr(Path, "stat", forbidden)
    policy = LaunchPolicy(
        allowed_mount_roots=(Path("/remote-only/data"),),
        docker_socket=Path("/remote-only/docker.sock"),
    )
    assert policy.allowed_mount_roots == (Path("/remote-only/data"),)
    with pytest.raises(FrozenInstanceError):
        policy.allowed_mount_roots = ()


@pytest.mark.parametrize(
    "change",
    [
        {"allowed_mount_roots": []},
        {"allowed_mount_roots": ("/data",)},
        {"allowed_mount_roots": (Path("/"),)},
        {"allowed_mount_roots": (Path("//data"),)},
        {"allowed_mount_roots": (Path("relative"),)},
        {"allowed_mount_roots": (Path("/data/../private"),)},
        {"allowed_mount_roots": (Path("/data\nprivate"),)},
        {"allowed_mount_roots": (Path("/data"), Path("/data"))},
        {"docker_socket": "/var/run/docker.sock"},
        {"docker_socket": Path("/")},
        {"docker_socket": Path("relative.sock")},
        {"docker_socket": Path("/private/../docker.sock")},
        {"data_dir": Path("relative")},
        {"data_dir": Path("/elsewhere")},
        {"data_dir": Path("/data/../private")},
    ],
)
def test_invalid_configurations_fail_safely(policy, change):
    with pytest.raises(ValidationError) as error:
        replace(policy, **change)
    assert error.value.code == "invalid_launch_policy"


def test_regular_files_directories_and_root_itself_are_permitted(policy):
    root = policy.allowed_mount_roots[0]
    file = root / "data.txt"
    file.write_text("test data")
    directory = root / "nested"
    directory.mkdir()
    policy.validate(container(root, file, directory))


@pytest.mark.parametrize(
    "image",
    [
        "registry.invalid/other@sha256:" + "a" * 64,
        "registry.invalid/cv@sha256:" + "b" * 64,
        "docker.io/library/ubuntu@sha256:" + "c" * 64,
    ],
)
def test_any_repository_is_launched_now_that_the_allowlist_is_gone(policy, image):
    """The worker runs whatever the host asks for, as long as khai.core's digest rule holds."""
    policy.validate(container(image=image))


def test_a_narrowed_mount_policy_refuses_a_source_the_previous_policy_allowed(policy, tmp_path):
    """Revoking a root must take effect for a container the earlier policy would have admitted."""
    source = policy.allowed_mount_roots[0] / "dataset"
    source.mkdir()
    policy.validate(container(source))
    narrowed = replace(policy, allowed_mount_roots=((tmp_path.resolve() / "elsewhere"),))
    (tmp_path.resolve() / "elsewhere").mkdir()
    with pytest.raises(ValidationError) as error:
        narrowed.validate(container(source))
    assert error.value.code == "mount_source_not_allowed"
    assert str(source) not in str(error.value)


def test_empty_roots_allow_only_containers_without_mounts(policy):
    no_mounts = replace(policy, allowed_mount_roots=())
    no_mounts.validate(container())
    with pytest.raises(ValidationError) as error:
        no_mounts.validate(container(policy.allowed_mount_roots[0]))
    assert error.value.code == "mount_source_not_allowed"


def test_sibling_prefix_does_not_count_as_inside_root(policy):
    outside = policy.allowed_mount_roots[0].with_name("data-private")
    outside.mkdir()
    with pytest.raises(ValidationError) as error:
        policy.validate(container(outside))
    assert error.value.code == "mount_source_not_allowed"
    assert str(outside) not in str(error.value)


def test_source_symlink_escape_is_rejected(policy):
    root = policy.allowed_mount_roots[0]
    outside = root.parent / "private"
    outside.mkdir()
    link = root / "link"
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValidationError) as error:
        policy.validate(container(link))
    assert error.value.code == "mount_source_not_allowed"


def test_symlink_inside_approved_root_can_resolve_to_approved_data(policy):
    root = policy.allowed_mount_roots[0]
    file = root / "data.txt"
    file.write_text("test data")
    link = root / "link"
    link.symlink_to(file)
    policy.validate(container(link))


def test_configured_root_alias_is_resolved_on_target(policy):
    root = policy.allowed_mount_roots[0]
    alias = root.parent / "data-alias"
    alias.symlink_to(root, target_is_directory=True)
    replace(policy, allowed_mount_roots=(alias,)).validate(container(alias))


def test_root_alias_to_host_root_is_not_allowed(policy):
    root = policy.allowed_mount_roots[0]
    alias = root.parent / "host-alias"
    alias.symlink_to("/", target_is_directory=True)
    with pytest.raises(ValidationError) as error:
        replace(policy, allowed_mount_roots=(alias,)).validate(container(root))
    assert error.value.code == "invalid_mount_root"


def test_missing_root_is_reported_without_private_path(policy):
    missing = policy.allowed_mount_roots[0] / "missing-root"
    with pytest.raises(ValidationError) as error:
        replace(policy, allowed_mount_roots=(missing,)).validate(container(missing.parent))
    assert error.value.code == "mount_root_unavailable"
    assert "missing-root" not in str(error.value)


def test_regular_file_cannot_be_configured_as_mount_root(policy):
    file = policy.allowed_mount_roots[0] / "root-file"
    file.write_text("test")
    with pytest.raises(ValidationError) as error:
        replace(policy, allowed_mount_roots=(file,)).validate(container(file))
    assert error.value.code == "invalid_mount_root"


@pytest.mark.parametrize("kind", ["missing", "broken_link", "symlink_loop"])
def test_unresolvable_source_fails_without_creating_it(policy, kind):
    path = policy.allowed_mount_roots[0] / "unavailable"
    if kind == "broken_link":
        path.symlink_to(path.with_name("missing"))
    elif kind == "symlink_loop":
        path.symlink_to(path)
    with pytest.raises(ValidationError) as error:
        policy.validate(container(path))
    assert error.value.code == "mount_source_unavailable"
    assert not path.exists()


@pytest.mark.parametrize("kind", ["direct", "ancestor", "alias"])
def test_configured_docker_socket_and_ancestors_are_never_exposed(policy, kind):
    root = policy.allowed_mount_roots[0]
    socket_path = root / "engine" / "docker.sock"
    socket_path.parent.mkdir()
    # A regular placeholder also must be rejected; safety does not depend on
    # the daemon currently listening or the path currently being a Unix socket.
    socket_path.touch()
    configured = replace(policy, docker_socket=socket_path)
    source = socket_path if kind == "direct" else root
    if kind == "alias":
        source = root / "socket-alias"
        source.symlink_to(socket_path)
    with pytest.raises(ValidationError) as error:
        configured.validate(container(source))
    assert error.value.code == "unsafe_mount_source"


def test_socket_endpoint_symlink_is_resolved_before_ancestor_check(policy):
    root = policy.allowed_mount_roots[0]
    endpoint = root.parent / "socket-link"
    actual = root / "docker.sock"
    actual.touch()
    endpoint.symlink_to(actual)
    with pytest.raises(ValidationError) as error:
        replace(policy, docker_socket=endpoint).validate(container(root))
    assert error.value.code == "unsafe_mount_source"


def test_any_unix_socket_source_is_rejected(policy):
    if not hasattr(socket, "AF_UNIX"):
        pytest.skip("Unix sockets are unavailable")
    # Keep the real socket pathname below the platform's Unix socket limit.
    with tempfile.TemporaryDirectory(prefix="khai-policy-", dir="/tmp") as temporary:
        root = Path(temporary).resolve()
        source = root / "service.sock"
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(str(source))
            with pytest.raises(ValidationError) as error:
                replace(policy, allowed_mount_roots=(root,)).validate(container(source))
        assert error.value.code == "unsafe_mount_source"


def test_fifo_source_is_rejected(policy):
    if not hasattr(os, "mkfifo"):
        pytest.skip("FIFOs are unavailable")
    source = policy.allowed_mount_roots[0] / "fifo"
    os.mkfifo(source)
    with pytest.raises(ValidationError) as error:
        policy.validate(container(source))
    assert error.value.code == "unsafe_mount_source"


def test_invalid_container_type_is_rejected(policy):
    with pytest.raises(ValidationError) as error:
        policy.validate({"image": IMAGE})
    assert error.value.code == "invalid_container_request"


def test_the_data_directory_is_mounted_read_write_where_the_container_asks(policy):
    data_dir = policy.allowed_mount_roots[0] / "work"
    data_dir.mkdir()
    configured = replace(policy, data_dir=data_dir)
    requested = replace(container(), data_dir_mount="/khai/data")

    launched = configured.mounted(requested)

    assert launched.mounts == (BindMount(source=str(data_dir), target="/khai/data", read_only=False),)
    assert launched.data_dir_mount is None
    assert configured.mounted(container()) == container()
    configured.validate(requested)


def test_a_worker_without_a_data_directory_cannot_mount_one(policy):
    with pytest.raises(CapabilityError) as caught:
        policy.validate(replace(container(), data_dir_mount="/khai/data"))
    assert caught.value.code == "data_dir_not_configured"


def test_the_data_directory_mount_passes_the_same_checks_as_others(policy, tmp_path):
    """A data directory that resolves outside the roots, or is missing, is refused at launch."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (policy.allowed_mount_roots[0] / "work").symlink_to(outside)
    requested = replace(container(), data_dir_mount="/khai/data")
    for data_dir, code in (
        ("work", "mount_source_not_allowed"),
        ("missing", "mount_source_unavailable"),
    ):
        configured = replace(policy, data_dir=policy.allowed_mount_roots[0] / data_dir)
        with pytest.raises(ValidationError) as caught:
            configured.validate(requested)
        assert caught.value.code == code


def test_a_container_that_names_folders_of_the_data_directory_gets_only_those(policy):
    data_dir = policy.allowed_mount_roots[0] / "work"
    data_dir.mkdir()
    configured = replace(policy, data_dir=data_dir)
    requested = replace(
        container(),
        data_mounts=(
            DataMount(folder="steps/a/inputs", target="/khai/data"),
            DataMount(folder="steps/a/outputs", target="/khai/jobs/a", read_only=False),
        ),
    )
    with pytest.raises(ValidationError) as missing:
        configured.validate(requested)
    assert missing.value.code == "mount_source_unavailable"
    configured.make_folders(requested)
    configured.make_folders(requested)  # a second time changes nothing
    configured.validate(requested)
    launched = configured.mounted(requested)
    assert launched.mounts == (
        BindMount(source=str(data_dir / "steps/a/inputs"), target="/khai/data", read_only=True),
        BindMount(source=str(data_dir / "steps/a/outputs"), target="/khai/jobs/a", read_only=False),
    )
    assert launched.data_mounts == ()


def test_a_named_folder_never_leads_out_of_the_data_directory(policy, tmp_path):
    data_dir = policy.allowed_mount_roots[0] / "work"
    data_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (data_dir / "steps").symlink_to(outside)
    configured = replace(policy, data_dir=data_dir)
    requested = replace(container(), data_mounts=(DataMount(folder="steps/a", target="/khai/data"),))
    with pytest.raises(ValidationError) as error:
        configured.make_folders(requested)
    assert error.value.code == "unsafe_mount_source"
    assert list(outside.iterdir()) == []


def test_a_worker_without_a_data_directory_has_no_folders_to_give(policy):
    requested = replace(container(), data_mounts=(DataMount(folder="steps/a", target="/khai/data"),))
    for step in (policy.make_folders, policy.validate):
        with pytest.raises(CapabilityError) as error:
            step(requested)
        assert error.value.code == "data_dir_not_configured"
    policy.make_folders(container())  # a container that names none needs none


def test_the_folder_of_one_container_is_moved_away_and_deleted(policy, tmp_path):
    data_dir = policy.allowed_mount_roots[0] / "work"
    (data_dir / "steps/a/job").mkdir(parents=True)
    (data_dir / "steps/a/job/output").write_text("made")
    (data_dir / "objects").mkdir()
    (data_dir / "objects/kept").write_text("for others")
    configured = replace(policy, data_dir=data_dir)
    owner = replace(container(), data_scratch="steps/a")
    aside = configured.set_aside(owner)
    assert not (data_dir / "steps/a").exists()
    assert (aside / "job/output").read_text() == "made"
    assert configured.set_aside(owner) is None  # nothing is left of it
    configured.delete_set_aside(aside)
    assert not aside.exists()
    # What a stopped service left behind goes too, and nothing else.
    (data_dir / "steps/a").mkdir()
    left = configured.set_aside(owner)
    configured.delete_set_aside()
    assert not left.exists()
    assert (data_dir / "objects/kept").read_text() == "for others"


def test_a_folder_outside_the_data_directory_is_never_moved_or_deleted(policy, tmp_path):
    data_dir = policy.allowed_mount_roots[0] / "work"
    data_dir.mkdir()
    outside = tmp_path / "outside"
    (outside / "a").mkdir(parents=True)
    (data_dir / "steps").symlink_to(outside)
    (data_dir / "link").symlink_to(outside)
    configured = replace(policy, data_dir=data_dir)
    for folder in ("steps/a", "link"):
        assert configured.set_aside(replace(container(), data_scratch=folder)) is None
    configured.delete_set_aside()
    assert (outside / "a").is_dir()
    assert policy.set_aside(replace(container(), data_scratch="steps/a")) is None  # no data directory
    policy.delete_set_aside()


def test_check_source_returns_the_folder_a_project_would_mount(policy):
    root = policy.allowed_mount_roots[0]
    folder = root / "jobs"
    folder.mkdir()
    alias = root / "jobs-alias"
    alias.symlink_to(folder)
    assert policy.check_source(folder) == folder
    assert policy.check_source(alias) == folder


@pytest.mark.parametrize(
    "kind, code",
    [
        ("outside", "mount_source_not_allowed"),
        ("missing", "mount_source_unavailable"),
        ("socket_ancestor", "unsafe_mount_source"),
    ],
)
def test_check_source_refuses_what_validate_refuses_with_the_same_code(policy, tmp_path, kind, code):
    root = policy.allowed_mount_roots[0]
    (tmp_path / "outside").mkdir()
    source = {"outside": tmp_path / "outside", "missing": root / "missing", "socket_ancestor": root}[kind]
    if kind == "socket_ancestor":
        policy = replace(policy, docker_socket=root / "docker.sock")
    for check in (lambda: policy.check_source(source), lambda: policy.validate(container(source))):
        with pytest.raises(ValidationError) as error:
            check()
        assert error.value.code == code
