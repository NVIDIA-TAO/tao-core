# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which images and mounts a worker starts is explicit and independent of Docker."""

import os
import socket
import tempfile
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from khai.core.contracts.jobs import BindMount, ContainerSpec, DataMount
from khai.core.errors import CapabilityError, ProviderError, ValidationError
from khai.integrations.compute.workers.policy import LaunchPolicy

IMAGE = "registry.invalid/cv@sha256:" + "a" * 64


@pytest.fixture
def policy(tmp_path):
    directory = tmp_path.resolve() / "data"
    directory.mkdir()
    return LaunchPolicy(
        allowed_images=("registry.invalid/cv",),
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
        allowed_images=("registry.invalid/cv",),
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
        {"allowed_images": ["registry.invalid/cv"]},
        {"allowed_images": "registry.invalid/cv"},
        {"allowed_images": ("registry.invalid/cv:latest",)},  # a tag can be another image tomorrow
        {"allowed_images": ("registry.invalid/cv:1@sha256:" + "a" * 64,)},
        {"allowed_images": ("registry.invalid/*",)},
        {"allowed_images": (" registry.invalid/cv",)},
        {"allowed_images": ("",)},
        {"allowed_images": (None,)},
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


A, B = ("@sha256:" + digit * 64 for digit in "ab")


@pytest.mark.parametrize(
    "allowed, image",
    [
        ("registry.invalid/cv", "registry.invalid/cv" + A),
        ("registry.invalid/cv", "registry.invalid/cv" + B),
        ("registry.invalid/cv", "registry.invalid/cv:2.1" + B),
        ("registry.invalid:5000/cv", "registry.invalid:5000/cv" + A),
        ("registry.invalid:5000/cv", "registry.invalid:5000/cv:2.1" + A),
        ("registry.invalid/cv" + A, "registry.invalid/cv" + A),
        ("registry.invalid/cv" + A, "registry.invalid/cv:2.1" + A),
    ],
)
def test_an_image_starts_when_its_repository_or_its_digest_is_listed(policy, allowed, image):
    replace(policy, allowed_images=("registry.invalid/first", allowed)).validate(container(image=image))


@pytest.mark.parametrize(
    "allowed, image",
    [
        ("registry.invalid/cv", "registry.invalid/other" + A),
        ("registry.invalid/cv", "registry.invalid/cv-other" + A),
        ("registry.invalid/cv", "registry.invalid/cv/other" + A),
        ("registry.invalid/cv", "registry.invalid/team/cv" + A),
        ("registry.invalid/cv", "other.invalid/cv" + A),
        ("registry.invalid/cv", "registry.invalid:5000/cv" + A),
        ("registry.invalid/cv", "cv" + A),
        ("ubuntu", "docker.io/library/ubuntu" + A),  # names are compared as they are written
        ("registry.invalid/cv" + A, "registry.invalid/cv" + B),
        ("registry.invalid/cv" + A, "registry.invalid/other" + A),
    ],
)
def test_an_image_that_is_not_listed_is_refused(policy, allowed, image):
    narrow = replace(policy, allowed_images=(allowed,))
    with pytest.raises(ValidationError) as error:
        narrow.validate(container(image=image))
    assert error.value.code == "image_not_allowed"
    repository = image.partition("@")[0]
    assert f"set the worker up again with {repository} in KHAI_ALLOWED_IMAGES" in error.value.info.message


def test_an_empty_list_allows_no_image(policy):
    with pytest.raises(ValidationError) as error:
        replace(policy, allowed_images=()).validate(container())
    assert error.value.code == "image_not_allowed"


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


WORK = "/khai/jobs/one"


@pytest.fixture
def folder(policy):
    """The folder on the worker that the operation of ``operation(folder)`` writes to."""
    folder = policy.allowed_mount_roots[0] / "one"
    folder.mkdir()
    return folder


def operation(folder):
    return replace(container(), mounts=(BindMount(source=str(folder), target=WORK, read_only=False),))


@pytest.mark.parametrize(
    "text, line",
    [
        (b"", None),
        (b"one", None),  # still being written
        (b"one\n", "one"),
        (b"one\ntwo\n", "two"),
        (b"one\ntwo\nthr", "two"),
        (b"one\n \n", None),
        (b"1234567890\n", "1234567890"),
        (b"12345678901\n", None),  # longer than 10 bytes
        (b"one\n1234567890\n", "1234567890"),
        (b"one\n12345678901\n", None),
        (b"one\n12345678901\n2", None),
        (b"a\x00b\xff\n", "ab\ufffd"),
    ],
)
def test_the_newest_whole_line_of_an_operations_file(policy, folder, text, line):
    (folder / "progress").write_bytes(text)
    assert policy.last_line(operation(folder), f"{WORK}/progress", 10) == line


def test_a_file_that_is_not_there_yet_has_no_line(policy, folder):
    assert policy.last_line(operation(folder), f"{WORK}/progress", 10) is None


def test_a_file_for_an_operation_is_empty_and_made_once(policy, folder):
    for _ in range(2):
        policy.create_file(operation(folder), f"{WORK}/cancel")
        assert (folder / "cancel").read_bytes() == b""
    (folder / "taken").write_text("by the operation")
    policy.create_file(operation(folder), f"{WORK}/taken")
    assert (folder / "taken").read_text() == "by the operation"


@pytest.mark.parametrize("name", ["link", "loose", "folder", "fifo"])
def test_what_an_operation_puts_in_the_place_of_its_files_leads_nowhere(policy, folder, tmp_path, name):
    """An operation can replace its files with anything: the worker follows no link, waits for no pipe and
    keeps no handle open."""
    outside = tmp_path / "outside"
    outside.write_text("private\n")
    (folder / "link").symlink_to(outside)
    (folder / "loose").symlink_to(tmp_path / "missing")
    (folder / "folder").mkdir()
    os.mkfifo(folder / "fifo")
    handles = len(os.listdir("/proc/self/fd"))
    for _ in range(3):
        if name in ("link", "loose"):
            with pytest.raises(ProviderError) as error:
                policy.last_line(operation(folder), f"{WORK}/{name}", 100)
            assert error.value.code == "job_file_unavailable"
        else:
            assert policy.last_line(operation(folder), f"{WORK}/{name}", 100) is None
        policy.create_file(operation(folder), f"{WORK}/{name}")
    assert len(os.listdir("/proc/self/fd")) == handles
    assert not (tmp_path / "missing").exists()
    assert outside.read_text() == "private\n"


def test_the_folder_of_an_operations_files_is_checked_again(policy, folder, tmp_path):
    """The folder was allowed when the container was made; now its name leads out of the roots."""
    requested = operation(folder)
    policy.validate(requested)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "progress").write_text("private\n")
    folder.rmdir()
    folder.symlink_to(outside)
    for access in (
        lambda: policy.last_line(requested, f"{WORK}/progress", 100),
        lambda: policy.create_file(requested, f"{WORK}/cancel"),
    ):
        with pytest.raises(ValidationError) as error:
            access()
        assert error.value.code == "mount_source_not_allowed"
    assert [one.name for one in outside.iterdir()] == ["progress"]


def test_a_file_that_the_worker_cannot_make_is_an_error(policy, folder):
    if os.geteuid() == 0:
        pytest.skip("root may write everywhere")
    folder.chmod(0o500)
    try:
        with pytest.raises(ProviderError) as error:
            policy.create_file(operation(folder), f"{WORK}/cancel")
    finally:
        folder.chmod(0o700)
    assert error.value.code == "job_file_unavailable"


def test_an_operations_files_in_a_folder_of_the_data_directory(policy):
    data_dir = policy.allowed_mount_roots[0] / "work"
    data_dir.mkdir()
    configured = replace(policy, data_dir=data_dir)
    folder = DataMount(folder="steps/a/job", target=WORK, read_only=False)
    requested = replace(container(), data_mounts=(folder,))
    configured.make_folders(requested)
    (data_dir / "steps/a/job/progress").write_text("one\n")
    assert configured.last_line(requested, f"{WORK}/progress", 100) == "one"
    configured.create_file(requested, f"{WORK}/cancel")
    assert (data_dir / "steps/a/job/cancel").is_file()
