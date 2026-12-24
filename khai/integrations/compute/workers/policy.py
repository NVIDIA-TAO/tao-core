# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit target-side authorization for generic container images and mounts."""

import shutil
import stat
import uuid
from dataclasses import dataclass, replace
from pathlib import Path

from khai.core.contracts.jobs import BindMount, ContainerSpec
from khai.core.errors import CapabilityError, ValidationError

SET_ASIDE_FOLDER = ".khai-deleted"  # in the data directory: folders on their way to deletion


def _valid_path(path: Path) -> bool:
    return (
        isinstance(path, Path)
        and path.is_absolute()
        and path != Path(path.anchor)
        and ".." not in path.parts
        and not str(path).startswith("//")
        and not any(ord(character) < 32 or ord(character) == 127 for character in str(path))
    )


@dataclass(frozen=True, kw_only=True)
class LaunchPolicy:
    """Configured target mount roots and Docker socket for container admission.

    Any image reference the host asks for is launched; this policy no longer
    carries an approved-image allowlist. khai.core still requires every
    reference to name a SHA-256 digest, so a tag is rejected before a request
    reaches the worker, but the repository it names is not constrained here.

    Construction performs no filesystem access, including when validating a
    remote deployment on the client. Call ``validate`` on the execution target
    before creating a container or admitting a Job. Roots are trusted target
    configuration, not values supplied by an agent or a container request.
    Empty roots permit containers without mounts only. This is admission
    validation, not protection against concurrent privileged host path changes.

    ``data_dir`` is the worker's data directory, where transfers save and read
    files. A container that asks for it with ``ContainerSpec.data_dir_mount``
    gets it mounted read-write at that path. One that names folders of it
    (``ContainerSpec.data_mounts``) gets only those, made first by ``make_folders``.
    It lies inside an approved root, so those mounts pass the same checks as every
    other.
    """

    allowed_mount_roots: tuple[Path, ...]
    docker_socket: Path
    data_dir: Path | None = None

    def __post_init__(self) -> None:
        if (
            type(self.allowed_mount_roots) is not tuple
            or any(not _valid_path(root) for root in self.allowed_mount_roots)
            or len(set(self.allowed_mount_roots)) != len(self.allowed_mount_roots)
            or not _valid_path(self.docker_socket)
        ):
            raise ValidationError("invalid_launch_policy", "Explicit mount policy is invalid")
        if self.data_dir is not None and (
            not _valid_path(self.data_dir)
            or not any(self.data_dir.is_relative_to(root) for root in self.allowed_mount_roots)
        ):
            raise ValidationError(
                "invalid_launch_policy", "The data directory must lie inside an approved mount root"
            )

    def mounted(self, container: ContainerSpec) -> ContainerSpec:
        """Return ``container`` as it is launched: its data directory request, or its folders of that
        directory, as bind mounts."""
        if container.data_dir_mount is None and not container.data_mounts:
            return container
        data_dir = self._data_dir()
        added = tuple(
            BindMount(source=str(data_dir / mount.folder), target=mount.target, read_only=mount.read_only)
            for mount in container.data_mounts
        )
        if container.data_dir_mount is not None:
            added = (BindMount(source=str(data_dir), target=container.data_dir_mount, read_only=False),)
        return replace(
            container, mounts=(*container.mounts, *added), data_dir_mount=None, data_mounts=()
        )

    def make_folders(self, container: ContainerSpec) -> None:
        """Create the folders of the data directory that ``container`` mounts, where they are missing. A
        folder that leads out of the data directory through a link is refused."""
        if not container.data_mounts:
            return
        data_dir = self._data_dir()
        try:
            root = data_dir.resolve(strict=True)
            for mount in container.data_mounts:
                folder = data_dir / mount.folder
                existing = folder
                while not existing.exists():
                    existing = existing.parent
                inside = existing.resolve(strict=True).is_relative_to(root)
                if inside:
                    folder.mkdir(parents=True, exist_ok=True)
                if not inside or not folder.resolve(strict=True).is_relative_to(root):
                    raise ValidationError(
                        "unsafe_mount_source", "A mounted folder leads out of the data directory"
                    )
        except (OSError, RuntimeError):
            raise ValidationError(
                "mount_source_unavailable", "Cannot create a folder in the worker's data directory"
            ) from None

    def set_aside(self, container: ContainerSpec) -> Path | None:
        """Move the folder that belonged to ``container`` alone (``ContainerSpec.data_scratch``) out of the
        way, once the container is gone: a rename, however many files it holds, so a later container that
        uses the name starts with an empty folder. Returns where it is now, for ``delete_set_aside``, or
        None when there is nothing to delete."""
        if container.data_scratch is None or self.data_dir is None:
            return None
        folder, aside = self.data_dir / container.data_scratch, self.data_dir / SET_ASIDE_FOLDER
        try:
            root = self.data_dir.resolve(strict=True)
            if folder.is_symlink() or not folder.resolve(strict=True).is_relative_to(root):
                return None
            aside.mkdir(exist_ok=True)
            return folder.rename(aside / uuid.uuid4().hex)
        except (OSError, RuntimeError):
            return None

    def delete_set_aside(self, folder: Path | None = None) -> None:
        """Delete ``folder``, or everything that is still set aside, as far as this account may: a
        container can leave files that belong to another user. Slow for many files."""
        try:
            folders = [folder] if folder else list((self._data_dir() / SET_ASIDE_FOLDER).iterdir())
        except (CapabilityError, OSError):
            return
        for one in folders:
            shutil.rmtree(one, ignore_errors=True)

    def _data_dir(self) -> Path:
        if self.data_dir is None:
            raise CapabilityError(
                "data_dir_not_configured", "This worker has no data directory to mount"
            )
        return self.data_dir

    def validate(self, container: ContainerSpec) -> None:
        """Reject unsupported Docker options, escaping mounts and socket exposure.

        The image reference is not checked here. Existing roots and sources
        resolve on the target. Only regular files and directories may be
        mounted; special files, socket sources and any ancestor exposing the
        configured Docker socket are rejected. The data directory mount is
        checked like the others. Public errors intentionally omit private host
        paths.
        """
        if not isinstance(container, ContainerSpec):
            raise ValidationError("invalid_container_request", "Expected a ContainerSpec")
        from khai.integrations.compute.workers.docker import docker_options

        container = self.mounted(container)
        docker_options(container)
        if not container.mounts:
            return
        roots, docker_socket = self._resolved_roots()
        for mount in container.mounts:
            _admitted_source(Path(mount.source), roots, docker_socket)

    def check_source(self, source: Path) -> Path:
        """``source`` resolved on the target, once it passes the checks ``validate`` applies to every
        mount source (same error codes); the host's mount check reads the folder it returns."""
        roots, docker_socket = self._resolved_roots()
        return _admitted_source(source, roots, docker_socket)

    def _resolved_roots(self) -> tuple[list[Path], Path]:
        """The approved roots and the Docker socket, resolved on the target."""
        roots = []
        try:
            for configured_root in self.allowed_mount_roots:
                root = configured_root.resolve(strict=True)
                if root == Path(root.anchor) or not root.is_dir():
                    raise ValidationError("invalid_mount_root", "Approved mount root is not a directory")
                roots.append(root)
            docker_socket = self.docker_socket.resolve(strict=False)
        except (OSError, RuntimeError):
            raise ValidationError(
                "mount_root_unavailable", "Cannot validate configured target mount roots"
            ) from None
        return roots, docker_socket


def _admitted_source(source: Path, roots: list[Path], docker_socket: Path) -> Path:
    """``source`` resolved, when it is a regular file or directory inside an approved root that
    exposes neither the filesystem root nor the Docker socket."""
    try:
        resolved = source.resolve(strict=True)
        mode = resolved.stat().st_mode
    except (OSError, RuntimeError):
        raise ValidationError(
            "mount_source_unavailable", "Cannot validate the target mount source"
        ) from None
    if (
        resolved == Path(resolved.anchor)
        or not (stat.S_ISREG(mode) or stat.S_ISDIR(mode))
        or docker_socket.is_relative_to(resolved)
    ):
        raise ValidationError("unsafe_mount_source", "Mount source exposes a protected target path")
    if not any(resolved.is_relative_to(root) for root in roots):
        raise ValidationError("mount_source_not_allowed", "Mount source is outside approved roots")
    return resolved
