# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit target-side authorization for container images and mounts, and safe access to the files that an
operation shares with the worker."""

import os
import shutil
import stat
import uuid
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath

from khai.core.contracts.jobs import BindMount, ContainerSpec
from khai.core.errors import CapabilityError, ProviderError, ValidationError
from khai.integrations.compute.workers.settings import SettingsError, allowed_image, untagged

SET_ASIDE_FOLDER = ".khai-deleted"  # in the data directory: folders on their way to deletion
# How the worker opens a file that an operation can replace with anything: no link is followed, and a
# special file does not hold it up.
_SAFELY = os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
_SHARED_FILE_MODE = 0o644


def _valid_path(path: Path) -> bool:
    return (
        isinstance(path, Path)
        and path.is_absolute()
        and path != Path(path.anchor)
        and ".." not in path.parts
        and not str(path).startswith("//")
        and not any(ord(character) < 32 or ord(character) == 127 for character in str(path))
    )


def _valid_image(image: object) -> bool:
    try:
        return type(image) is str and allowed_image(image) == image
    except SettingsError:
        return False


@dataclass(frozen=True, kw_only=True)
class LaunchPolicy:
    """Configured images, target mount roots and Docker socket for container admission.

    ``allowed_images`` are the only images that this worker starts: a repository
    allows every image in it, an image with its digest only itself. Names are
    compared as they are written, so ``ubuntu`` and ``docker.io/library/ubuntu``
    are two entries. khai.core also requires each reference to name a SHA-256
    digest, so a tag is rejected before a request reaches the worker.

    Construction performs no filesystem access, including when validating a
    remote deployment on the client. Call ``validate`` on the execution target
    before creating a container or admitting a Job. Images and roots are trusted
    target configuration, not values supplied by an agent or a container request.
    An empty list of images permits none. Empty roots permit containers without mounts only. This is admission
    validation, not protection against concurrent privileged host path changes.

    ``data_dir`` is the worker's data directory, where transfers save and read
    files. A container that asks for it with ``ContainerSpec.data_dir_mount``
    gets it mounted read-write at that path. One that names folders of it
    (``ContainerSpec.data_mounts``) gets only those, made first by ``make_folders``.
    It lies inside an approved root, so those mounts pass the same checks as every
    other.
    """

    allowed_images: tuple[str, ...]
    allowed_mount_roots: tuple[Path, ...]
    docker_socket: Path
    data_dir: Path | None = None

    def __post_init__(self) -> None:
        if type(self.allowed_images) is not tuple or not all(map(_valid_image, self.allowed_images)):
            raise ValidationError(
                "invalid_launch_policy", "Allowed images must be repositories, or images with their digest"
            )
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

    def last_line(self, container: ContainerSpec, path: str, max_bytes: int) -> str | None:
        """The newest whole line of the file ``path`` that the operation in ``container`` writes; None while
        there is none, and for one that is longer than ``max_bytes``."""
        length = max_bytes + 2  # the line, its end and the end of the line before
        try:
            file = self._open(container, path, os.O_RDONLY)
            try:
                found = os.fstat(file)
                start = max(0, found.st_size - length)
                text = os.pread(file, length, start) if stat.S_ISREG(found.st_mode) else b""
            finally:
                os.close(file)
        except FileNotFoundError:
            return None
        except OSError:
            raise ProviderError("job_file_unavailable", "Cannot read a file of the operation") from None
        whole, ended, _ = text.rpartition(b"\n")
        _, before, line = whole.rpartition(b"\n")
        if not ended or (start and not before) or len(line) > max_bytes:
            return None
        return line.decode("utf-8", errors="replace").replace("\x00", "").strip() or None

    def create_file(self, container: ContainerSpec, path: str) -> None:
        """Create the empty file ``path`` that the operation in ``container`` looks for, unless something
        has this name already."""
        try:
            os.close(self._open(container, path, os.O_WRONLY | os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            return
        except OSError:
            raise ProviderError("job_file_unavailable", "Cannot create a file for the operation") from None

    def _open(self, container: ContainerSpec, path: str, flags: int) -> int:
        """Open ``path``, a file directly in a folder that ``container`` mounts to write to. The folder passes
        the checks of a mount source again."""
        file = PurePosixPath(path)
        source = next(
            mount.source
            for mount in self.mounted(container).mounts
            if PurePosixPath(mount.target) == file.parent
        )
        folder = os.open(self.check_source(Path(source)), os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            return os.open(file.name, flags | _SAFELY, _SHARED_FILE_MODE, dir_fd=folder)
        finally:
            os.close(folder)

    def _data_dir(self) -> Path:
        if self.data_dir is None:
            raise CapabilityError(
                "data_dir_not_configured", "This worker has no data directory to mount"
            )
        return self.data_dir

    def check_image(self, container: ContainerSpec) -> None:
        """Refuse a container whose image this worker may not start."""
        image = untagged(container.image)
        repository = image.partition("@")[0]
        if image not in self.allowed_images and repository not in self.allowed_images:
            raise ValidationError(
                "image_not_allowed",
                f"This worker may not start images of {repository}. If they can be trusted, set the worker up"
                f" again with {repository} in KHAI_ALLOWED_IMAGES",
            )

    def validate(self, container: ContainerSpec) -> None:
        """Reject images that are not listed, unsupported Docker options, escaping mounts and socket exposure.

        Existing roots and sources resolve on the target. Only regular files and directories may be
        mounted; special files, socket sources and any ancestor exposing the
        configured Docker socket are rejected. The data directory mount is
        checked like the others. Public errors intentionally omit private host
        paths.
        """
        if not isinstance(container, ContainerSpec):
            raise ValidationError("invalid_container_request", "Expected a ContainerSpec")
        self.check_image(container)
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
