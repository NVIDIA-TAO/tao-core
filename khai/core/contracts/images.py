# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Names of container images, and what a worker says of an image that it pulls.

An image can be named by its tag (``ghcr.io/nvidia-tao/tao-pytorch:v1.0``) or by its digest
(``ghcr.io/nvidia-tao/tao-pytorch@sha256:...``). A tag can be another image tomorrow, so a worker answers with
the digest that it stands for now, and a container always starts from that (``ContainerSpec.image``).
"""

import re
from dataclasses import dataclass
from enum import Enum

from khai.core.contracts._wire import WireRecord
from khai.core.errors import ValidationError

MAX_IMAGE_CHARS = 512
MAX_IMAGE_ERROR_CHARS = 2048
_IMAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]*(@sha256:[0-9a-f]{64})?")
_PINNED = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]*@sha256:[0-9a-f]{64}")


def is_image(text: object) -> bool:
    """Whether ``text`` can name an image: a repository, with a tag, a digest or neither (then ``latest``)."""
    return type(text) is str and len(text) <= MAX_IMAGE_CHARS and _IMAGE.fullmatch(text) is not None


def is_pinned(text: object) -> bool:
    """Whether ``text`` names an image by its digest, so that it is always the same one."""
    return is_image(text) and _PINNED.fullmatch(text) is not None


def untagged(image: str) -> str:
    """``image`` without its tag: in front of a digest a tag says nothing about what is in the image."""
    name, at, digest = image.partition("@")
    repository, colon, tag = name.rpartition(":")  # a colon before the last "/" belongs to a port
    return (repository if colon and "/" not in tag else name) + at + digest


class PullState(str, Enum):
    """How far a worker is with an image."""

    PULLING = "pulling"
    READY = "ready"
    FAILED = "failed"


@dataclass(frozen=True, kw_only=True)
class ImageState(WireRecord):
    """What a worker says of an image that the host has asked it to pull.

    ``image``: as the host named it. ``pinned``: the same image by its digest, once the worker has it.
    ``error``: why it cannot get it, as an error code and words."""

    image: str
    state: PullState
    pinned: str | None = None
    error: str | None = None

    def _validate(self) -> None:
        if not is_image(self.image):
            raise ValidationError("invalid_container_image", "This is no name of a container image")
        if (self.pinned is not None) != (self.state is PullState.READY) or (
            self.pinned is not None and not is_pinned(self.pinned)
        ):
            raise ValidationError("invalid_image_state", "Exactly an image that is ready has its digest")
        if (self.error is not None) != (self.state is PullState.FAILED) or (
            self.error is not None
            and (not self.error.strip() or len(self.error) > MAX_IMAGE_ERROR_CHARS or "\x00" in self.error)
        ):
            raise ValidationError("invalid_image_state", "Exactly a pull that failed says why")


__all__ = [
    "MAX_IMAGE_CHARS",
    "MAX_IMAGE_ERROR_CHARS",
    "ImageState",
    "PullState",
    "is_image",
    "is_pinned",
    "untagged",
]
