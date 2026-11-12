# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whether an operation image speaks this host's contracts, before any Job is sent to it.

``check_image`` compares the image's container contract and CV contract major versions (from its
``khai-op describe`` document or its labels) with the host's (``HOST``); an image that does not say is
refused. The khai.core versions are reported, not compared. One ``CheckResult``
(``khai.core.cv.container``) with its remediation. The worker's own readiness (runtime, devices, the
operations the image can run there) is the image's ``khai-op check``.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import khai.core
from khai.core.cv.container import CONTRACT_VERSION as CONTAINER_CONTRACT
from khai.core.cv.container import CheckResult, Label
from khai.core.cv.schema import CONTRACT_VERSION as CV_CONTRACT

# An operation image's versions: its labels (``khai.core.cv.container.Label``), or
# ``capabilities.versions`` of its ``khai-op describe`` document.
DESCRIBED_CONTRACT, VERSIONS = "container_contract", "versions"
IMAGE_REMEDIATION = (
    "Use an operation image built from this host's khai.op and khai.core (rebuild or pull it): its "
    "container contract and CV contract major versions must equal the host's"
)


@dataclass(frozen=True)
class _Check:
    """One prerequisite: its name and how to fix it when it fails."""

    name: str
    remediation: str = ""

    def passed(self, detail: str) -> CheckResult:
        """The check passed, with ``detail``."""
        return CheckResult(name=self.name, ok=True, detail=detail or None, remediation=None)

    def failed(self, detail: str) -> CheckResult:
        """The check failed, with ``detail`` and the remediation."""
        return CheckResult(
            name=self.name, ok=False, detail=detail or None, remediation=self.remediation or None
        )


@dataclass(frozen=True)
class ImageVersions:
    """What an operation image implements: its container contract, its CV contract and its khai.core
    version.
    """

    container_contract: Any
    cv_contract: Any
    core_version: Any

    @classmethod
    def of(cls, image: Mapping[str, Any]) -> "ImageVersions":
        """From the image's ``khai-op describe`` document (``capabilities.versions``) or its labels."""
        if DESCRIBED_CONTRACT in image:
            versions = (image.get("capabilities") or {}).get(VERSIONS) or {}
            return cls(image[DESCRIBED_CONTRACT], versions.get("cv_contract"), versions.get("khai.core"))
        return cls(
            image.get(Label.CONTAINER_CONTRACT),
            image.get(Label.CV_CONTRACT),
            image.get(Label.CORE_VERSION),
        )

    def __str__(self) -> str:
        """The three versions on one line."""
        return (
            f"container contract {self.container_contract}, CV contract {self.cv_contract}, "
            f"khai.core {self.core_version}"
        )


HOST = ImageVersions(CONTAINER_CONTRACT, CV_CONTRACT, khai.core.__version__)  # what this host speaks


def _major(version: Any) -> int | None:
    """The major part of a version (``1``, ``"1"``, ``"1.2"``); None when there is none."""
    try:
        return int(str(version).split(".", maxsplit=1)[0])
    except ValueError:
        return None


def check_image(image: Mapping[str, Any]) -> CheckResult:
    """``image``: the operation image speaks this host's container contract and CV contract (equal
    major versions; an image that does not say is refused). The khai.core versions are reported, not
    compared: the contracts are.
    """
    found = ImageVersions.of(image)
    detail = f"image: {found}; host: {HOST}"
    compatible = all(
        _major(theirs) is not None and _major(theirs) == _major(ours)
        for theirs, ours in (
            (found.container_contract, HOST.container_contract),
            (found.cv_contract, HOST.cv_contract),
        )
    )
    check = _Check("image", IMAGE_REMEDIATION)
    return check.passed(detail) if compatible else check.failed(detail)
