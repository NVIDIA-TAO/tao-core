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
import khai.core.cv.api as core_api
from khai.core.cv.container import CONTRACT_VERSION as CONTAINER_CONTRACT
from khai.core.cv.container import OP_API_MAJOR, CheckResult, Label
from khai.core.cv.schema import CONTRACT_VERSION as CV_CONTRACT
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ValidationError

# An operation image's versions: its labels (``khai.core.cv.container.Label``), or
# ``capabilities.versions`` of its ``khai-op describe`` document.
DESCRIBED_CONTRACT, VERSIONS = "container_contract", "versions"
IMAGE_REMEDIATION = (
    "Use an operation image built from this host's khai.op and khai.core (rebuild or pull it): its "
    "container contract and CV contract major versions must equal the host's"
)
PLUGIN_REMEDIATION = (
    "Use operation images built from this host's khai (rebuild or pull them — every image is "
    "rebuilt from this tree): each declaring plug-in's ``khai_api`` majors must equal the host's "
    "installed khai.op/khai.core API majors"
)


def _host_api() -> dict[str, int]:
    """``{"op": major, "core": major}`` of the host's installed khai APIs (what a plug-in declares)."""
    return {"op": OP_API_MAJOR, "core": core_api.API_VERSION[0]}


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
    if not compatible:
        return check.failed(detail)
    if DESCRIBED_CONTRACT not in image:
        return check.passed(detail)
    # a describe document also publishes each declaring plug-in's khai_api majors
    # (``capabilities.plugins``); an old document without them is refused like a mismatch.
    check = _Check("plugin_api", PLUGIN_REMEDIATION)
    wanted = _host_api()
    plugins = (image.get("capabilities") or {}).get("plugins") or {}
    if not plugins:
        return check.failed(f"{detail}; the describe document declares no capabilities.plugins "
                            f"khai_api (host wants {wanted})")
    bad = {
        name: (entry or {}).get("khai_api")
        for name, entry in plugins.items()
        if dict((entry or {}).get("khai_api") or {}) != wanted
    }
    if bad:
        return check.failed(f"{detail}; declared khai_api {bad} != host's {wanted}")
    return check.passed(f"{detail}; plug-in khai_api == host's {wanted}")


def refuse_incompatible(refused: list[tuple[str, CheckResult]]) -> None:
    """Report all incompatible images with the same diagnostic at fetch and cache load."""
    if refused:
        images = [
            {"image": key, "detail": check.detail, "remediation": check.remediation}
            for key, check in refused
        ]
        named = "; ".join(
            f"{entry['image']}: {entry['detail']} ({entry['remediation']})" for entry in images
        )
        codes = {name for name, check in refused for name in (check.name,)}
        code = (
            ErrorCode.API_MAJOR_MISMATCH
            if "plugin_api" in codes
            else ErrorCode.IMAGE_CONTRACT_MISMATCH
        )
        raise ValidationError(
            code.value,
            f"The describe document of {named} does not match this host's contracts",
            {"images": images},
        )
