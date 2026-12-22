# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Limits shared by the target transport, storage and worker."""

import hashlib
import re

# Only the legacy inventory reserves these three routes.
TARGETS = ("host_cpu", "host_gpu", "edge_gpu")
TARGET_PAGE_SIZE = 8
MAX_FILES = 16
MAX_FILE_BYTES = 4 * 1024**3
MAX_BATCH_BYTES = 8 * 1024**3
MAX_ARGUMENT_BYTES = 200_000
DEFAULT_TIMEOUT = 300
MAX_TIMEOUT = 600
WIRE_SCHEMA = "khai.target.v1"
GPU_WIRE_SCHEMA = "khai.target.v2"


def valid_target_name(value: object) -> bool:
    """Check an inventory name, including the IDs bound by an OpenShell target worker."""
    return isinstance(value, str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", value) is not None


def gpu_resource_id(host: str, device: int) -> str:
    """All profiles and accounts addressing one host GPU share a reservation."""
    hostname = host.rsplit("@", 1)[-1].rstrip(".").lower()
    return hashlib.sha256(f"{hostname}/{device}".encode("ascii")).hexdigest()


def gpu_uuid_resource_id(uuid: str) -> str:
    """Keep a physical GPU reserved across registered-worker aliases and index changes."""
    if not isinstance(uuid, str) or not re.fullmatch(
        r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid
    ):
        raise ValueError("Invalid physical GPU UUID")
    return hashlib.sha256(("openshell/" + uuid.lower()).encode("ascii")).hexdigest()


def valid_path(value: object) -> bool:
    """Accept only unambiguous, portable relative artifact names."""
    return (
        isinstance(value, str) and 0 < len(value) <= 512
        and all(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.+-]{0,254}", part)
                for part in value.split("/"))
    )


def valid_gpu_identity(value: object) -> bool:
    """Check the exact fields pinned at review and checked again in the target container."""
    if not isinstance(value, dict) or set(value) != {"gpu", "compute_capability", "gpu_uuid"}:
        return False
    name, capability, uuid = value["gpu"], value["compute_capability"], value["gpu_uuid"]
    return (
        isinstance(name, str) and 0 < len(name) <= 128 and bool(name.strip()) and name.isprintable()
        and isinstance(capability, str) and re.fullmatch(r"[0-9]{1,3}\.[0-9]{1,3}", capability) is not None
        and (uuid is None or (isinstance(uuid, str) and re.fullmatch("[0-9a-f]{32}", uuid) is not None))
    )
