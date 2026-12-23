# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The payload of a registered, model-free service or decision.

The surrounding JobRequest owns verified inputs, output namespace, cancellation and identity.
The v1 pack adapter preserves the payload used to compute existing submission keys.
"""

from collections.abc import Mapping
from typing import Any, Literal

from khai.core.cv.document import Document
from khai.core.cv.schema.common import Object, Text
from khai.core.cv.schema.packs import CONTRACT_VERSION


class ServiceJob(Document):
    schema_version: Literal[1]
    operation: Text
    options: Object


def service_job(operation: str, options: Mapping[str, Any]) -> dict[str, Any]:
    return dict(ServiceJob.check({"schema_version": 1, "operation": operation, "options": dict(options)}))


def pack_payload(job: Mapping[str, Any]) -> dict[str, Any]:
    """Encode a service Job for a legacy worker, preserving the original submission identity."""
    ServiceJob.check(job)
    return {
        "contract_version": CONTRACT_VERSION,
        "operation": job["operation"],
        "model": "",
        "pack": "",
        "checkpoint": "",
        "config": {},
        "output": ".",
        "options": job["options"],
    }
