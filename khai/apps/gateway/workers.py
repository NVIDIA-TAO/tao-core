# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What ``GET /v1/workers`` says of the GPU workers of the gateway."""

from collections.abc import Iterable
from typing import Any

from khai.core.contracts.worker_channels import GpuInfo, OutdatedWorker, WorkerRegistration

OK, OUTDATED = "ok", "outdated"


def worker_views(
    connected: Iterable[WorkerRegistration], outdated: Iterable[OutdatedWorker]
) -> list[dict[str, Any]]:
    """The connected workers, in the order they registered, and then those that the gateway cannot use for
    their version, each with what is wrong (``problem``) and what a person has to do (``advice``). ``version``
    is None for a worker from before there were versions. ``sandbox_error`` is why a connected worker cannot run
    the scripts of agents, None when it can."""
    return [
        *(
            {
                "worker_id": worker.worker_id,
                "gpus": _gpus(worker.gpus),
                "version": worker.service_version,
                "state": OK,
                "sandbox_error": worker.sandbox_error,
                **({"gpu_error": worker.gpu_error} if worker.gpu_error else {}),
            }
            for worker in connected
        ),
        *(
            {
                "worker_id": worker.worker_id,
                "gpus": _gpus(worker.gpus),
                "version": worker.service_version,
                "state": OUTDATED,
                "problem": worker.problem,
                "advice": worker.advice,
            }
            for worker in outdated
        ),
    ]


def _gpus(gpus: Iterable[GpuInfo]) -> list[dict[str, Any]]:
    return [
        {"index": gpu.index, "name": gpu.name, "memory_mib": gpu.memory_mib}
        for gpu in sorted(gpus, key=lambda gpu: gpu.index)
    ]


__all__ = ["OK", "OUTDATED", "worker_views"]
