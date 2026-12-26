# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compute boundary method shapes; real execution is tested by provider implementations."""

import inspect

from khai.core.interfaces.compute import ComputePort


def test_compute_port_is_async_and_carries_explicit_project_and_job_identity():
    parameters = {
        "prepare_project": ("self", "spec"),
        "lookup_project": ("self", "key"),
        "get_project": ("self", "handle"),
        "close_project": ("self", "handle"),
        "cancel_project": ("self", "handle"),
        "submit": ("self", "spec"),
        "admission": ("self", "handle"),
        "lookup": ("self", "key", "submission_key"),
        "get": ("self", "handle"),
        "result": ("self", "handle"),
        "cancel": ("self", "handle"),
        "logs": ("self", "handle", "tail", "max_bytes"),
        "progress": ("self", "handle"),
    }
    for name, names in parameters.items():
        method = getattr(ComputePort, name)
        assert inspect.iscoroutinefunction(method)
        assert tuple(inspect.signature(method).parameters) == names
    signature = inspect.signature(ComputePort.logs)
    assert signature.parameters["tail"].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters["tail"].default == 100
    assert signature.parameters["max_bytes"].default == 65536
