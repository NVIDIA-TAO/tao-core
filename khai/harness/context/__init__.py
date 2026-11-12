# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model context APIs, loaded lazily to keep policy and checkpoint imports independent."""

from importlib import import_module

_EXPORTS = {
    "ContextBuilder": "builder",
    "ContextInput": "builder",
    "next_window": "builder",
    "ContextEvidence": "packing",
    "TokenCounter": "packing",
    "EstimatedTokenCounter": "estimation",
    "PreparedContext": "retrieval",
    "RetrievalPorts": "retrieval",
    "CompactionPolicy": "summaries",
    "ContextSummary": "summaries",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(f"khai.harness.context.{_EXPORTS[name]}"), name)
    globals()[name] = value
    return value
