# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""KHAI harness: agent runtime components and host-side CV orchestration.

The tool registry, dispatcher and tool loop, the session lifecycle, the KHAI agents, the chat
turn runner and plan runtime, and the CV domain: the khai.cv actions and the fine-tune loop they
enforce. Importing it starts no services and touches no GPUs.
"""

from khai import __version__  # noqa: F401  (the khai distribution version)
