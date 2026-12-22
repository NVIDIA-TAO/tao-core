# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact preimage and postimage of a reviewed file. None denotes an absent path."""

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class FileChange:
    path: str
    before: bytes | None
    after: bytes | None
    before_executable: bool
    after_executable: bool
