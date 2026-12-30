# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Errors the harness raises. Which one is raised decides whether a trial counts against KHAI."""


class ConfigError(Exception):
    """A task or run file is wrong. Nothing was run."""


class InfraError(Exception):
    """A machine, network or provider failure. The trial is ``infra_invalid``: re-run, not a KHAI failure."""


class GraderError(Exception):
    """The harness could not score the checkpoint. The trial has no grade; it is not a KHAI failure."""
