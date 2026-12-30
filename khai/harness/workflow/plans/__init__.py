# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plans: from a proposal that the user approves to a delivered result.

A plan has one gear or several. Each one is a workflow run of the engine, and the plan supervisor writes its
file when it is due. This package keeps the plans, enforces what was approved and wakes the supervisor. It
knows no field of work: what a plan holds, which gear may run next and what is delivered are the business of a
``PlanDomain`` (``domain.py``).
"""
