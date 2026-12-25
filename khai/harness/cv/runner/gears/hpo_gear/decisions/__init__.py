# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""HPO-gear decisions: the deterministic trial proposer (``khai.harness.cv.hpo.sampler`` draws;
``propose`` is the component).
"""

from khai.harness.cv.runner.gears.hpo_gear.decisions.propose import propose

__all__ = ["propose"]
