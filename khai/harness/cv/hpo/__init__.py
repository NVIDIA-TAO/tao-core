# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The search for better training settings (HPO). Fixed rules, which no agent and no workflow file can change.

* ``space``     which settings are searched, and between which values
* ``sampler``   the values of one trial, always the same ones for the same search
* ``propose``   the settings of the next trial as a ``code`` step of the workflow engine
"""
