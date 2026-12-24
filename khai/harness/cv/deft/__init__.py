# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEFT's fixed rules, which no agent and no workflow file can change.

* ``routing``   which failures go to mining and which to generation
* ``rows``      the rows of all rounds joined, for the training
* ``best``      which of two models is better, and whether one reaches the target
* ``steps``     the three as ``code`` steps of the workflow engine
"""
