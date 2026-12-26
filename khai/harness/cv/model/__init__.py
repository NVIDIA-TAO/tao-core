# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The small copies of a model (the Model Gear). Fixed rules, which no agent and no workflow file can change.

* ``ladder``        which copy is made next, and which one is taken, as ``code`` steps of the workflow engine
* ``calibration``   what a workflow file has to connect for an INT8 copy
"""
