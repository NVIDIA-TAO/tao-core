# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The workflow engine: it runs a compiled workflow file, step by step, on the registered workers and in the
gateway.

It knows no CV and no DEFT. What a step does is on its step card; the plan form, the Job builder, the fixed
rules of each gear and the CV part of the report are plugged in when KHAI starts. Nothing here imports
``khai.harness.cv``.
"""
