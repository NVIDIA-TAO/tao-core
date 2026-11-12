# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Markers of the CV planner and runner suites."""


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: runs real khai-op Jobs (seconds, not milliseconds)")
    config.addinivalue_line("markers", "gpu: needs a CUDA GPU in the KHAI_OP environment")
