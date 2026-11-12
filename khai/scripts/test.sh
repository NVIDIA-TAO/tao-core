#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Every suite (pytest settings: [tool.pytest.ini_options] in pyproject.toml). Extra arguments go to pytest, for example
#   scripts/test.sh -m "not integration"     # the fast loop
# Install the package with every suite's dependencies first (make install).
set -e
cd "$(dirname "$0")/.."
exec "${KHAI_TEST_PYTHON:-python3}" -m pytest "$@"
