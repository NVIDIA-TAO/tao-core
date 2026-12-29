# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``edit_graph`` method params: how a script changes the ONNX graphs of an export (shapes only; values: defaults.py
``methods.edit_graph``).
"""

from khai.core.cv.schema.common import Document, Positive
from khai.core.cv.vocab import Method


class Python(Document):
    """Running a Python script on every graph, in a process of its own. What the script does is in the script and
    the request's ``arguments``, not here.
    """

    timeout_s: Positive  # the script is stopped after this many seconds, for each graph


PARAMS = {Method.PYTHON: Python}
