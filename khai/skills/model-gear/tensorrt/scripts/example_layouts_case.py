# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The case file of example_layouts.cu, and a pattern for yours.

python3 check_plugin.py <library> --case example_layouts_case.py
"""

import numpy as np

NAME = "ExampleWeightedSum"
ATTRIBUTES = {"channels": 28, "scale": 0.5}  # an int becomes INT64, a float FLOAT32, as from ONNX
TOLERANCE = {"fp32": 1e-4, "fp16": 2e-2}  # absolute; FP16 has about 3 significant digits


def inputs():
    rng = np.random.default_rng(0)
    # sizes that are no multiple of 8 or of the block: they find most indexing errors
    return [
        rng.normal(0, 1, (2, 28, 61, 83)).astype(np.float32),
        rng.normal(0, 1, (2, 28, 1, 1)).astype(np.float32),
    ]


def reference(x, w, channels, scale):
    assert x.shape[1] == channels
    return (x * w * scale).sum(1, keepdims=True)
