# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The synthetic method's params (``schema/methods/synthetic.py``) over their deployment defaults."""

import pytest

from khai.core.cv.defaults import load, method_params, with_methods
from khai.core.cv.schema.methods.synthetic import ZImageT2IV2
from khai.core.cv.vocab import Method, Module

PEOPLENET = {
    "source": "ngc://nvidia/tao/peoplenet:pruned_quantized_decrypted_v2.3.4",
    "file": "resnet34_peoplenet_int8.onnx",
}


def test_zimage_t2i_v2_detects_people_with_nvidias_peoplenet_from_ngc():
    params = method_params(Module.SYNTHETIC, Method.ZIMAGE_T2I_V2)
    ZImageT2IV2.check(params)
    assert params["detector"] == PEOPLENET


@pytest.mark.parametrize(
    "detector",
    [
        {"source": "ngc://nvidia/tao/peoplenet:v2", "file": "model.onnx"},  # a plan's own catalog source
        "/srv/models/ngc/nvidia/tao/peoplenet/v2/model.onnx",  # the file's path, as the host prepares it
        None,
    ],
)
def test_a_detector_is_a_catalog_source_or_the_file_the_host_prepared(detector):
    methods = {Module.SYNTHETIC: {"name": Method.ZIMAGE_T2I_V2, "params": {"detector": detector}}}
    assert with_methods(load(), methods)["methods"]["synthetic"]["zimage_t2i_v2"]["detector"] == detector


@pytest.mark.parametrize(
    "detector", [3, ["model.onnx"], {"source": "s3://bucket/model.onnx", "file": "m.onnx"}]
)
def test_a_detector_that_is_neither_is_refused(detector):
    with pytest.raises(ValueError):
        method_params(Module.SYNTHETIC, Method.ZIMAGE_T2I_V2, {"detector": detector})
