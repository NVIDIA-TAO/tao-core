# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Interchangeable methods of a gear module (``vocab.Module``): how a request names one, how the worker
lists them, and every method's params.

Each method's params has a model here (``methods/<module>.py``, ``PARAMS = {method name: model}``).
Values live in ``defaults.py`` under ``methods.<module>``: the default method and its
parameters. Read them through ``khai.core.cv.defaults.method_params``. The host chooses
methods and resolves params into the Job (``khai.core.cv.resolved``); khai.op holds the method scripts.
Adding a method requires its params model here, defaults in defaults.py and its worker
implementation.
"""

from pydantic import Field

from khai.core.cv.schema.common import Document, Object, Text
from khai.core.cv.schema.methods import (
    augment,
    auto_labeling,
    build_plugin,
    distill,
    edit_graph,
    gap_analysis,
    measure,
    mining,
    nas,
    profile_engine,
    profile_kernels,
    quantize,
    run_engine,
    synthetic,
    verify,
)
from khai.core.cv.schema.methods import compile as compile_
from khai.core.cv.vocab import Hook, Module

PARAMS: dict[Module, dict[str, type[Document]]] = {
    Module.GAP_ANALYSIS: gap_analysis.PARAMS,
    Module.MINING: mining.PARAMS,
    Module.AUTO_LABELING: auto_labeling.PARAMS,
    Module.SYNTHETIC: synthetic.PARAMS,
    Module.NAS: nas.PARAMS,
    Module.DISTILL: distill.PARAMS,
    Module.QUANTIZE: quantize.PARAMS,
    Module.EDIT_GRAPH: edit_graph.PARAMS,
    Module.COMPILE: compile_.PARAMS,
    Module.MEASURE: measure.PARAMS,
    Module.RUN_ENGINE: run_engine.PARAMS,
    Module.BUILD_PLUGIN: build_plugin.PARAMS,
    Module.PROFILE_ENGINE: profile_engine.PARAMS,
    Module.PROFILE_KERNELS: profile_kernels.PARAMS,
    Module.AUGMENT: augment.PARAMS,
    Module.VERIFY: verify.PARAMS,
}


def params_model(module: Module | str, name: str) -> type[Document] | None:
    """The params model of method ``name`` of ``module`` (None for a method khai.core doesn't know)."""
    return PARAMS.get(Module(module), {}).get(name)


class MethodSpec(Document):
    """The requested method and params, overriding ``defaults.py`` defaults.

    Parameters are validated by their model in ``PARAMS``.
    """

    name: Text
    params: Object = Field(default_factory=dict)


class MethodInfo(Document):
    """One installed method, as the worker lists it (``khai.op.registry``)."""

    module: Module
    name: Text
    description: str = ""
    params_schema: Object = Field(default_factory=dict)  # this method's params model as JSON Schema
    # Model / task hooks it needs (e.g. ``embed_one``, ``export``)
    requires: list[Hook] = Field(default_factory=list)
    experimental: bool = False


__all__ = ["PARAMS", "MethodInfo", "MethodSpec", "params_model"]
