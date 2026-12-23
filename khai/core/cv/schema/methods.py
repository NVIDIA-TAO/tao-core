# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How a request names an interchangeable method of a module (a name the described images
declare, text) and how the worker lists the installed ones.

A method's params contract is declared beside its implementation in the stack plug-in that runs it
(``Method.params_model`` and ``Method.defaults`` in ``khai.op.registry``); ``describe()`` reports
each under ``capabilities.methods`` and the host validates a Job's ``options.methods`` against it
(``khai.harness.cv.offers``). ``MethodSpec.params`` are validated by that contract, not here.
"""

from pydantic import Field

from khai.core.cv.schema.common import Document, Object, Text
from khai.core.cv.vocab import Hook


class MethodSpec(Document):
    """The requested method and params, overriding the deployment's ``defaults.py`` values.

    Parameters are validated by the method's declared contract (``capabilities.methods``).
    """

    name: Text
    params: Object = Field(default_factory=dict)


class MethodInfo(Document):
    """One installed method, as the worker lists it (``khai.op.registry``)."""

    module: Text  # the name the base class of its module's methods declares
    name: Text
    description: str = ""
    params_schema: Object = Field(default_factory=dict)  # this method's params model as JSON Schema
    # Model / task hooks it needs (e.g. ``embed_one``, ``export``)
    requires: list[Hook] = Field(default_factory=list)
    experimental: bool = False
    built: bool = True  # false: a registered skeleton, its run fails ``not_implemented``


__all__ = ["MethodInfo", "MethodSpec"]
