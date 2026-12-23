# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""khai.op: the CV operation package. Every operation on data or a model runs here, as one Job through ``khai-op``.

The package is the shared framework plus three stack plug-ins (``khai.stacks`` entry points, ``plugins.py``):
the model stack's packs, trainer, methods and built-in models, the data stack's dataset services, mining and
methods, and the deploy stack's compile methods. ``KHAI_STACK`` selects the active plug-ins.

- ``components``    the DEFT component bases (data, evaluator);
- ``jobs``          the Job machinery (invoke, binding, packs, tasks, operations);
- ``methods``       shared method bases (measure);
- ``tasks``         one package per task: the shared evaluation every model is scored with (the task's gap
                     analyzer is the data stack's);
- ``datasets``      the reading half of dataset snapshots: formats, indexing, materializing, rows/embeddings
                     (the data stack's services — probe, profile, snapshot, the checks);
- ``loader``        find, validate and load packs; shared binding source identity;
- ``plugins``       load and register the stack plug-ins (``registries()``: flows, services, components, analyzers,
                     decisions);
- ``decisions``     a gear's decisions in its image: ``Decision`` / ``DecisionCall`` and the ``decide`` flow.

Contracts, names and defaults are khai.core's (``khai.core.cv``; the pack contract is ``khai.core.cv.schema.packs``);
the host side is khai.harness (``khai.harness.cv``). ``loader`` and ``tasks`` need no PyTorch; the model stack
needs the image's model dependencies.
"""
from khai import __version__  # noqa: F401  (the khai distribution version)
