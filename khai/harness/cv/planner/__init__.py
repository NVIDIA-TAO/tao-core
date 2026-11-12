# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CV planner: what the CV agent's loop asks before a teacher runs, answered from the CV context (the
site's bindings, the registries and the defaults). It runs no Job, holds no Job handle and never imports
the runner.

One module per loop port (``ModelCatalog``, ``InputDetermination``, ``ModelSelection``):

* ``model_catalog``        ``CvModelCatalog``: the site's bindings, catalog summaries, task metrics
* ``input_determination``  ``RequestInputDetermination``: a partial request completed, each filled
                           value listed
* ``model_selection``      ``TeacherSelection``: the first teacher and why a teacher or request cannot
                           start

and what they stand on:

* ``requests``             CV request validation (the TaskSpec payload)
* ``feasibility``          the bindings serving a request, and the task and teacher checks
* ``selection``            top-K: orientation rank, model families before variants
"""
