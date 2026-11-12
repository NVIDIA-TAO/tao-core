# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-side CV in khai.harness: what the CV agent's loop calls to plan and run each teacher (see
``README.md``).

* ``planner``     before a teacher runs, no Jobs: the loop's ``ModelCatalog``, ``InputDetermination``
                  and ``ModelSelection`` (``model_catalog``, ``input_determination``,
                  ``model_selection``)
* ``runner``      one gear session (one gear's run of one teacher): staging, workflows, steps, decisions
                  per gear, the engine, and every operation on data or a model as a Job
* ``registries``  task, model and workflow registries built from the khai.core CV catalog, and the CV
                  catalog view over them
* ``context``     ``CvContext``: the site's bindings, registries and defaults, injected; no Job handle
* the loop's CV parts: ``task`` (TaskSpec), ``gears`` and ``targets`` (PlanSpec revisions),
                  ``catalog``, ``defaults``, ``recipes`` (gear stages), ``extract`` (values from a gear
                  result), ``ports``

Contracts, names and values come from ``khai.core.cv``. Nothing here imports the khai.cv operation
package (``khai.cv``), numpy or torch: every operation runs as a Job in the khai.cv operation container.
"""
