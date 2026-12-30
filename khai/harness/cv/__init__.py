# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Computer vision in khai.harness: everything about models and data that plans need on the gateway (see
``README.md``). The plan layer and the engine (``khai.harness.workflow``) know nothing of it.

* ``plan``        what the plan layer asks: requests, proposals, gears, results (``CvDomain``, ``CvPlans``)
* ``pipelines``   the same for work that a site has added itself
* ``planner``     which model a plan starts from, and with which inputs
* ``registries``  task, model and workflow registries built from the khai.core CV catalog, and the CV
                  catalog view over them
* ``deft``, ``hpo``, ``model``  the steps of the Data Gear, the search and the Model Gear that run in the
                  gateway
* ``report``      the report, the delivery and the search over past plans
* ``context``     ``CvContext``: the site's bindings, registries and defaults, injected

Contracts, names and values come from ``khai.core.cv``. Nothing here imports the khai.op operation
package (``khai.op``), numpy or torch: every operation on data or a model runs as a Job in a container.
"""
