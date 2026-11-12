# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared CV contracts, vocabulary and configuration data that both the host (khai.harness) and the GPU worker
(khai.cv) read, defined once so neither imports the other. Catalog metadata and runtime configuration
have separate owners.

- ``schema/``: every CV document (request, workflow, plan revision / run spec, step graph, events, reports,
  decisions, pack and job formats, component contracts) as pydantic models; the JSON Schema is generated.
- ``vocab.py``: every closed set of names (roles, slots, statuses, stop reasons, event types, operations,
  component kinds and ids, ...) as enums.
- ``kpi.py``: the metric and KPI convention (objectives, guards, met / better).
- ``catalog/``: model-selection metadata and task profiles as YAML; consumers own loading.
- ``workflows/``: predefined gear workflows, step definitions and shared contract validation.
- ``config/``: ``common/`` shared defaults, ``models/`` sections and YAML recipes, ``tasks/`` placeholder.
- ``defaults.py``: shared deployment defaults for host and worker callers.
- ``payloads.py``: the ``payload_type`` of every CV document a generic khai.core record carries.
- ``container.py``: the operation container contract (Job layout, exit codes, image labels) and the Job
  execution port.
- ``planning.py``, ``runs.py``: the planning envelopes and the runner's workspace layout.
- ``resolved.py``: the decision values a Job carries, resolved once from the defaults.
- ``validation.py``: canonical JSON, digests, checksums, atomic writes and JSON Schema export.

Pydantic stays inside this package; the generic khai.core modules never import it. Every CV contract lives
here, including those only khai.harness parts exchange (planning envelopes, the runner's workspace layout, the
catalog query, the gear sessions); CV planning, the DEFT loop and scientific policies are implemented in
khai.harness, and GPU operations in khai.cv. JSON Schema files for non-Python readers: ``python -m
khai.core.cv schemas --out DIR`` (generated; nothing is committed). Decisions: ``README.md``.
"""
