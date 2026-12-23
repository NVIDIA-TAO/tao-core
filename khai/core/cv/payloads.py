# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``payload_type`` of every CV document that travels inside a record, defined once.

A record (khai.core's PlanSpec, ProjectSpec, RunRequest and RunResult; ``planning.TaskSpec``; a Job's
``container.JobRequest``) carries a domain document as ``payload_type`` + ``payload``; these are the CV
names. The request, definition, run spec and run result types are ``khai.cv.<SCHEMAS key>`` of their
published schema (``khai.core.cv.schema.SCHEMAS``); an operation's payload is a PackJob
(``pack-job.v1``) under the operation image's existing ``khai.cv.op.v1`` name.
"""

REQUEST_TYPE = "khai.cv.request.v1"  # TaskSpec: a CV request (schema.Request)
DEFINITION_TYPE = "khai.cv.experiment-definition.v1"  # TaskSpec: the v1 experiment definition (superseded)
PLAN_TYPE = "khai.cv.plan.v1"  # PlanSpec: one plan revision (schema.PlanRevision)
RUN_SPEC_TYPE = "khai.cv.run-spec.v1"  # ProjectSpec / RunRequest: one run spec (schema.RunSpec)
RUN_RESULT_TYPE = "khai.cv.run-result.v1"  # RunResult: the CV run result (schema.RunResult)
OPERATION_TYPE = "khai.cv.op.v1"  # container.JobRequest: one operation Job (schema.PackJob)

SERVICE_TYPE = "khai.cv.service-job.v1"

__all__ = [
    "SERVICE_TYPE",
    "DEFINITION_TYPE",
    "OPERATION_TYPE",
    "PLAN_TYPE",
    "REQUEST_TYPE",
    "RUN_RESULT_TYPE",
    "RUN_SPEC_TYPE",
]
