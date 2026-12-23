# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The report the runner produces of a finished run: ``RunResult``, the CV payload of khai.core
RunResult (best checkpoint, baseline vs best, kpi_status, the run's outcome). A gear's own reports
(the data gear's gap report) are described in its repository.
"""

from typing import Literal, Optional, Union

from pydantic import Field, model_validator

from khai.core.cv.schema.common import Metrics, Object, OpenDocument, Ref, Text
from khai.core.cv.vocab import Branch, KpiStatus, RunResultStatus, StopReason

Reason = Union[StopReason, Literal[""]]


class RunResult(OpenDocument):
    """A finished run (the CV payload of the run's ``result.json``, written by the host runner). ``outcome``
    is the KPI & Config checker's last branch, which becomes the run's outcome (``vocab.Branch``: what is
    still unmet, or ``stop``); a succeeded run, and only one, has it. ``verdict`` is that checker's last
    verdict as it gave it (``{branch, cause, reasons, unmet}``), when a checker ran. ``stop_reason`` is
    the contract reason (``vocab.StopReason``, ``""`` for none), ``stop_cause`` the engine's detailed one
    (``vocab.StopCause``, or the text of a gear's own cause).
    """

    schema_version: Literal[1]
    run_id: Text
    status: RunResultStatus
    kpi_status: KpiStatus
    revision: Optional[int] = Field(None, ge=1)
    stop_reason: Optional[Reason] = None
    stop_cause: Optional[str] = None
    best_checkpoint: Optional[Ref] = None
    metrics: Optional[Metrics] = None
    baseline_metrics: Optional[Metrics] = None
    manifest: Optional[Ref] = None
    root_cause: Optional[Ref] = None
    outcome: Optional[Branch] = None
    verdict: Optional[Object] = None  # the checker's last verdict of the run, passed through as is
    hyperparameters: Optional[Object] = None  # an HPO run's winning tuned values (flat dot path -> value)
    usage: Optional[Object] = None
    error: Optional[Object] = None

    @model_validator(mode="after")
    def _outcome_when_succeeded(self) -> "RunResult":
        """A succeeded run has an ``outcome`` and no other run does; ``ValueError`` otherwise."""
        if (self.status == RunResultStatus.SUCCEEDED) != (self.outcome is not None):
            raise ValueError("A succeeded run, and only one, has an outcome")
        return self
