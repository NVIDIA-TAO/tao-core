# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Root cause of a run that stopped short of its KPI.

Skeleton: the rules (``diagnose``) are not built. The contract is fixed: ``diagnose`` reads what the run
already wrote (per-round GapReports, the RunManifest and the summary) and returns a RootCauseReport
(``root-cause-report.v1``), one entry per cause with a confidence, evidence refs and a recommendation the
CV agent can act on. ``report`` already builds and validates that document, so callers and tests can be
written against it.
"""

from dataclasses import dataclass
from typing import Any

from khai.core.cv.schema import RootCauseReport
from khai.core.cv.vocab import ErrorCode, RootCause
from khai.core.errors import CapabilityError
from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.cv.errors import fail

CAUSES = RootCause.values()


@dataclass(frozen=True)
class RunOutcome:
    """What a run that stopped short of its KPI reached: its KPI, the best metrics and how many rounds
    it used.
    """

    run_id: str
    kpi: Any
    best: Any
    rounds_used: int


def report(outcome, causes, stop_reason=None):
    """A validated RootCauseReport of ``outcome``, causes by confidence (highest first); ``causes`` are
    ``{cause, confidence, recommendation, evidence_refs?}``.
    """
    document = {
        "schema_version": SCHEMA_VERSION,
        "run_id": outcome.run_id,
        "kpi": outcome.kpi,
        "best": outcome.best,
        "rounds_used": outcome.rounds_used,
        "causes": sorted(causes, key=lambda item: -item["confidence"]),
    }
    if stop_reason is not None:
        document["stop_reason"] = stop_reason
    RootCauseReport.check(document, "root-cause report")
    return document


def diagnose(workspace, summary):
    """Rules over the run's GapReports and manifest → ``report(...)``, for a run that stopped without
    meeting its KPI. Not built: fails ``not_implemented``.
    """
    fail(
        ErrorCode.NOT_IMPLEMENTED,
        "Root-cause rules are not built yet",
        kind=CapabilityError,
        remediation="Read the per-round gap reports in the run workspace meanwhile",
    )
