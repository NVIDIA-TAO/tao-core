# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CV harness's failures as khai.core (ENG) errors: ``fail`` raises the ENG class for the failure's
kind and keeps the diagnostic fields in ``details``; ``DecisionRequired`` parks a step on a decision.

``kind`` is the ENG error class (``khai.core.errors``): ``ValidationError`` (the request, data or
configuration is wrong; the default), ``CapabilityError`` (versions, model / task / workflow combinations
or image coverage do not fit), ``ProviderError`` (target, storage, network, GPU, container),
``ConflictError`` (a stale version or a changed input), ``BudgetExceeded``, ``NotFoundError`` or
``KhaiError`` itself (``internal``: a bug in the harness or a pack). The diagnostic fields add no
category: ``remediation`` (what to do), ``path`` (the offending field), ``stage``, ``failure_class``
(what failed: infra, hardware, workflow, config_data, code), ``owner`` and any other JSON ``details``. A
missed KPI is not an error: it is a succeeded run with ``kpi_status`` unmet.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, NoReturn

from khai.core.errors import ErrorCategory, KhaiError, ValidationError

DIAGNOSTICS = ("remediation", "path", "stage", "failure_class", "owner")


def fail(code: str, message: str, **info: Any) -> NoReturn:
    """Raise ``info["kind"]`` (default ``ValidationError``) with ``code`` and ``message``;
    ``retryable`` is passed on, the diagnostic fields (``DIAGNOSTICS``; empty ones are left out) and
    ``details`` (a mapping) go into the error's ``details``. Any other keyword is a ``TypeError``.
    """
    kind = info.pop("kind", ValidationError)
    code = getattr(code, "value", code)  # a vocab.ErrorCode member, or its string
    retryable = info.pop("retryable", False)
    details: dict[str, Any] = dict(info.pop("details", None) or {})
    unknown = set(info) - set(DIAGNOSTICS)
    if unknown:
        raise TypeError(f"Unknown error fields: {sorted(unknown)}")
    details.update(
        {key: list(value) if key == "path" else value for key, value in info.items() if value}
    )
    raise kind(code, message, details, retryable=retryable)


@dataclass(frozen=True)
class DecisionAsk:
    """What a step asks: its decision point (``vocab.DecisionPoint``), the JSON Schema an answer must
    meet, the rule's recommendation (an answer valid under that schema, shown to the answerer and
    never applied on its own)
    and the evidence the question is about (``context``: e.g. the round's gap shares, which recall
    priors).
    """

    point: str
    answer_schema: Mapping[str, Any]
    recommendation: Mapping[str, Any]
    context: Mapping[str, Any] = field(default_factory=dict)


class DecisionRequired(RuntimeError):
    """A step needs a decision before it continues: the engine parks the step on ``ask``
    (``runner.gears.common.decisions.parking``) and runs it again with the answer
    (``Runner.answer_decision``). The message is the question.
    """

    def __init__(self, question: str, ask: DecisionAsk) -> None:
        super().__init__(question)
        self.ask = ask


class RunCancelled(KhaiError):
    """A committed stop request or deadline was observed at a safe boundary; the work stops there. The
    code is the ``vocab.StopCause``.
    """

    category = ErrorCategory.CANCELLED
