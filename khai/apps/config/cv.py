# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The khai.cv settings (KHAI_CV_*) and the plan runtime settings (KHAI_PLAN_*), children of AppConfig."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from khai.core.errors import ValidationError
from khai.harness.agents.khai_cv_tool import (
    DEFAULT_CV_MAX_TOOL_CALLS,
    DEFAULT_CV_MAX_TOOL_ROUNDS,
    DEFAULT_CV_RUN_TIMEOUT_SECONDS,
    DEFAULT_CV_TOOL_TIMEOUT_SECONDS,
    DEFAULT_MAX_HANDOFFS,
    DEFAULT_TURN_TIMEOUT_SECONDS,
    KhaiCvToolSettings,
)

DEFAULT_PLAN_POLL_SECONDS = 5.0
DEFAULT_MAX_EXECUTING_PLANS = 1


@dataclass(frozen=True)
class PlanRuntimeSettings:
    """``KHAI_PLAN_POLL_SECONDS``: how often the plan scheduler and executor look at the plans (0
    turns the plan runtime off); ``KHAI_MAX_EXECUTING_PLANS``: how many plans run at once."""

    poll_seconds: float = DEFAULT_PLAN_POLL_SECONDS
    max_executing_plans: int = DEFAULT_MAX_EXECUTING_PLANS

    @property
    def enabled(self) -> bool:
        return self.poll_seconds > 0


def plan_runtime_settings(environment: Mapping[str, str]) -> PlanRuntimeSettings:
    raw_poll = environment.get("KHAI_PLAN_POLL_SECONDS", "").strip()
    raw_max = environment.get("KHAI_MAX_EXECUTING_PLANS", "").strip()
    try:
        poll = float(raw_poll) if raw_poll else DEFAULT_PLAN_POLL_SECONDS
        most = int(raw_max) if raw_max else DEFAULT_MAX_EXECUTING_PLANS
    except ValueError:
        raise ValidationError(
            "invalid_cv_setting", "KHAI_PLAN_POLL_SECONDS and KHAI_MAX_EXECUTING_PLANS must be numbers"
        ) from None
    if not math.isfinite(poll) or poll < 0:
        raise ValidationError("invalid_cv_setting", "KHAI_PLAN_POLL_SECONDS must be 0 or positive")
    if most < 1:
        raise ValidationError("invalid_cv_setting", "KHAI_MAX_EXECUTING_PLANS must be at least 1")
    return PlanRuntimeSettings(poll_seconds=poll, max_executing_plans=most)


def cv_tool_settings(environment: Mapping[str, str]) -> KhaiCvToolSettings | None:
    """Read KHAI_CV_* variables; return None when KHAI_CV_CONFIG is unset (no CV tools)."""
    config_path = environment.get("KHAI_CV_CONFIG", "").strip()
    if not config_path:
        return None
    try:
        rounds = int(environment.get("KHAI_CV_MAX_TOOL_ROUNDS", DEFAULT_CV_MAX_TOOL_ROUNDS))
        calls = int(environment.get("KHAI_CV_MAX_TOOL_CALLS", DEFAULT_CV_MAX_TOOL_CALLS))
        handoffs = int(environment.get("KHAI_CHAT_MAX_HANDOFFS", DEFAULT_MAX_HANDOFFS))
        timeouts = {
            name: float(environment.get(variable, default))
            for name, variable, default in (
                ("tool_timeout_seconds", "KHAI_CV_TOOL_TIMEOUT_SECONDS", DEFAULT_CV_TOOL_TIMEOUT_SECONDS),
                ("run_timeout_seconds", "KHAI_CV_RUN_TIMEOUT_SECONDS", DEFAULT_CV_RUN_TIMEOUT_SECONDS),
                ("turn_timeout_seconds", "KHAI_CHAT_TURN_TIMEOUT_SECONDS", DEFAULT_TURN_TIMEOUT_SECONDS),
            )
        }
    except ValueError:
        raise ValidationError(
            "invalid_cv_setting",
            "KHAI_CV_MAX_TOOL_ROUNDS, KHAI_CV_MAX_TOOL_CALLS, KHAI_CHAT_MAX_HANDOFFS and the"
            " KHAI_*_TIMEOUT_SECONDS settings must be numbers",
        ) from None
    if not all(math.isfinite(value) for value in timeouts.values()):
        raise ValidationError("invalid_cv_setting", "The KHAI_*_TIMEOUT_SECONDS settings must be finite")
    return KhaiCvToolSettings(
        config_path=Path(config_path),
        max_tool_rounds=rounds,
        max_tool_calls=calls,
        max_handoffs=handoffs,
        **timeouts,
    )


def cv_knowledge_enabled(environment: Mapping[str, str]) -> bool:
    """``KHAI_CV_KNOWLEDGE``: give Intake and the CV agent the CV catalog as knowledge (default on;
    ``0``, ``false`` or ``no`` turn it off)."""
    return environment.get("KHAI_CV_KNOWLEDGE", "1").strip().lower() not in ("0", "false", "no")
