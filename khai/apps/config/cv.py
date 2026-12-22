# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The khai.cv settings (KHAI_WORK_DIR, KHAI_CV_*) and the plan runtime settings (KHAI_PLAN_*),
children of AppConfig."""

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
# The khai-cv config built into khai.apps: the gear images and which operation runs in which. Its
# relative paths (site.json, the loop database, the gear folders) resolve against KHAI_WORK_DIR.
BUILTIN_CV_CONFIG = Path(__file__).with_name("khai-cv.json")
# Where the gateway's logs are under KHAI_WORK_DIR: scripts/lib/common.sh gateway_log_dir, whose
# gateway_script writes one log per gateway start there. A diagnosis searches them.
GATEWAY_LOGS = Path("logs", "gateway")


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
    """Read KHAI_WORK_DIR and the KHAI_CV_* variables into the built-in config's settings (the gateway's
    logs in KHAI_WORK_DIR's ``GATEWAY_LOGS``). The workspace can also host a CV-free gateway."""
    enabled = environment.get("KHAI_CV_ENABLED", "true").strip().lower()
    if enabled not in ("true", "false"):
        raise ValidationError("invalid_cv_setting", "KHAI_CV_ENABLED must be true or false")
    work_dir = environment.get("KHAI_WORK_DIR", "").strip()
    if not work_dir or enabled == "false":
        return None
    if not Path(work_dir).is_absolute():
        raise ValidationError("invalid_cv_setting", "KHAI_WORK_DIR must be an absolute path")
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
        config_path=BUILTIN_CV_CONFIG,
        work_dir=Path(work_dir),
        log_dir=Path(work_dir) / GATEWAY_LOGS,
        max_tool_rounds=rounds,
        max_tool_calls=calls,
        max_handoffs=handoffs,
        **timeouts,
    )


def cv_knowledge_enabled(environment: Mapping[str, str]) -> bool:
    """``KHAI_CV_KNOWLEDGE``: give the CV agent the CV catalog as knowledge (default on; ``0``,
    ``false`` or ``no`` turn it off). Intake lists the catalog with its ``catalog`` tool instead."""
    return environment.get("KHAI_CV_KNOWLEDGE", "1").strip().lower() not in ("0", "false", "no")
