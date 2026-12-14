# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit opt-in settings for context summaries using rough token estimates."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from khai.core.errors import ValidationError

if TYPE_CHECKING:
    from khai.harness.context.summaries import CompactionPolicy


@dataclass(frozen=True, kw_only=True)
class CompactionSettings:
    """Use the configured agent model for summaries and a dependency-free token estimate."""

    trigger_ratio: float = 0.8
    target_ratio: float = 0.6
    keep_recent_exchanges: int = 2
    max_output_tokens: int = 1024
    timeout_seconds: float = 120.0
    max_summary_calls: int = 4
    max_source_tokens: int = 65536

    def __post_init__(self) -> None:
        self.policy()  # The harness owns policy validation; do not duplicate it in the application.

    def policy(self) -> "CompactionPolicy":
        """Build the immutable harness policy without loading a model."""
        from khai.harness.context.summaries import CompactionPolicy

        return CompactionPolicy(
            trigger_ratio=self.trigger_ratio,
            target_ratio=self.target_ratio,
            keep_recent_exchanges=self.keep_recent_exchanges,
            max_output_tokens=self.max_output_tokens,
            timeout_seconds=self.timeout_seconds,
            max_summary_calls=self.max_summary_calls,
            max_source_tokens=self.max_source_tokens,
        )

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> "CompactionSettings | None":
        """Read KHAI_CONTEXT_*; disabled means no estimation or summary calls."""
        raw = environment.get("KHAI_CONTEXT_COMPACTION", "false").strip().lower()
        if raw not in ("true", "false", "1", "0", "yes", "no"):
            raise ValidationError(
                "invalid_compaction_setting", "KHAI_CONTEXT_COMPACTION must be true or false"
            )
        if raw in ("false", "0", "no"):
            return None
        try:
            return cls(
                trigger_ratio=float(environment.get("KHAI_CONTEXT_TRIGGER_RATIO", "0.8")),
                target_ratio=float(environment.get("KHAI_CONTEXT_TARGET_RATIO", "0.6")),
                keep_recent_exchanges=int(environment.get("KHAI_CONTEXT_KEEP_RECENT_EXCHANGES", "2")),
                max_output_tokens=int(environment.get("KHAI_CONTEXT_SUMMARY_MAX_OUTPUT_TOKENS", "1024")),
                timeout_seconds=float(environment.get("KHAI_CONTEXT_SUMMARY_TIMEOUT_SECONDS", "120")),
                max_summary_calls=int(environment.get("KHAI_CONTEXT_MAX_SUMMARY_CALLS", "4")),
                max_source_tokens=int(
                    environment.get("KHAI_CONTEXT_SUMMARY_MAX_SOURCE_TOKENS", "65536")
                ),
            )
        except ValueError:
            raise ValidationError(
                "invalid_compaction_setting", "Compaction limits must use numeric values"
            ) from None
