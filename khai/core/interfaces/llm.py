# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provider-neutral model boundary; no SDK, network client or model defaults."""

from typing import Protocol, runtime_checkable

from khai.core.contracts.llm import LLMRequest, LLMTurn, ModelCapabilities, ModelRef


@runtime_checkable
class LLMPort(Protocol):
    """Implemented by model providers injected at application composition."""

    def capabilities(self, model: ModelRef) -> ModelCapabilities:
        """Return declared/cached capabilities; never silently substitute a model."""
        ...

    async def generate(self, request: LLMRequest) -> LLMTurn:
        """Generate one turn after capability checks; propagate cancellation.

        Normalize failures to safe typed errors and report actual usage/settings
        when available. Unknown observations remain unknown. Retrying network
        calls or selecting fallbacks requires an explicit provider policy.
        Preserve provider finish reasons and any ordered replay representation
        required for later tool turns. Encode structured tool_result messages
        with their failure semantics; do not infer failures from display text.
        Assemble complete tool blocks and supply ProviderToolInput completion
        evidence. Normalize only confirmed EMPTY blocks to {}; preserve interrupted
        input as non-executable. Return malformed calls for correlated correction.
        Validate actual
        image format support and continuation provenance before dispatch.
        Declare supported_roles for the selected model/API, including DEVELOPER
        only when faithfully supported. Preserve system/developer instruction
        semantics through explicit provider encoding; do not silently flatten or
        downgrade them. Reject unsupported roles before sending a request.
        OpenAI legacy function/function_call compatibility belongs in its adapter,
        not a FUNCTION role or provider-specific payload in the core contract.
        """
        ...
