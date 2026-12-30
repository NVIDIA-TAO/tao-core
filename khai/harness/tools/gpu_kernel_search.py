# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``gpu_kernel_search``: cited passages from KHAI's GPU knowledge (writing and optimizing CUDA kernels,
building and tuning TensorRT engines), one collection of the knowledge base. It only reads.

With the collection's similarity floor (``KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY``), a question no passage is
close enough to answers ``found: false`` instead of the nearest text, and the question is recorded for the
knowledge base's administrator (``khai knowledge requests``). Every passage carries its citation and version:
collection, snapshot, knowledge id, source id, source URL and revision.
"""

import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from khai.core.contracts.knowledge import EvidenceChunk, KnowledgeQuery
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.tools import ToolDefinition, ToolFailure, ToolFailureKind
from khai.core.errors import KhaiError
from khai.core.interfaces.knowledge import KnowledgePort
from khai.harness.agents.definitions import ToolRef
from khai.harness.tools.registry import BoundTool, ToolContext, ToolEffect

_LOGGER = logging.getLogger(__name__)
GPU_KERNEL_SEARCH_TOOL = ToolRef(name="gpu_kernel_search", version="1")
DEFAULT_LIMIT = 5
MAX_LIMIT = 10
MAX_REQUEST_CHARS = 200  # of a question recorded as an update request
MAX_OUTPUT_BYTES = 64 * 1024
MAX_PASSAGE_CHARS = (MAX_OUTPUT_BYTES // 2) // MAX_LIMIT  # 10 passages stay within the output limit
NOT_FOUND = (
    "This is not in the GPU knowledge: no passage is close enough to the question. Say so; do not answer "
    "from memory. The question was recorded for the knowledge base's administrator."
)
SEARCH_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["query"],
    "properties": {
        "query": {
            "type": "string",
            "minLength": 1,
            "maxLength": 2000,
            "description": "The question, in plain words.",
        },
        "limit": {"type": "integer", "minimum": 1, "maximum": MAX_LIMIT},
    },
}


class GpuKernelSearchHandler:
    """Search ``collection`` of ``knowledge`` within ``scope``, held to ``floor``."""

    def __init__(
        self,
        knowledge: KnowledgePort,
        scope: AccessScope,
        collection: str,
        floor: float | None,
        record_request: Callable[..., Awaitable[None]] | None,
    ) -> None:
        self._knowledge, self._scope, self._collection = knowledge, scope, collection
        self._floor, self._record_request = floor, record_request

    async def __call__(
        self, arguments: Mapping[str, Any], context: ToolContext
    ) -> Mapping[str, Any] | ToolFailure:
        session_id = context.session.session_id if context.session else context.invocation_id
        try:
            evidence = await self._knowledge.retrieve(
                KnowledgeQuery(
                    session=SessionKey(scope=self._scope, session_id=session_id),
                    text=arguments["query"],
                    collections=(self._collection,),
                    limit=arguments.get("limit", DEFAULT_LIMIT),
                    min_similarity=self._floor,
                )
            )
        except KhaiError as error:
            info = error.info
            return ToolFailure(
                kind=ToolFailureKind.TOOL_ERROR,
                message=info.message,
                retryable=info.retryable,
                details={"error": info.to_dict()},
            )
        if not evidence:
            await self._record(arguments["query"])
            return {"found": False, "message": NOT_FOUND}
        return {"found": True, "passages": [passage(item) for item in evidence]}

    async def _record(self, question: str) -> None:
        if self._record_request is None:
            return
        try:
            await self._record_request(
                question=question[:MAX_REQUEST_CHARS],
                collections=(self._collection,),
                model=None,
                task=None,
                stage=None,
            )
        except KhaiError as error:  # bookkeeping only: the answer is still "not found"
            _LOGGER.warning("Knowledge update request not recorded: %s", error.info.code)


def passage(item: EvidenceChunk) -> dict[str, Any]:
    """One retrieved passage with everything needed to cite and re-find it."""
    record = item.record
    ref, provenance, citation = record.ref, record.provenance, record.citation
    return {
        "citation": f"{ref.collection}/{ref.snapshot}/{ref.knowledge_id[:12]}",
        "knowledge_id": ref.knowledge_id,
        "snapshot": ref.snapshot,
        "source_id": provenance.source_id,
        "source_url": provenance.source_url,
        "source_revision": provenance.source_revision,
        "section": " > ".join(citation.heading_path) if citation and citation.heading_path else None,
        "text": record.content[:MAX_PASSAGE_CHARS],
    }


def gpu_kernel_search_binding(
    knowledge: KnowledgePort,
    scope: AccessScope,
    collection: str,
    *,
    floor: float | None,
    record_request: Callable[..., Awaitable[None]] | None,
) -> BoundTool:
    """``gpu_kernel_search`` over ``collection`` of ``knowledge``."""
    return BoundTool(
        definition=ToolDefinition(
            name=GPU_KERNEL_SEARCH_TOOL.name,
            version=GPU_KERNEL_SEARCH_TOOL.version,
            description=(
                "Search KHAI's GPU knowledge: writing and optimizing CUDA kernels (profiling, memory, "
                "occupancy, warp primitives, streams and graphs, Tensor Cores, correctness) and building and "
                "tuning TensorRT engines (build, precision, dynamic shapes, profiling, plugins, portability, "
                "debugging). Returns cited passages, or found: false when it does not have the answer: then "
                "say so, and do not answer from memory."
            ),
            input_schema=SEARCH_SCHEMA,
        ),
        handler=GpuKernelSearchHandler(knowledge, scope, collection, floor, record_request),
        effect=ToolEffect.READ_ONLY,
        max_output_bytes=MAX_OUTPUT_BYTES,
    )
