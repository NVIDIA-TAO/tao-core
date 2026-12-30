# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""gpu_kernel_search: a read-only tool answering from KHAI's GPU collection with cited, versioned passages."""

import asyncio

from khai.core.contracts.knowledge import EvidenceChunk, KnowledgeRecord, KnowledgeRef
from khai.core.contracts.retrieval import CitationLocation, RetrievalProvenance
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.tools import ToolFailure
from khai.core.errors import ProviderError, ValidationError
from khai.harness.tools.gpu_kernel_search import MAX_REQUEST_CHARS, gpu_kernel_search_binding
from khai.harness.tools.registry import ToolContext, ToolEffect

SCOPE = AccessScope(user_id="u", workspace_id="w")
CONTEXT = ToolContext(owner="u", session=SessionKey(scope=SCOPE, session_id="s"))
SOURCE = "khai:gpu/gpu-kernels/cuda-warp-primitives"


def chunk():
    return EvidenceChunk(
        record=KnowledgeRecord(
            ref=KnowledgeRef(
                knowledge_id="k" * 64, scope=SCOPE, collection="khai-gpu", snapshot="g1", version="v" * 64
            ),
            content="Reduce within a warp with __shfl_down_sync.",
            provenance=RetrievalProvenance(
                source_id=SOURCE,
                source_version="1",
                source_sha256="a" * 64,
                source_url="https://docs.nvidia.com/cuda/cuda-programming-guide/",
                source_revision="cuda-13.5",
            ),
            approved_by="khai-release",
            citation=CitationLocation(heading_path=("Warp primitives", "A correct, fast sum reduction")),
        )
    )


class Knowledge:
    def __init__(self, result=(), failure=None):
        self.queries, self.result, self.failure = [], result, failure

    async def retrieve(self, query):
        self.queries.append(query)
        if self.failure:
            raise self.failure
        return self.result


def search(knowledge, arguments, record=None):
    requests = []

    async def record_request(**values):
        if record is not None:
            raise record
        requests.append(values)

    binding = gpu_kernel_search_binding(
        knowledge, SCOPE, "khai-gpu", floor=0.82, record_request=record_request
    )
    return binding, asyncio.run(binding.handler(arguments, CONTEXT)), requests


def test_it_returns_cited_passages_from_the_gpu_collection_held_to_its_floor():
    knowledge = Knowledge((chunk(),))
    binding, result, requests = search(knowledge, {"query": "warp shuffle reduction", "limit": 3})
    assert binding.effect is ToolEffect.READ_ONLY and binding.definition.name == "gpu_kernel_search"
    assert result["found"] is True and not requests
    passage = result["passages"][0]
    assert passage["citation"] == "khai-gpu/g1/" + "k" * 12
    assert (passage["source_id"], passage["source_revision"], passage["snapshot"]) == (
        SOURCE,
        "cuda-13.5",
        "g1",
    )
    assert passage["section"] == "Warp primitives > A correct, fast sum reduction"
    assert "__shfl_down_sync" in passage["text"]
    query = knowledge.queries[0]
    assert query.collections == ("khai-gpu",) and query.min_similarity == 0.82 and query.limit == 3
    assert query.session.session_id == "s" and query.session.scope == SCOPE


def test_it_searches_only_the_gpu_collection_and_takes_only_a_query_and_a_limit():
    schema = search(Knowledge(), {"query": "x"})[0].definition.input_schema
    assert set(schema["properties"]) == {"query", "limit"} and schema["additionalProperties"] is False
    assert schema["properties"]["limit"]["maximum"] == 10


def test_it_says_not_found_and_records_a_capped_update_request():
    question = "Metal compute shader " * 20
    _, result, requests = search(Knowledge(()), {"query": question})
    assert result["found"] is False and "not in the GPU knowledge" in result["message"]
    assert requests == [
        {
            "question": question[:MAX_REQUEST_CHARS],
            "collections": ("khai-gpu",),
            "model": None,
            "task": None,
            "stage": None,
        }
    ]


def test_a_request_that_cannot_be_recorded_still_answers_not_found():
    _, result, _ = search(Knowledge(()), {"query": "sourdough"}, record=ValidationError("x", "bookkeeping"))
    assert result["found"] is False


def test_a_knowledge_base_failure_is_a_tool_error_with_its_code():
    _, result, _ = search(
        Knowledge(failure=ProviderError("knowledge_unavailable", "down", retryable=True)), {"query": "x"}
    )
    assert isinstance(result, ToolFailure) and result.retryable
    assert result.details["error"]["code"] == "knowledge_unavailable"
