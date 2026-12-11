# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""knowledge_search and model_facts: read-only tools that answer with cited, versioned knowledge."""

import asyncio

from khai.core.contracts.knowledge import EvidenceChunk, KnowledgeRecord, KnowledgeRef
from khai.core.contracts.retrieval import CitationLocation, RetrievalProvenance
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.tools import ToolFailure
from khai.core.cv.knowledge import load_registry
from khai.core.errors import ProviderError
from khai.harness.agents.knowledge_tools import (
    KNOWLEDGE_TOOL_RULES,
    MAX_REQUEST_CHARS,
    knowledge_search_binding,
    model_facts_binding,
)
from khai.harness.tools.registry import ToolContext, ToolEffect

SCOPE = AccessScope(user_id="u", workspace_id="w")
CONTEXT = ToolContext(owner="u", session=SessionKey(scope=SCOPE, session_id="s"))


def chunk(collection="khai-methods", source="khai:methods/mining/knn_embedding"):
    return EvidenceChunk(
        record=KnowledgeRecord(
            ref=KnowledgeRef(
                knowledge_id="k" * 64, scope=SCOPE, collection=collection, snapshot="g1", version="v" * 64
            ),
            content="Nearest pool neighbours; top_k 25.",
            provenance=RetrievalProvenance(
                source_id=source,
                source_version="1",
                source_sha256="a" * 64,
                source_url="khai/core/cv/schema/methods/mining.py",
                source_revision="0.1.0",
            ),
            approved_by="generator",
            stage="mining",
            citation=CitationLocation(heading_path=("Method", "Parameters")),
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


def search(knowledge, arguments, **options):
    requests = []
    binding = knowledge_search_binding(
        knowledge,
        SCOPE,
        ("khai-methods", "khai-astra"),
        floors=options.get("floors", {"khai-methods": 0.4, "khai-astra": 0.4}),
        record_request=lambda **values: requests.append(values),
    )
    return binding, asyncio.run(binding.handler(arguments, CONTEXT)), requests


def test_knowledge_search_returns_cited_passages_with_their_version_and_source():
    knowledge = Knowledge((chunk(),))
    binding, result, requests = search(knowledge, {"query": "how does knn mining work", "stage": "mining"})
    assert binding.effect is ToolEffect.READ_ONLY and binding.definition.name == "knowledge_search"
    assert result["found"] is True and not requests
    passage = result["passages"][0]
    assert passage["citation"] == "khai-methods/g1/" + "k" * 12
    assert (passage["source_id"], passage["source_revision"], passage["snapshot"]) == (
        "khai:methods/mining/knn_embedding",
        "0.1.0",
        "g1",
    )
    assert passage["section"] == "Method > Parameters" and "top_k 25" in passage["text"]
    query = knowledge.queries[0]
    assert query.collections == ("khai-methods", "khai-astra") and query.stage == "mining"
    assert query.min_similarity == 0.4 and query.limit == 5


def test_knowledge_search_says_not_found_and_records_a_capped_update_request():
    question = "INT8 latency on Orin " * 40
    _, result, requests = search(Knowledge(()), {"query": question, "model": "siglip2-pas"})
    assert result["found"] is False and "not in the knowledge base" in result["message"]
    assert requests == [
        {
            "question": question[:MAX_REQUEST_CHARS],
            "collections": ("khai-methods", "khai-astra"),
            "model": "siglip2-pas",
            "task": None,
            "stage": None,
        }
    ]


def test_knowledge_search_only_searches_its_configured_collections():
    _, result, _ = search(Knowledge(), {"query": "x", "collections": ["secret-docs"]})
    assert isinstance(result, ToolFailure) and "secret-docs" in result.message


def test_knowledge_search_reports_an_unavailable_store_as_a_tool_failure():
    _, result, _ = search(
        Knowledge(failure=ProviderError("retrieval_unavailable", "down", retryable=True)), {"query": "x"}
    )
    assert isinstance(result, ToolFailure)


def test_without_a_knowledge_store_the_search_says_so():
    binding = knowledge_search_binding(None, SCOPE, (), floors={}, record_request=None)
    result = asyncio.run(binding.handler({"query": "x"}, CONTEXT))
    assert isinstance(result, ToolFailure) and "not configured" in result.message


def facts(arguments, on_site=("siglip2-pas",)):
    binding = model_facts_binding(lambda: (load_registry(), {model: [model] for model in on_site}))
    return binding, asyncio.run(binding.handler(arguments, CONTEXT))


def test_model_facts_filters_by_model_kind_and_precision_and_marks_what_is_on_this_site():
    binding, result = facts({"model": "siglip2-pas", "kind": "deploy_support", "precision": "int8"})
    assert binding.effect is ToolEffect.READ_ONLY and binding.definition.name == "model_facts"
    assert [(fact["id"], fact["supported"], fact["layer"]) for fact in result["facts"]] == [
        ("siglip2_pas_trt_int8", False, "core")
    ]
    assert result["on_site"] == {"siglip2-pas": ["siglip2-pas"]} and len(result["registry_digest"]) == 64


def test_model_facts_answers_alternatives_and_says_when_a_model_is_not_on_this_site():
    _, result = facts({"model": "siglip2-pas", "kind": "alternatives"}, on_site=())
    assert {fact["target"] for fact in result["facts"]} == {"full_finetune", "siglip2-so400m-patch16-384"}
    assert result["on_site"] == {"siglip2-pas": []}


def test_model_facts_with_no_match_is_an_empty_answer_not_an_invention():
    _, result = facts({"model": "yolo-v9"})
    assert result["facts"] == [] and "no facts" in result["message"]


def test_model_facts_refuses_an_unknown_kind():
    _, result = facts({"kind": "gossip"})
    assert isinstance(result, ToolFailure) and "gossip" in result.message


def test_the_rules_tell_the_agent_to_cite_and_to_say_not_found():
    assert "cite" in KNOWLEDGE_TOOL_RULES and "not in the knowledge base" in KNOWLEDGE_TOOL_RULES


def test_intake_hands_cv_knowledge_questions_to_the_cv_agent_which_answers_without_proposing():
    from khai.harness.agents.cv_agent import CV_AGENT_RULES, DELEGATE_RULES, DELEGATE_SCHEMA, cv_task
    from khai.harness.agents.instructions import agent_instructions

    assert "answer" in DELEGATE_SCHEMA["properties"]["instruction"]["enum"]
    assert (
        cv_task({"instruction": "answer", "intent": "Does siglip2-pas support INT8?"}).instruction.value
        == "answer"
    )
    assert "`answer`" in CV_AGENT_RULES and "never propose" in CV_AGENT_RULES
    assert "`answer`" in DELEGATE_RULES
    intake = agent_instructions("intake")
    assert "instruction` `answer`" in intake


def test_a_platform_question_is_answered_by_a_fact_that_holds_on_any_gpu():
    question = {
        "model": "siglip2-pas",
        "kind": "deploy_support",
        "precision": "int8",
        "platform": "jetson-orin",
    }
    _, result = facts(question)
    assert [fact["id"] for fact in result["facts"]] == ["siglip2_pas_trt_int8"]


def test_an_answer_run_cannot_draft_or_propose_a_plan():
    from pathlib import Path

    from khai.harness.agents.khai_cv_tool import KhaiCvToolSettings, khai_cv_bindings
    from khai.harness.tools.registry import ToolContext

    bindings = {
        b.definition.name: b for b in khai_cv_bindings(KhaiCvToolSettings(config_path=Path("/x/cv.json")))
    }
    context = ToolContext(owner="u", handoff={"instruction": "answer", "intent": "What is Astra?"})
    for name in ("task_draft", "plan_propose"):
        result = asyncio.run(bindings[name].handler({}, context))
        assert (
            isinstance(result, ToolFailure) and result.details["error"]["code"] == "answer_proposes_nothing"
        )


def test_each_collection_is_searched_at_its_own_floor_and_the_passages_interleave_by_rank():
    """QA: one floor cannot fit both the KHAI and the TAO cards; a collection with its own floor is
    searched in its own query, and the best passage of each query comes first."""

    class ByCollection(Knowledge):
        async def retrieve(self, query):
            self.queries.append(query)
            return tuple(chunk(collection=query.collections[0], source=f"{query.collections[0]}:{rank}")
                         for rank in range(3))

    knowledge = ByCollection()
    _, result, _ = search(
        knowledge, {"query": "q", "limit": 4}, floors={"khai-methods": 0.35, "khai-astra": 0.5}
    )
    assert sorted((query.collections, query.min_similarity) for query in knowledge.queries) == [
        (("khai-astra",), 0.5),
        (("khai-methods",), 0.35),
    ]
    assert [passage["source_id"] for passage in result["passages"]] == [
        "khai-methods:0", "khai-astra:0", "khai-methods:1", "khai-astra:1"
    ]
