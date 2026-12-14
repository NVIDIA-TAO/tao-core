# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The knowledge tools: ``knowledge_search`` (cited passages from the published knowledge collections) and
``model_facts`` (typed facts from the CV knowledge registry). Both only read.

``knowledge_search`` searches the configured document collections (KHAI models, DEFT, gears) with the site's
similarity floor: when no passage is close enough it answers ``found: false`` instead of the nearest text,
and records an update request (the question, capped, with its filters) for an administrator; it never fetches
or writes knowledge. Every passage carries its citation and version: collection, snapshot, knowledge id,
source id, source URL and revision.

``model_facts`` returns registry entries (deploy support, benchmarks, alternatives, hyperparameter findings,
licences, format fields) with their layer (``core``: shipped, ``site``: this site's) and the site bindings
that serve each model (``on_site``: empty when the model is not available here), plus the registry digest a
decision that used them can record.
"""

import asyncio
import itertools
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from khai.core.contracts.knowledge import EvidenceChunk, KnowledgeQuery
from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.tools import ToolDefinition, ToolFailure, ToolFailureKind
from khai.core.cv.knowledge import FactKind, Registry
from khai.core.errors import KhaiError
from khai.core.interfaces.knowledge import KnowledgePort
from khai.harness.agents.definitions import ToolRef
from khai.harness.tools.registry import BoundTool, ToolContext, ToolEffect

_LOGGER = logging.getLogger(__name__)
KNOWLEDGE_SEARCH_TOOL = ToolRef(name="knowledge_search", version="1")
MODEL_FACTS_TOOL = ToolRef(name="model_facts", version="1")
KNOWLEDGE_TOOLS = (KNOWLEDGE_SEARCH_TOOL, MODEL_FACTS_TOOL)
DEFAULT_LIMIT = 5
MAX_LIMIT = 10
MAX_REQUEST_CHARS = 200  # of a question recorded as an update request
ANY_PLATFORM = "any GPU"  # a deploy fact that holds on every GPU platform
MAX_OUTPUT_BYTES = 64 * 1024
MAX_PASSAGE_CHARS = (MAX_OUTPUT_BYTES // 2) // MAX_LIMIT  # 10 passages stay within the output limit
NOT_FOUND = (
    "This is not in the knowledge base: no passage is close enough to the question. Say so; do not answer "
    "from memory. The question was recorded for the knowledge base's administrator."
)
KNOWLEDGE_TOOL_RULES = """Knowledge tools (read only):
- model_facts: typed, sourced facts about a model (deploy support, measured benchmarks, alternatives,
  hyperparameter findings, licence, dataset format fields). Use it for numbers and yes/no questions; on_site
  says which site bindings serve the model (empty: not available here, say so).
- knowledge_search: passages from the knowledge collections (models: packs, presets, configuration fields,
  findings; DEFT: workflows, the plan request and intent, data layout; gears: methods, Astra, findings). Use
  it to explain how something works.
- Answer from what they return and cite each fact or passage you use by its id or citation, only for what
  that fact or passage states. When a search returns found: false, the answer is not in the knowledge base:
  say that, and never fill in from memory.
- Quote a finding's conditions (dataset, rounds, settings) with its numbers; a number without its conditions
  can mislead."""

_TEXT = {"type": "string", "minLength": 1, "maxLength": 2000}
SEARCH_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["query"],
    "properties": {
        "query": {**_TEXT, "description": "The question, in plain words."},
        "collections": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "minItems": 1,
            "uniqueItems": True,
            "description": "Only these collections (default: all the tool searches).",
        },
        "model": {**_TEXT, "description": "Only passages about this model id."},
        "task": {**_TEXT, "description": "Only passages about this task profile id."},
        "stage": {**_TEXT, "description": "Only passages of this stage (e.g. plan, mining)."},
        "limit": {"type": "integer", "minimum": 1, "maximum": MAX_LIMIT},
    },
}
FACTS_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "model": {**_TEXT, "description": "A catalog model id, e.g. siglip2-pas."},
        "kind": {"enum": [kind.value for kind in FactKind]},
        "precision": {"enum": ["int8", "fp8", "fp16", "fp32"]},
        "platform": _TEXT,
        "parameter": {**_TEXT, "description": "A model config path, e.g. train.optim.vision_lr."},
    },
}


class KnowledgeSearchHandler:
    """Search ``knowledge`` (the gateway's knowledge router) over ``collections`` within ``scope``."""

    def __init__(
        self,
        knowledge: KnowledgePort | None,
        scope: AccessScope,
        collections: Sequence[str],
        floors: Mapping[str, float | None],
        record_request: Callable[..., Any] | None,
    ) -> None:
        self._knowledge, self._scope = knowledge, scope
        self._collections = tuple(collections)
        self._floors, self._record_request = dict(floors), record_request

    async def __call__(
        self, arguments: Mapping[str, Any], context: ToolContext
    ) -> Mapping[str, Any] | ToolFailure:
        if self._knowledge is None or not self._collections:
            return ToolFailure(
                kind=ToolFailureKind.TOOL_ERROR,
                message="The knowledge base is not configured on this gateway (KHAI_RAG_ENABLED)",
            )
        collections = tuple(arguments.get("collections") or self._collections)
        unknown = [name for name in collections if name not in self._collections]
        if unknown:
            return ToolFailure(
                kind=ToolFailureKind.INVALID_ARGUMENTS,
                message=f"Not searchable here: {', '.join(unknown)}; "
                f"searchable: {', '.join(self._collections)}",
            )
        session = context.session or SessionKey(scope=self._scope, session_id=context.invocation_id)
        filters = {name: arguments.get(name) for name in ("model", "task", "stage")}
        limit = arguments.get("limit", DEFAULT_LIMIT)
        groups: dict[float | None, list[str]] = {}
        for name in collections:  # one query per floor: a collection's passages are held to its own floor
            groups.setdefault(self._floors.get(name), []).append(name)
        try:
            found = await asyncio.gather(
                *(
                    self._knowledge.retrieve(
                        KnowledgeQuery(
                            session=SessionKey(scope=self._scope, session_id=session.session_id),
                            text=arguments["query"],
                            collections=tuple(names),
                            limit=limit,
                            min_similarity=floor,
                            **filters,
                        )
                    )
                    for floor, names in groups.items()
                )
            )
            evidence = _interleave(found, limit)
        except KhaiError as error:
            info = error.info
            return ToolFailure(
                kind=ToolFailureKind.TOOL_ERROR,
                message=info.message,
                retryable=info.retryable,
                details={"error": info.to_dict()},
            )
        if not evidence:
            if self._record_request is not None:
                try:
                    await _maybe_await(
                        self._record_request(
                            question=arguments["query"][:MAX_REQUEST_CHARS],
                            collections=collections,
                            **filters,
                        )
                    )
                except KhaiError as error:  # bookkeeping only: the answer is still "not found"
                    _LOGGER.warning("Knowledge update request not recorded: %s", error.info.code)
            return {"found": False, "message": NOT_FOUND, "searched": list(collections)}
        return {"found": True, "passages": [passage(item) for item in evidence]}


def _interleave(ranked: Sequence[Sequence[EvidenceChunk]], limit: int) -> list[EvidenceChunk]:
    """The passages of several ranked lists, best first by rank (the first of each list, then the second ...),
    at most ``limit``."""
    merged = [item for rank in itertools.zip_longest(*ranked) for item in rank if item is not None]
    return merged[:limit]


def passage(item: EvidenceChunk) -> dict[str, Any]:
    """One retrieved passage with everything needed to cite and re-find it."""
    record = item.record
    ref, provenance, citation = record.ref, record.provenance, record.citation
    return {
        "citation": f"{ref.collection}/{ref.snapshot}/{ref.knowledge_id[:12]}",
        "knowledge_id": ref.knowledge_id,
        "collection": ref.collection,
        "snapshot": ref.snapshot,
        "version": ref.version,
        "source_id": provenance.source_id,
        "source_url": provenance.source_url,
        "source_revision": provenance.source_revision,
        "fetched_at": provenance.fetched_at,
        "section": " > ".join(citation.heading_path) if citation and citation.heading_path else None,
        "model": record.model,
        "task": record.task,
        "stage": record.stage,
        "text": record.content[:MAX_PASSAGE_CHARS],
    }


class ModelFactsHandler:
    """Answer from the registry and the site's bindings that ``load`` returns (read on every call, so a
    changed site registry is seen without a restart)."""

    def __init__(self, load: Callable[[], tuple[Registry, Mapping[str, Sequence[str]]]]) -> None:
        self._load = load

    async def __call__(
        self, arguments: Mapping[str, Any], context: ToolContext
    ) -> Mapping[str, Any] | ToolFailure:
        kind = arguments.get("kind")
        if kind is not None and kind not in {item.value for item in FactKind}:
            return ToolFailure(
                kind=ToolFailureKind.INVALID_ARGUMENTS,
                message=f"Unknown fact kind {kind}; one of {', '.join(item.value for item in FactKind)}",
            )
        try:
            registry, bindings = self._load()
        except (KhaiError, ValueError) as error:
            return ToolFailure(
                kind=ToolFailureKind.TOOL_ERROR, message=f"The knowledge registry is unavailable: {error}"
            )
        found = registry.facts(
            FactKind(kind) if kind else None,
            model=arguments.get("model"),
            precision=arguments.get("precision"),
            parameter=arguments.get("parameter"),
        )
        platform = arguments.get("platform")
        if platform is not None:  # a fact that holds on any GPU answers a question about one platform too
            matching = (platform, ANY_PLATFORM, None)
            found = tuple(fact for fact in found if fact.entry.get("platform") in matching)
        models = sorted(
            {fact.model for fact in found} | ({arguments["model"]} if arguments.get("model") else set())
        )
        result: dict[str, Any] = {
            "facts": [fact.to_json() for fact in found],
            "on_site": {model: sorted(bindings.get(model, ())) for model in models},
            "registry_digest": registry.digest,
        }
        if not found:
            result["message"] = "The registry has no facts for this question; say it is not known here."
        return result


def knowledge_search_binding(
    knowledge: KnowledgePort | None,
    scope: AccessScope,
    collections: Sequence[str],
    *,
    floors: Mapping[str, float | None],
    record_request: Callable[..., Any] | None,
) -> BoundTool:
    """``knowledge_search`` over ``collections`` of ``knowledge`` (None: not configured)."""
    return BoundTool(
        definition=ToolDefinition(
            name=KNOWLEDGE_SEARCH_TOOL.name,
            version=KNOWLEDGE_SEARCH_TOOL.version,
            description=(
                "Search the published CV knowledge (models: packs, presets, configuration, findings; DEFT: "
                "workflows, plan request, data layout; gears: methods, Astra, findings). Returns cited "
                "passages, or found: false when the "
                f"knowledge base does not have the answer. Collections: {', '.join(collections) or 'none'}."
            ),
            input_schema=SEARCH_SCHEMA,
        ),
        handler=KnowledgeSearchHandler(knowledge, scope, collections, floors, record_request),
        effect=ToolEffect.READ_ONLY,
        max_output_bytes=MAX_OUTPUT_BYTES,
    )


def model_facts_binding(load: Callable[[], tuple[Registry, Mapping[str, Sequence[str]]]]) -> BoundTool:
    """``model_facts`` over the registry and site bindings ``load`` returns."""
    return BoundTool(
        definition=ToolDefinition(
            name=MODEL_FACTS_TOOL.name,
            version=MODEL_FACTS_TOOL.version,
            description=(
                "Typed, sourced CV facts about a model from the knowledge registry: deploy_support, "
                "benchmarks, "
                "alternatives, hparam_findings, licences, format_fields. Each fact has its id, source, "
                "verified_at and layer; on_site lists the site bindings that serve each model."
            ),
            input_schema=FACTS_SCHEMA,
        ),
        handler=ModelFactsHandler(load),
        effect=ToolEffect.READ_ONLY,
        max_output_bytes=MAX_OUTPUT_BYTES,
    )


async def _maybe_await(value: Any) -> None:
    if hasattr(value, "__await__"):
        await value
