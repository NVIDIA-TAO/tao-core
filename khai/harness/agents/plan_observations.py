# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``plan_observations`` tool: an observation of each of a list of past plans, written by the model
from the plan's facts, which the Feedback agent answers a question about past plans with.

The Feedback agent finds the plans with ``plan_search`` and hands their ids to this tool. For each plan the
tool reads its facts (``PastPlans.facts``: what it ran with and what came of it, from its
``plan.json``, ``report.json`` and model card) and asks the model, with the plan observer's instructions
(``instructions/plan-observer.md``) as its system prompt, for one observation: how the plan ran, what came
of it, and what the user's request asks of it. The request is the user's own words in this turn
(``ToolContext.user_prompts``) and the question Intake handed the Feedback agent (``ToolContext.handoff``),
never the agent's rewording; the agent may add a ``focus``. The plans are observed concurrently, at most
``MAX_CONCURRENT`` at a time, each within its share of the tool's deadline.

The result has one observation per plan given, in the same order: ``{"observations": [{plan_id,
observation, source}]}``. ``source`` is ``model`` for the model's observation; ``facts`` when the model
did not answer (an error, a timeout or an answer outside the schema) and the observation was written from
the facts alone (``fallback_observation``); ``missing`` when the plan's artifacts cannot be found
(``MISSING``: a plan the gateway does not have, or whose ``plan.json`` or ``report.json`` cannot be read).
"""

import asyncio
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from khai.core.contracts.llm import AgentModelConfig
from khai.core.contracts.tools import ToolDefinition, ToolFailure, ToolFailureKind
from khai.core.errors import KhaiError
from khai.core.interfaces.llm import LLMPort
from khai.core.llm.retry import RetryPolicy
from khai.core.telemetry import TelemetryRecorder
from khai.harness.agents.agent_tasks import AgentTask, AnsweredBy, LlmAgentTasks
from khai.harness.agents.definitions import ToolRef
from khai.harness.agents.instructions import PLAN_OBSERVER, agent_instructions
from khai.harness.agents.tool_support import MAX_OUTPUT_BYTES, TEXT_SCHEMA
from khai.harness.cv.pipelines.texts import result_text
from khai.harness.cv.report.plan_index import MAX_FACTS_PLANS, MAX_ROWS, columns_help
from khai.harness.cv.report.steps import plain
from khai.harness.cv.schema import by_path
from khai.harness.tools.registry import BoundTool, ToolContext, ToolEffect

# Reads the facts of some plans for a conversation, as ``PastPlans.facts`` gives them.
PlanFacts = Callable[[str, Sequence[str]], Awaitable[Mapping[str, Any]]]

PLAN_OBSERVATIONS_TOOL = ToolRef(name="plan_observations", version="1")
TASK_NAME = "observe.plan"
MAX_PLANS = MAX_FACTS_PLANS
MAX_CONCURRENT = 4
DEADLINE_SHARE = 0.9  # of the tool's deadline the observations may use, leaving time to return them
MISSING = "The artifacts of plan {plan_id} cannot be found."
OBSERVATION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["observation"],
    "properties": {"observation": {"type": "string", "minLength": 1}},
}
INPUT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["plan_ids"],
    "properties": {
        "plan_ids": {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_PLANS,
            "uniqueItems": True,
            "items": TEXT_SCHEMA,
            "description": f"The plans to observe, from plan_search's rows, at most {MAX_PLANS}.",
        },
        "focus": {
            **TEXT_SCHEMA,
            "description": (
                "What to look at in each plan for the user's question, in your words, when their request "
                "does not say (for example: the mAP and the gap analysis method)."
            ),
        },
    },
}


# What an agent has to know of the two tools for past plans.
HISTORY_RULES = (
    "- Past plans: `plan_search` and `plan_observations` see every plan this gateway ran, in every"
    " conversation (the other tools see only this conversation's plans). `plan_search` runs one"
    " SQLite `SELECT` (or `WITH` ... `SELECT`) over the table `plans`, one row per plan, and returns"
    f" at most {MAX_ROWS} rows: select the columns you compare, filter with `WHERE`, order with"
    " `ORDER BY`. Times are UTC text in SQLite's form (`created_at >= datetime('now', '-2 days')`);"
    " JSON columns are read with `json_extract` (`json_extract(mining, '$.params.top_k')`), their"
    " elements with `json_each` and their paths with `json_tree`; a configuration without a column is"
    " in `plan_config`. `workflow_kind` tells a full DEFT loop, a single workflow and a pipeline of this"
    " site apart. A refused query (`invalid_query`) says why and lists the columns: fix it and run it"
    " again. Its columns:\n" + columns_help() + "\n"
)


class PlanObservationsHandler:
    """Run ``plan_observations``: each plan's ``facts``, then one observation each from ``tasks`` (the plan
    observer), at most ``max_concurrent`` at a time, all within ``tool_timeout_seconds``."""

    def __init__(
        self,
        facts: PlanFacts,
        tasks: LlmAgentTasks,
        tool_timeout_seconds: float,
        max_concurrent: int = MAX_CONCURRENT,
    ) -> None:
        self._facts = facts
        self._tasks = tasks
        self._tool_timeout_seconds = tool_timeout_seconds
        self._max_concurrent = max_concurrent

    async def __call__(
        self, arguments: Mapping[str, Any], context: ToolContext
    ) -> Mapping[str, Any] | ToolFailure:
        plan_ids = list(arguments["plan_ids"])
        try:
            read = await self._facts(context.owner, plan_ids)
        except KhaiError as error:
            info = error.info
            return ToolFailure(
                kind=ToolFailureKind.TOOL_ERROR, message=info.message, details={"error": info.to_dict()}
            )
        request = _request(context, arguments.get("focus"))
        waves = math.ceil(len(plan_ids) / self._max_concurrent)
        share = DEADLINE_SHARE * self._tool_timeout_seconds / waves
        tasks = replace(self._tasks, timeout_seconds=min(self._tasks.timeout_seconds, share))
        limit = asyncio.Semaphore(self._max_concurrent)

        async def observe(entry: Mapping[str, Any]) -> dict[str, str]:
            plan_id = entry["plan_id"]
            if not entry["found"]:
                return {
                    "plan_id": plan_id,
                    "observation": MISSING.format(plan_id=plan_id),
                    "source": "missing",
                }
            task = AgentTask(
                name=TASK_NAME,
                request={**request, "plan": entry["facts"]},
                result_schema=OBSERVATION_SCHEMA,
                default={"observation": fallback_observation(entry["facts"])},
            )
            async with limit:
                outcome = await tasks.answer(task)
            source = "model" if outcome.answered_by is AnsweredBy.AGENT else "facts"
            return {
                "plan_id": plan_id,
                "observation": outcome.result["observation"].strip(),
                "source": source,
            }

        observations = await asyncio.gather(*(observe(entry) for entry in read["plans"]))
        return {"observations": list(observations)}


def plan_observations_binding(
    facts: PlanFacts,
    tool_timeout_seconds: float,
    llm: LLMPort,
    model: AgentModelConfig,
    timeout_seconds: float,
    telemetry: TelemetryRecorder | None = None,
    retries: RetryPolicy | None = None,
) -> BoundTool:
    """The ``plan_observations`` tool as a registry binding: how it reads the plans' ``facts``, and the model
    (``llm``, ``model``) that writes each observation within ``timeout_seconds`` (bounded by the tool's
    deadline, ``tool_timeout_seconds``), its rate-limited calls retried as ``retries`` says. It only reads."""
    tasks = LlmAgentTasks(
        llm,
        model,
        agent_instructions(PLAN_OBSERVER),
        timeout_seconds,
        telemetry=telemetry,
        retries=retries if retries is not None else RetryPolicy(),
        purpose="plan_observation",
    )
    definition = ToolDefinition(
        name=PLAN_OBSERVATIONS_TOOL.name,
        version=PLAN_OBSERVATIONS_TOOL.version,
        description=(
            "Observe past plans: for each plan id (from plan_search), the model reads the plan's "
            "configuration and results (its plan.json, report.json and model card) and writes how it ran, "
            "what came of it and what it shows for the user's request. Returns one observation per plan, "
            "in order."
        ),
        input_schema=INPUT_SCHEMA,
    )
    return BoundTool(
        definition=definition,
        handler=PlanObservationsHandler(facts, tasks, tool_timeout_seconds),
        effect=ToolEffect.READ_ONLY,
        max_output_bytes=MAX_OUTPUT_BYTES,
    )


def fallback_observation(facts: Mapping[str, Any]) -> str:
    """An observation of a plan from its facts (``plan_index.plan_facts``) alone, for when the model does
    not write one: how it ran, then what came of it."""
    workflow = facts.get("workflow") or {}
    methods = facts.get("methods") or {}
    scope = f"{workflow['scope']} " if workflow.get("scope") else ""
    ran = [
        f"{scope}Plan {facts['plan_id']} ran {workflow.get('title') or workflow.get('id') or 'its workflow'}"
    ]
    if facts.get("teacher"):
        ran.append(f" with the teacher {facts['teacher']}")
    if facts.get("gpu_type"):
        ran.append(f" on {facts['gpu_type']}")
    ran.append(".")
    for module, label in (("gap_analysis", "Gap analysis"), ("mining", "Mining")):
        method = methods.get(module) or {}
        if method.get("name"):
            ran.append(f" {label}: {method['name']}{_method_details(method)}.")
    datasets = facts.get("datasets")
    if isinstance(datasets, Mapping) and datasets:
        shown = "; ".join(f"{role} {_location(where)}" for role, where in datasets.items())
        ran.append(f" Datasets: {shown}.")
    if facts.get("answers"):
        shown = "; ".join(f"{name} {plain(answer)}" for name, answer in by_path(facts["answers"]))
        ran.append(f" The user's answers: {shown}.")
    return f"{''.join(ran)}\n\n{_outcome_text(facts)}"


def _method_details(method: Mapping[str, Any]) -> str:
    vlm = method.get("vlm") or {}
    params = method.get("params") or {}
    shown = [f"VLM {vlm['model']}"] if isinstance(vlm, Mapping) and vlm.get("model") else []
    shown += [
        f"{name} {params[name]}"
        for name in ("top_k", "max_samples", "similarity_threshold")
        if isinstance(params, Mapping) and name in params
    ]
    return f" ({', '.join(shown)})" if shown else ""


def _location(where: Any) -> str:
    if isinstance(where, Mapping):
        return str(where.get("uri") or where.get("path") or where)
    return str(where)


def _outcome_text(facts: Mapping[str, Any]) -> str:
    kpi = facts.get("kpi") or {}
    results = facts.get("results") or {}
    parts = [f"It is {facts.get('status')}"]
    if results.get("stop_case"):
        parts.append(f" (stopped: {results['stop_case']})")
    parts.append(".")
    if kpi.get("metric"):
        scores = f"{_number(kpi.get('baseline'))} -> {_number(kpi.get('value'))}"
        change = kpi.get("absolute_change")
        if isinstance(change, (int, float)):
            relative = kpi.get("relative_change")
            scores += (
                f" ({change:+.3f}"
                + (f", {relative:+.1%}" if isinstance(relative, (int, float)) else "")
                + ")"
            )
        parts.append(f" {kpi['metric']} on the tuning set: {scores}")
        if kpi.get("target") is not None:
            met = {True: "met", False: "not met"}.get(kpi.get("target_met"), "not judged")
            parts.append(f", target {kpi['target']} {met}")
        parts.append(".")
    if results.get("round_count"):
        parts.append(f" {results['round_count']} rounds.")
    if isinstance(results.get("gpu_hours_used"), (int, float)):
        parts.append(f" {results['gpu_hours_used']:.2f} GPU-hours used.")
    causes = [cause.get("name") for cause in results.get("root_causes") or [] if cause.get("name")]
    if causes:
        parts.append(f" Root causes: {', '.join(causes)}.")
    if made := (results.get("outcome") or {}).get("results"):
        shown = "; ".join(f"{name}: {result_text(one)}" for name, one in made.items())
        parts.append(f" Results: {shown}.")
    parts.append(" (Written from the plan's recorded facts: the model did not write this observation.)")
    return "".join(parts)


def _number(value: Any) -> str:
    return f"{value:.3f}" if isinstance(value, (int, float)) else "n/a"


def _request(context: ToolContext, focus: str | None) -> dict[str, str]:
    """What the observations answer: the user's words in this turn (the latest of
    ``context.user_prompts``), the question Intake handed the Feedback agent and the agent's ``focus``,
    each when there is one."""
    request = {}
    if context.user_prompts:
        request["user_request"] = str(context.user_prompts[-1].get("text", ""))
    question = (context.handoff or {}).get("question")
    if isinstance(question, str):
        request["question"] = question
    if focus:
        request["focus"] = focus
    return request


__all__ = [
    "HISTORY_RULES",
    "MAX_PLANS",
    "MISSING",
    "PLAN_OBSERVATIONS_TOOL",
    "PlanFacts",
    "PlanObservationsHandler",
    "fallback_observation",
    "plan_observations_binding",
]
