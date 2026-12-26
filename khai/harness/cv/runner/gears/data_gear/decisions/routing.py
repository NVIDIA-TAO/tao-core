# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routing policy: map ranked failures to explicitly registered enhancer proposals (decision point
``routing``).

This is the Gap Analysis -> Routing contract. Routing proposes; it never invokes an enhancer or launches
a job. When the run's answerer decides (``ask``), the router always parks the step on a ``routing``
decision (``DecisionRequired``) whose answer routes each reported kind down one of the paths the
request configures (``paths``: the fix each path applies); otherwise unrouted kinds end in
``needs_review`` and stop the loop.

Each failure kind goes down one of three paths (``PATHS``, named by their step / operation): mining &
filtering (``mine``), mining & augmentation (``augment``) and data generation (``generate``); each path's
output is then auto-labelled and verified. The coded default (``default_routes``) sends every kind down
the first path the workflow configures, in that order; Astra may answer another configured path per kind
(``check_routes``). Today the route step's rules name the mining component only; augmentation is not
built yet (building a workflow with its steps fails).

A round with a generate step asks the root-cause ledger's advice (``advice``), the per-cause suggestions the
gap analysis' router (its LLM) wrote: the failures of the causes advised ``generate`` that the generator can
make go to the generator (``deft.routing.round_choice``), every other failure keeps its explicit routing above
(to mining), so a round may mine and generate. The result's ``choice`` names the steps that got failures, with
the generated causes' share and the reason.
"""

from copy import deepcopy

from khai.core.cv.schema import ComponentDescriptor, kind_schemas
from khai.core.cv.schema.components import ComponentSchemas
from khai.core.cv.schema.decisions import RoutingDecision
from khai.core.cv.vocab import (
    COMPONENT_VERSION,
    ComponentId,
    ComponentKind,
    DecisionPoint,
    ErrorCode,
    Operation,
)
from khai.harness.cv.deft.routing import check_routing, route_by_kind, with_advice
from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.cv.errors import DecisionAsk, fail
from khai.harness.cv.runner.gears.common.decisions.parking import Question, decide

# Mining & filtering, mining & augmentation, generation
PATHS = (Operation.MINE, Operation.AUGMENT, Operation.GENERATE)
QUESTION = (
    "Gap analysis found failure kinds no rule routes: {kinds}. Route each down one of the configured "
    "paths ({paths})."
)


def default_routes(kinds, paths):
    """The coded answer: every failure kind down the first of ``paths`` (the workflow's configured
    paths, in ``PATHS`` order).
    """
    if not paths:
        fail(ErrorCode.INVALID_WORKFLOW, "Routing needs a path: mine, augment or generate in the round")
    return {kind: paths[0].value for kind in kinds}


def check_routes(answer, kinds, paths):
    """An answer to ``routing`` (``RoutingDecision``): every failure kind routed, each down a
    configured path.
    """
    RoutingDecision.check(answer, "routing answer")
    routes = answer["routes"]
    if set(routes) != set(kinds):
        fail(
            ErrorCode.INVALID_ARGUMENTS,
            f"A routing answer routes every failure kind exactly: {sorted(kinds)}",
        )
    wrong = {kind: path for kind, path in routes.items() if path not in {p.value for p in paths}}
    if wrong:
        fail(
            ErrorCode.INVALID_ARGUMENTS,
            f"Routes outside the configured paths {[p.value for p in paths]}: {wrong}",
        )
    return routes


def configured_paths(request):
    """The paths a routing request configures (``paths``), in ``PATHS`` order."""
    return tuple(path for path in PATHS if path.value in request.get("paths", {}))


def gap_shares(report):
    """``[{kind, share}]``: each failure kind's share of the report's affected samples (largest
    first).
    """
    counts = {}
    for failure in report["failures"]:
        counts[failure["kind"]] = counts.get(failure["kind"], 0) + failure["affected_count"]
    total = sum(counts.values())
    if not total:
        return []
    largest_first = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [{"kind": kind, "share": count / total} for kind, count in largest_first]


def routing_schema(kinds, paths):
    """The exact answer schema of a ``routing`` decision: every one of ``kinds`` routed down one of
    ``paths``.
    """
    routes = {
        "type": "object",
        "required": list(kinds),
        "additionalProperties": False,
        "properties": {kind: {"enum": [path.value for path in paths]} for kind in kinds},
    }
    return {
        "type": "object",
        "required": ["schema_version", "routes"],
        "additionalProperties": False,
        "properties": {
            "schema_version": {"const": SCHEMA_VERSION},
            "rationale": {"type": "string"},
            "routes": routes,
        },
    }


def route_failures(report, rules, registry, kinds=None):
    """The routing result of a proxy gap ``report`` under ``rules`` (failure kind -> ``{component_id,
    version, configuration}``): each failure, by rank, proposed to its kind's enhancer or marked for
    review when no rule names its kind; status ``needs_review``, ``proposed`` or ``no_action`` (no
    failure). With ``kinds``, failures of other kinds are left out: no decision, so nothing reviews or
    mines them, and ``no_action`` when none of those kinds failed. The report digest stays the whole
    report's.

    ``ValueError`` when a rule names no registered enhancer at that version or one that does not serve
    the report's task, when the report is not proxy evidence, or when its failure counts disagree. A
    failure may list fewer ``sample_ids`` than its ``affected_count`` (an analyzer can keep a sample
    of a large group), never more.
    """
    check_routing(report, rules)
    catalog = {(c["id"], c["version"]): c for c in registry.list()}
    for rule in rules.values():
        component = catalog.get((rule["component_id"], rule["version"]))
        if component is None or component["kind"] != ComponentKind.ENHANCER:
            raise ValueError("routing rules must name a registered enhancer and exact version")
        if component["task_profiles"] and report["task_profile"] not in component["task_profiles"]:
            raise ValueError("routing component does not support the report task")
    return route_by_kind(report, rules, kinds)


def advised(result, request, registry, ledger):
    """``result`` (the explicit routing) with the round's choice (``round_choice``): the failures the round
    generates for go to the request's generate path and every other failure keeps its explicit route (to
    mining), so a round may do both; ``choice.actions`` names the steps that got failures. ``ledger``: the
    root-cause ledger, or None. ``ValueError`` when the round generates and the generate path names no
    registered generator at that version."""
    generator = request.get("paths", {}).get(Operation.GENERATE.value)
    routed = with_advice(result, request["report"], ledger, request["advice"]["groups"], generator)
    if Operation.GENERATE.value in routed["choice"]["actions"]:
        catalog = {(c["id"], c["version"]): c for c in registry.list()}
        component = catalog.get((generator["component_id"], generator["version"]))
        if component is None or component["kind"] != ComponentKind.GENERATOR:
            raise ValueError("the generate path must name a registered generator and exact version")
    return routed


def router_schemas() -> ComponentSchemas:
    """The routing kind's schemas, its request with ``ask`` (the run's answerer decides: park on a
    ``routing`` decision), ``only_kinds`` (route only the failures of those kinds) and ``advice`` (the
    round generates for the causes the report's root-cause ledger advises generating and mines the other
    failures; ``groups``: the failure groups the generator can make).
    """
    inputs, outputs = kind_schemas(ComponentKind.ROUTING)
    inputs = deepcopy(inputs)
    inputs["properties"]["ask"] = {"type": "boolean"}
    inputs["properties"]["only_kinds"] = {
        "type": "array",
        "items": {"type": "string", "minLength": 1},
        "minItems": 1,
        "uniqueItems": True,
    }
    inputs["properties"]["advice"] = {
        "type": "object",
        "required": ["groups"],
        "additionalProperties": False,
        "properties": {
            "groups": {"type": "array", "items": {"type": "string", "minLength": 1}, "uniqueItems": True}
        },
    }
    return ComponentSchemas(inputs, outputs)


class FailureRouter:
    """The router: with ``ask`` off, the explicit routing (unrouted kinds end in ``needs_review``);
    with ``ask`` on it parks on a ``routing`` decision (the configured rules' routes are the
    recommendation), and the answer routes every reported kind down the configured paths. With
    ``only_kinds``, only failures of those kinds are routed or asked about; when none of them failed,
    nothing is asked (``no_action``).
    """

    descriptor = ComponentDescriptor(
        id=ComponentId.FAILURE_ROUTER,
        version=COMPONENT_VERSION,
        kind=ComponentKind.ROUTING,
        description="Map observed failures to enhancer proposals; asks when the run's answerer decides.",
    )
    schemas = router_schemas()

    def __init__(self, registry):
        self.registry = registry

    def _asked(self, request, report):
        """The routing ``Question`` over every reported kind (of ``only_kinds``, when given) and the
        configured paths."""
        kinds = _routed_kinds(request, report)
        paths = configured_paths(request)
        recommended = {"schema_version": SCHEMA_VERSION, "routes": default_routes(kinds, paths)}
        ask = DecisionAsk(
            DecisionPoint.ROUTING.value,
            routing_schema(kinds, paths),
            recommended,
            {"gaps": gap_shares(report)},
        )
        text = QUESTION.format(kinds=", ".join(kinds), paths=", ".join(p.value for p in paths))

        def within(answer):
            routes = check_routes(answer, kinds, paths)
            rules = {**request["rules"], **{k: deepcopy(request["paths"][p]) for k, p in routes.items()}}
            return route_failures(report, rules, self.registry, request.get("only_kinds"))

        return Question(text, ask, within)

    def invoke_with_context(self, request, context):
        """Explicit routing, with the round's choice when the request asks the ledger's ``advice``; when
        the request asks, a parked ``routing`` decision then the answer's (nothing is asked when no failure
        of ``only_kinds`` is reported)."""
        report, only = request["report"], request.get("only_kinds")
        if context.decision is None and (not request.get("ask") or not _routed_kinds(request, report)):
            result = route_failures(report, request["rules"], self.registry, only)
            if "advice" not in request:
                return result
            reference = (report.get("provenance") or {}).get("ledger")
            ledger = None if reference is None else context.artifacts.read_json(reference)
            return advised(result, request, self.registry, ledger)
        return decide(request, context, self._asked(request, report))


def _routed_kinds(request, report):
    """The reported failure kinds the request routes: all of them, or those of ``only_kinds``."""
    only = request.get("only_kinds")
    return sorted({f["kind"] for f in report["failures"] if only is None or f["kind"] in only})
