# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Workflow segments: the plan supervisor's unit of work, checked and compiled for the runner engine.

The supervisor writes a segment (the baseline, then one round, and so on): a short list of steps, each an
``op`` (one khai-op operation, run as a Job) or a ``builtin`` (a host step that carries a guarantee).
``check`` lists every problem with a segment against what the plan allows (``Envelope``) and the segments
that ran before it (``Done``); ``compile_segment`` turns a valid one into a ``StepGraph`` that
``runner.engine.Runner`` runs straight through, stopping at the first failure; ``summary`` is the
supervisor's wake message when it ends.

A step's inputs name values only through references, never host paths:

- ``@<step>``: an earlier step of the segment (a runner link);
- ``@<segment>.<step>``: a step of an earlier segment (its saved result, fixed when the segment compiles);
- ``@start``: the plan's start checkpoint; ``@best``: the kept checkpoint and ``@best.eval`` its
  evaluation; ``@trained``: every sample trained on so far; ``@generated``: every synthetic set made so far;
- ``role:<name>``: a staged data role. ``role:benchmark`` is refused: the sealed benchmark is scored
  only after the freeze.

Each reference resolves to the part of its source a consumer needs (``INPUTS``): ``@train`` as a
checkpoint is the train result's ``checkpoint``. A train step's ``selection`` list compiles to the runner's
accumulate steps (``<train>-selection``), so the train Job gets one selection of every row it trains on.
A mine step compiles to the failure router (``<mine>-route``), which sends every failure group of the gap
report to mining as the old route step did, then the mine Job, which searches the pool from the routed
groups' queries only. A generate step on the same report shares that router, which then splits the round's
failures with the gap analysis' root-cause ledger (the failure router's ``round_choice``): the failures of
the causes the ledger advised generating that the generator can make go to the generator when one is
configured, every other failure to mining, so a round may do both. A step that gets no failure returns an
empty result. A train step's ``generated`` list gives it the synthetic sets beside its selection.
"""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from khai.core.cv.vocab import (
    COMPONENT_VERSION,
    ComponentId,
    Method,
    Module,
    Operation,
    Role,
    RoutingStatus,
    RunState,
    StepState,
    StopCause,
    operation_component,
)
from khai.harness.cv.runner.engine.graph import is_link, output_of, stop_when, value_at
from khai.harness.cv.runner.operations import mask_secrets

SCHEMA_VERSION = 1
SEGMENT_NAME = re.compile(r"^[a-z][a-z0-9-]{0,31}$")
STEP_ID = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
MAX_STEPS = 32

OPS = ("evaluate", "analyze", "mine", "generate", "train")  # the op steps built so far
BUILTINS = ("keep_best",)  # the builtin steps built so far
# the method module each op runs
OP_MODULES = {"analyze": Module.GAP_ANALYSIS, "mine": Module.MINING, "generate": Module.SYNTHETIC}
PLANNED_BUILTINS = ("freeze", "benchmark_score")  # in the design, not built yet
# The inputs each step kind takes: input -> {source kind -> the path of the value in the source's
# result}. ``start``, ``best``, ``best.eval`` and ``trained`` are the plan's own references.
INPUTS = {
    "evaluate": {
        "checkpoint": {"train": ["checkpoint"], "keep_best": ["checkpoint"], "start": [], "best": []},
        "dataset": {"role": []},
    },
    "analyze": {
        "evaluation": {
            "evaluate": ["analysis_request"],
            "keep_best": ["evaluation", "analysis_request"],
            "best.eval": ["analysis_request"],
        }
    },
    "mine": {
        "report": {"analyze": []},  # the whole analysis: the router reads it, the Job its report
        "pool": {"role": []},
        "checkpoint": {"train": ["checkpoint"], "keep_best": ["checkpoint"], "start": [], "best": []},
        "exclude": {"trained": ["sample_ids"]},
    },
    "generate": {"report": {"analyze": []}},  # the whole analysis: the router reads it and its ledger
    "train": {
        "checkpoint": {"train": ["checkpoint"], "keep_best": ["checkpoint"], "start": [], "best": []},
        "selection": {"mine": [], "trained": []},
        "training": {"role": []},  # a training set the user gave, instead of a selection
        "generated": {"generate": [], "generated": []},  # synthetic sets, trained on beside the selection
        "validation": {"role": []},
    },
    "keep_best": {"candidate": {"evaluate": []}},
}
REQUIRED = {
    "evaluate": ("checkpoint", "dataset"),
    "analyze": ("evaluation",),
    "mine": ("report", "pool"),
    "generate": ("report",),
    "train": ("checkpoint",),  # and one of selection or training
    "keep_best": ("candidate",),
}
ROLES = {
    ("evaluate", "dataset"): Role.PROXY,
    ("mine", "pool"): Role.MINING_POOL,
    ("train", "training"): Role.TRAINING,
    ("train", "validation"): Role.PROXY,
}
TRAIN_PARAMS = ("epochs", "hyperparameters")
PLAN_REFERENCES = ("start", "best", "best.eval", "trained", "generated")


class SegmentError(ValueError):
    """A segment the engine refuses; ``problems`` lists every reason."""

    def __init__(self, problems: Sequence[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = list(problems)


@dataclass(frozen=True)
class Envelope:
    """What the approved plan lets a segment do, and the values its steps build on.

    ``model`` is the bound model (its operations are ``<op>.<model>``) and ``analyzer`` its gap analyzer's
    component id. ``roles`` maps each staged data role to its Ref; ``start`` is the start checkpoint's Ref
    and ``kpi`` the resolved KPI. ``mining`` is the site's mine configuration, which a mine step's params
    override. ``ops`` are the op and builtin kinds the plan allows, ``rounds`` its round limit, and
    ``disjoint`` whether its roles passed ``check_disjoint`` (mine and train need it). ``epochs``: whether
    the model's trainer takes an epoch count. ``methods``: the plan's method name by module.
    ``pool_rows``: the mining pool's row count (None when staging did not record it), from which an
    analysis learns the share of the pool trained on. ``generator``: whether the plan's synthetic method
    has its endpoints (``/model sdg``), and ``sdg_groups`` the failure groups it can make.
    """

    model: str
    analyzer: str
    roles: Mapping[str, Any]
    start: Mapping[str, Any]
    kpi: Mapping[str, Any]
    mining: Mapping[str, Any]
    failure_kinds: tuple[str, ...] = ()
    ops: frozenset[str] = frozenset((*OPS, *BUILTINS))
    rounds: int = 1
    disjoint: bool = False
    epochs: bool = True
    methods: Mapping[str, str] = field(default_factory=dict)
    pool_rows: int | None = None
    generator: bool = False
    sdg_groups: tuple[str, ...] = ()


@dataclass(frozen=True)
class Done:
    """A segment that ran: the segment as written and its completed steps' results by graph step id."""

    segment: Mapping[str, Any]
    results: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Compiled:
    """A compiled segment: the runner's graph and the method choices its run uses (``{module: {name,
    params}}``, for ``khai.core.cv.defaults.with_methods``).
    """

    graph: dict[str, Any]
    methods: dict[str, Any]


def best(envelope: Envelope, history: Sequence[Done]) -> dict[str, Any] | None:
    """The kept checkpoint, its evaluation and the step that kept it (``{checkpoint, evaluation, step}``,
    the step as ``<segment>.<step>``): the last keep_best result, else the first proxy evaluation of the
    start checkpoint (the baseline); None before the baseline.
    """
    kept = None
    for done in history:
        for step in done.segment["steps"]:
            result = done.results.get(step["id"])
            if result is None:
                continue
            evidence = f"{done.segment['segment']}.{step['id']}"
            if step.get("builtin") == "keep_best":
                kept = {
                    "checkpoint": result["checkpoint"],
                    "evaluation": result["evaluation"],
                    "step": evidence,
                }
            elif kept is None and step.get("op") == "evaluate" and step["in"].get("checkpoint") == "@start":
                kept = {"checkpoint": dict(envelope.start), "evaluation": result, "step": evidence}
    return kept


# A round's last step of each kind, by the step id ``runner.report.iteration_records`` reads it under.
ROUND_STEPS = {
    "analyze": "gap",
    "mine": "select",
    "generate": "generate",
    "train": "train",
    "evaluate": "evaluate",
    "keep_best": "best",
}


def round_results(envelope: Envelope, history: Sequence[Done]) -> tuple[dict[str, Any], list[str]]:
    """The plan's rounds as ``runner.report.iteration_records`` reads a fixed DEFT workflow's results, and
    the names of their segments in order: every segment whose train step completed is round ``N`` (1, 2…
    in order), its last step of each kind under ``i<N>_<kind>`` (``ROUND_STEPS``), what its train step
    trained on under ``i<N>_train_accumulate`` and how its router split the failures between mining and
    generating under ``i<N>_route``. ``baseline`` is the evaluation kept before round 1; a
    round without keep_best keeps that of before it (``i<N>_best``), which the next round starts from.
    """
    results: dict[str, Any] = {}
    names: list[str] = []
    for index, done in enumerate(history):
        steps = done.segment["steps"]
        if not any(step.get("op") == "train" and step["id"] in done.results for step in steps):
            continue
        names.append(done.segment["segment"])
        number = len(names)
        before = (best(envelope, history[:index]) or {}).get("evaluation") or {}
        if number == 1:
            results["baseline"] = before
        for step in steps:
            kind = ROUND_STEPS.get(step.get("op") or step.get("builtin"))
            if kind is None or step["id"] not in done.results:
                continue
            results[f"i{number}_{kind}"] = done.results[step["id"]]
            if kind == "train":
                results[f"i{number}_train_accumulate"] = done.results.get(f"{step['id']}-selection") or {}
        for key, result in done.results.items():  # how the router split the failures
            if key.endswith("-route") and isinstance(result, Mapping) and result.get("choice"):
                results[f"i{number}_route"] = result
        results.setdefault(f"i{number}_best", {"evaluation": before})
    return results, names


def last_trained(history: Sequence[Done]) -> dict[str, Any] | None:
    """The last completed train step's checkpoint, its last evaluation (an evaluate step of that checkpoint;
    empty without one) and the step that gives it (``{checkpoint, evaluation, step}``, as ``best``), what a
    plan that judges nothing keeps; None before any training."""
    kept = None
    for done in history:
        for step in done.segment["steps"]:
            result = done.results.get(step["id"])
            if not isinstance(result, Mapping):
                continue
            evidence = f"{done.segment['segment']}.{step['id']}"
            if step.get("op") == "train":
                kept = {"checkpoint": result["checkpoint"], "evaluation": {}, "step": evidence}
            elif step.get("op") == "evaluate" and kept is not None:
                evaluated = ((result.get("provenance") or {}).get("checkpoint") or {}).get("sha256")
                if evaluated == kept["checkpoint"].get("sha256"):
                    kept = {**kept, "evaluation": result, "step": evidence}
    return kept


def trained(history: Sequence[Done]) -> dict[str, Any] | None:
    """The selection the last completed train step trained on (every sample trained so far), or None."""
    selection = None
    for done in history:
        for step in done.segment["steps"]:
            if step.get("op") == "train" and step["id"] in done.results:
                selection = done.results.get(f"{step['id']}-selection", selection)
    return selection


def generated(history: Sequence[Done]) -> list[dict[str, Any]]:
    """Every synthetic set the plan made so far: each completed generate step's result that made rows."""
    sets = []
    for done in history:
        for step in done.segment["steps"]:
            result = done.results.get(step["id"])
            if step.get("op") == "generate" and isinstance(result, Mapping) and result.get("count"):
                sets.append(result)
    return sets


def previous_ledger(history: Sequence[Done]) -> dict[str, Any] | None:
    """The root-cause ledger the plan's last completed round analysis wrote (its result's
    ``provenance.ledger``), or None. Only a DEFT round's (a segment with a ``round``) counts: another
    segment's analysis starts its own ledger, which no round continues."""
    ledger = None
    for done in history:
        if type(done.segment.get("round")) is not int:
            continue
        for step in done.segment["steps"]:
            result = done.results.get(step["id"])
            if step.get("op") == "analyze" and isinstance(result, Mapping):
                ledger = (result.get("provenance") or {}).get("ledger", ledger)
    return ledger


def check(segment: Any, envelope: Envelope, history: Sequence[Done] = ()) -> list[str]:
    """Every problem with ``segment`` (an empty list when it compiles)."""
    try:
        _Compiler(segment, envelope, history).compile()
    except SegmentError as error:
        return error.problems
    return []


def compile_segment(segment: Any, envelope: Envelope, history: Sequence[Done] = ()) -> Compiled:
    """The runner graph of a valid segment; ``SegmentError`` listing every problem otherwise."""
    return _Compiler(segment, envelope, history).compile()


class _Compiler:
    """One segment's compilation: problems are collected, so the supervisor sees them all at once."""

    def __init__(self, segment: Any, envelope: Envelope, history: Sequence[Done]) -> None:
        self.segment, self.envelope, self.history = segment, envelope, history
        self.problems: list[str] = []
        self.kinds: dict[str, str] = {}  # the segment's steps so far: id -> kind
        self.analyzed: dict[str, Any] = {}  # each analyze step's evaluation reference, by step id
        self.routes: dict[str, dict[str, Any]] = {}  # the router of each report reference, shared
        self.steps: list[dict[str, Any]] = []
        self.methods: dict[str, Any] = {}

    def compile(self) -> Compiled:
        """The compiled segment, or ``SegmentError``."""
        steps = self._shape()
        for step in steps:
            self._step(step)
        if self.problems:
            raise SegmentError(self.problems)
        graph = {"schema_version": SCHEMA_VERSION, "steps": self.steps}
        return Compiled(graph, self.methods)

    # --- the segment's shape

    def _shape(self) -> list[Mapping[str, Any]]:
        """The segment's steps after its name, round and step list are checked; [] when unusable."""
        segment = self.segment
        if not isinstance(segment, Mapping):
            raise SegmentError(["a segment is a JSON object with segment, steps and an optional round"])
        unknown = set(segment) - {"segment", "round", "steps"}
        if unknown:
            self.problems.append(f"unknown segment fields: {', '.join(sorted(unknown))}")
        name = segment.get("segment")
        if not isinstance(name, str) or not SEGMENT_NAME.match(name):
            self.problems.append("segment must be a name like baseline or round-2 (a-z, 0-9 and -)")
        elif name.split("-")[0] in ("start", "best", "trained"):
            self.problems.append(f"segment {name}: start, best and trained name the plan's own references")
        elif name in {done.segment["segment"] for done in self.history}:
            self.problems.append(f"segment {name} already ran; give a retry a new name, such as {name}b")
        number = segment.get("round")
        if number is not None and (type(number) is not int or number < 1):
            self.problems.append("round must be a whole number from 1")
        elif number is not None and number > self.envelope.rounds:
            self.problems.append(f"round {number} is past the plan's limit of {self.envelope.rounds} rounds")
        steps = segment.get("steps")
        if not isinstance(steps, list) or not steps:
            self.problems.append("steps must be a non-empty list")
            return []
        if len(steps) > MAX_STEPS:
            self.problems.append(f"a segment has at most {MAX_STEPS} steps")
        return steps

    def _step(self, step: Any) -> None:
        """Compile one step, or record why it cannot run."""
        if not isinstance(step, Mapping):
            self.problems.append("each step is a JSON object")
            return
        key = step.get("id")
        if not isinstance(key, str) or not STEP_ID.match(key):
            self.problems.append(f"step id {key!r} must be like gap or train_2 (a-z, 0-9 and _)")
            return
        if key in self.kinds:
            self.problems.append(f"step id {key} is used twice")
            return
        kind = self._kind(key, step)
        if kind is None:
            return
        unknown = set(step) - {"id", "op", "builtin", "method", "in", "params"}
        if unknown:
            self.problems.append(f"{key}: unknown fields {', '.join(sorted(unknown))}")
        given = step.get("in", {})
        if not isinstance(given, Mapping):
            self.problems.append(f"{key}: in must be an object of inputs")
            return
        params = step.get("params", {})
        if not isinstance(params, Mapping):
            self.problems.append(f"{key}: params must be an object")
            return
        for name in set(given) - set(INPUTS[kind]):
            self.problems.append(f"{key}: {kind} takes no input {name} (it takes {', '.join(INPUTS[kind])})")
        for name in REQUIRED[kind]:
            if name not in given:
                self.problems.append(f"{key}: {kind} needs the input {name}")
        if kind in ("mine", "train") and not self.envelope.disjoint:
            self.problems.append(f"{key}: the plan's data roles have not passed check_disjoint")
        before = len(self.problems)
        build = getattr(self, f"_{kind}")
        graph_step = build(key, step, given, params)
        self.kinds[key] = kind
        if graph_step is not None and len(self.problems) == before:
            self.steps.append(graph_step)

    def _kind(self, key: str, step: Mapping[str, Any]) -> str | None:
        """The step's kind (an op or builtin name) when the plan allows it."""
        op, builtin = step.get("op"), step.get("builtin")
        if (op is None) == (builtin is None):
            self.problems.append(f"{key}: give exactly one of op or builtin")
            return None
        kind = op if op is not None else builtin
        if builtin is not None and builtin in PLANNED_BUILTINS:
            self.problems.append(f"{key}: builtin {builtin} is not built yet")
            return None
        if kind not in (OPS if op is not None else BUILTINS):
            known = ", ".join(OPS if op is not None else BUILTINS)
            self.problems.append(
                f"{key}: unknown {'op' if op is not None else 'builtin'} {kind} (known: {known})"
            )
            return None
        if kind not in self.envelope.ops:
            self.problems.append(f"{key}: the approved plan does not allow {kind}")
            return None
        if step.get("method") is not None and kind not in ("analyze", "mine", "generate"):
            self.problems.append(f"{key}: only analyze, mine and generate steps take a method")
        return kind

    # --- references

    def _value(self, key: str, kind: str, name: str, reference: Any) -> Any:
        """The value of input ``name``: a runner link to a step of the segment, or a literal."""
        sources = INPUTS[kind][name]
        if not isinstance(reference, str):
            self.problems.append(f"{key}.{name}: give a reference such as @train or role:proxy")
            return None
        if reference.startswith("role:"):
            return self._role(key, kind, name, reference[5:])
        if not reference.startswith("@"):
            self.problems.append(f"{key}.{name}: {reference!r} is not a reference (@step, @start, role:...)")
            return None
        target = reference[1:]
        if target in PLAN_REFERENCES:
            return self._plan_value(key, name, target, sources)
        if "." in target:
            return self._earlier(key, name, target, sources)
        if target not in self.kinds:
            self.problems.append(f"{key}.{name}: {reference} names no earlier step of this segment")
            return None
        source = self.kinds[target]
        if source not in sources:
            self.problems.append(
                f"{key}.{name}: {reference} is a {source} step; {name} takes {_kinds(sources)}"
            )
            return None
        return output_of(target, *sources[source])

    def _role(self, key: str, kind: str, name: str, role: str) -> Any:
        """A staged role's Ref, where the input takes that role."""
        if role == Role.BENCHMARK:
            self.problems.append(
                f"{key}.{name}: the sealed benchmark is scored only by benchmark_score, after freeze"
            )
            return None
        wanted = ROLES.get((kind, name))
        if wanted is None or role != wanted:
            self.problems.append(f"{key}.{name}: takes {f'role:{wanted}' if wanted else 'no data role'}")
            return None
        return self._staged(key, role)

    def _staged(self, key: str, role: str) -> Any:
        """A staged role's Ref, or None when the plan staged no such role."""
        if role not in self.envelope.roles:
            self.problems.append(f"{key}: the plan has no staged {role} role")
            return None
        return dict(self.envelope.roles[role])

    def _plan_value(self, key: str, name: str, target: str, sources: Mapping[str, list]) -> Any:
        """``@start``, ``@best``, ``@best.eval`` or ``@trained`` as this input needs it."""
        if target not in sources:
            self.problems.append(f"{key}.{name}: @{target} does not fit; {name} takes {_kinds(sources)}")
            return None
        if target == "start":
            return dict(self.envelope.start)
        if target == "trained":
            selection = trained(self.history)
            if selection is None:
                self.problems.append(f"{key}.{name}: nothing has been trained yet, so @trained is empty")
                return None
            return value_at(selection, sources[target])
        if target == "generated":
            return [value_at(item, sources[target]) for item in generated(self.history)]
        kept = best(self.envelope, self.history)
        if kept is None:
            self.problems.append(
                f"{key}.{name}: @{target} needs a baseline: evaluate @start on role:proxy first"
            )
            return None
        value = kept["checkpoint"] if target == "best" else kept["evaluation"]
        return value_at(value, sources[target])

    def _earlier(self, key: str, name: str, target: str, sources: Mapping[str, list]) -> Any:
        """``@<segment>.<step>``: that step's saved result, as this input needs it."""
        segment_name, step_id = target.split(".", 1)
        for done in self.history:
            if done.segment["segment"] != segment_name:
                continue
            step = next((s for s in done.segment["steps"] if s["id"] == step_id), None)
            if step is None or step_id not in done.results:
                self.problems.append(f"{key}.{name}: @{target} has no completed result")
                return None
            source = step.get("op") or step.get("builtin")
            if source not in sources:
                self.problems.append(
                    f"{key}.{name}: @{target} is a {source} step; {name} takes {_kinds(sources)}"
                )
                return None
            return value_at(done.results[step_id], sources[source])
        self.problems.append(f"{key}.{name}: no earlier segment is named {segment_name}")
        return None

    def _inputs(self, key: str, kind: str, given: Mapping[str, Any]) -> dict[str, Any]:
        """Each given input's value (lists for a train step's selection)."""
        values = {}
        for name, reference in given.items():
            if name not in INPUTS[kind]:
                continue
            if kind == "train" and name in ("selection", "generated"):
                items = reference if isinstance(reference, list) else [reference]
                values[name] = [self._value(key, kind, name, item) for item in items]
            else:
                values[name] = self._value(key, kind, name, reference)
        return values

    def _method(self, key: str, module: Module, step: Mapping[str, Any], params: Mapping[str, Any]) -> None:
        """Record a step's method choice for its run; one method per module in a segment."""
        method = step.get("method")
        if method is None:
            return
        choice = {"name": method, "params": dict(params)}
        earlier = self.methods.get(module.value)
        if earlier is not None and earlier != choice:
            self.problems.append(
                f"{key}: a segment uses one {module.value} method; split it into two segments"
            )
        self.methods[module.value] = choice

    # --- steps

    def _evaluate(self, key, step, given, params):
        """A proxy evaluation of a checkpoint (``evaluate.<model>``)."""
        values = self._inputs(key, "evaluate", given)
        if params:
            self.problems.append(f"{key}: evaluate takes no params")
        request = {
            "schema_version": SCHEMA_VERSION,
            "checkpoint": values.get("checkpoint"),
            "dataset": values.get("dataset"),
            "dataset_role": Role.PROXY.value,
        }
        return _graph_step(key, operation_component(Operation.EVALUATE, self.envelope.model), request)

    def _analyze(self, key, step, given, params):
        """Gap analysis of an evaluation's proxy failures (the model's analyzer)."""
        values = self._inputs(key, "analyze", given)
        self._method(key, Module.GAP_ANALYSIS, step, params)
        if params and step.get("method") is None:
            self.problems.append(f"{key}: params need the method they belong to")
        request = values.get("evaluation")
        if request is not None and not isinstance(request, Mapping):
            self.problems.append(f"{key}.evaluation: the evaluation has no analysis request")
        method = step.get("method") or self.envelope.methods.get(Module.GAP_ANALYSIS.value)
        history = self._router_history() if method == Method.ASTRA_ATTRIBUTE else {}
        if isinstance(request, Mapping) and not is_link(request) and history:
            request = {**request, "options": {**(request.get("options") or {}), **history}}
        self.analyzed[key] = given.get("evaluation")
        return _graph_step(key, self.envelope.analyzer, request)

    def _router_history(self) -> dict[str, Any]:
        """What the gap analysis' router needs of the rounds before (its ``options``) in a DEFT round (a
        segment with a ``round``): the round, the share of the mining pool trained on so far (``pool_used``,
        when the pool's size is known) and the ledger the last round's analysis wrote
        (``previous_ledger``). A segment without a round (a baseline, a check) gets none, so its analysis
        never continues or replaces the rounds' ledger. An analysis of a ``@<step>`` evaluation of the same
        segment gets none either: its request is only a link."""
        number = self.segment.get("round")
        if type(number) is not int:
            return {}
        options: dict[str, Any] = {"round": number}
        if self.envelope.pool_rows:
            selection = trained(self.history)
            used = len(selection["sample_ids"]) if selection else 0
            options["pool_used"] = min(1.0, used / self.envelope.pool_rows)
        ledger = previous_ledger(self.history)
        if ledger is not None:
            options["previous_ledger"] = dict(ledger)
        return options

    def _mine(self, key, step, given, params):
        """Mining pool rows near the analyzed failures (``mine.<model>``)."""
        values = self._inputs(key, "mine", given)
        self._method(key, Module.MINING, step, {} if step.get("method") is None else params)
        checkpoint = (
            values.get("checkpoint")
            if "checkpoint" in given
            else self._value(key, "mine", "checkpoint", "@best")
        )
        if "exclude" in given:
            exclude = [values.get("exclude")]
        else:
            selection = trained(self.history)
            exclude = [list(selection["sample_ids"])] if selection else []
        miner = operation_component(Operation.MINE, self.envelope.model)
        configuration = {**self.envelope.mining, **(params if step.get("method") is None else {})}
        analysis = values.get("report")
        router = self._router(key, given.get("report"), analysis)
        mining = {"component_id": miner, "version": COMPONENT_VERSION, "configuration": dict(configuration)}
        router["input"]["rules"] = {kind: dict(mining) for kind in self.envelope.failure_kinds}
        router["input"]["paths"][Operation.MINE.value] = dict(mining)
        route = router["id"]
        request = {
            "schema_version": SCHEMA_VERSION,
            "checkpoint": checkpoint,
            "proxy": self._staged(key, Role.PROXY),
            "pool": values.get("pool"),
            "heldout": [dict(self.envelope.roles[Role.BENCHMARK])]
            if Role.BENCHMARK in self.envelope.roles
            else [],
            "configuration": configuration,
            "exclude": exclude,
            "report": _within(analysis, "provenance", "report"),
            "routing": output_of(route),
        }
        embeddings = self._embeddings(given)
        if embeddings is not None:
            request["embeddings"] = embeddings
        return _graph_step(key, miner, request)

    def _router(self, key: str, report: Any, analysis: Any) -> dict[str, Any]:
        """The failure router of a report (``report``: the step's reference to it), added before the first
        mine or generate step that reads it (``<key>-route``) and shared by the others: as the old route
        step, every failure kind the model's gap analyzer reports goes to mining, so mining searches from
        the routed failure groups' queries; a generate step adds its path and the ledger's advice. It
        stops the segment when the report has no failure (nothing to fix) or one no rule routes."""
        if isinstance(report, str) and report in self.routes:
            return self.routes[report]
        miner = operation_component(Operation.MINE, self.envelope.model)
        mining = {
            "component_id": miner,
            "version": COMPONENT_VERSION,
            "configuration": dict(self.envelope.mining),
        }
        request = {
            "report": analysis,
            "rules": {kind: dict(mining) for kind in self.envelope.failure_kinds},
            "paths": {Operation.MINE.value: dict(mining)},
            "ask": False,
        }
        router = {
            **_graph_step(f"{key}-route", ComponentId.FAILURE_ROUTER.value, request),
            "stop_if": [
                stop_when(["status"], RoutingStatus.NO_ACTION, StopCause.NO_PROXY_FAILURES),
                stop_when(["status"], RoutingStatus.NEEDS_REVIEW, StopCause.ROUTING_REQUIRES_REVIEW),
            ],
        }
        self.steps.append(router)
        if isinstance(report, str):
            self.routes[report] = router
        return router

    def _generate(self, key, step, given, params):
        """Synthetic training rows for the failure groups the round routes to generation (the generator
        Job, running the plan's synthetic method): the report's router (shared with a mine step on the
        same report) sends it the failures of the causes the gap analysis' root-cause ledger advised
        generating that it can make, the others to mining; when it gets none, it returns an empty result
        without a Job."""
        values = self._inputs(key, "generate", given)
        self._method(key, Module.SYNTHETIC, step, {} if step.get("method") is None else params)
        if params and step.get("method") is None:
            self.problems.append(f"{key}: params need the method they belong to")
        router = self._router(key, given.get("report"), values.get("report"))
        if self.envelope.generator:
            generator = {
                "component_id": ComponentId.GENERATOR.value,
                "version": COMPONENT_VERSION,
                "configuration": {},
            }
            router["input"]["paths"][Operation.GENERATE.value] = generator
        router["input"]["advice"] = {"groups": list(self.envelope.sdg_groups)}
        request = {
            "schema_version": SCHEMA_VERSION,
            "routing": output_of(router["id"]),
            "namespace": self.segment.get("segment"),
        }
        return _graph_step(key, ComponentId.GENERATOR.value, request)

    def _embeddings(self, given: Mapping[str, Any]) -> Any:
        """The proxy embeddings of the evaluation the mine step's report analyzed, when mining searches
        from that same checkpoint: the analysis of ``@best.eval`` and the mine's default ``@best``, as in
        the old DEFT round. None otherwise: mining then embeds the proxy itself."""
        report = given.get("report")
        if "checkpoint" in given or not isinstance(report, str) or not report.startswith("@"):
            return None
        if self.analyzed.get(report[1:]) != "@best.eval":
            return None
        kept = best(self.envelope, self.history)
        return None if kept is None else kept["evaluation"].get("embeddings")

    def _train(self, key, step, given, params):
        """Training from a checkpoint (``train.<model>``), validated on the proxy: on the accumulated
        selection (its list compiles to accumulate steps, the last one ``<key>-selection``) or on a training
        set the user gave (``training``: ``role:training``, as the ``train`` workflow trains).
        """
        values = self._inputs(key, "train", given)
        for name in set(params) - set(TRAIN_PARAMS):
            self.problems.append(f"{key}: train takes the params {', '.join(TRAIN_PARAMS)}, not {name}")
        epochs = params.get("epochs")
        if epochs is not None and (type(epochs) is not int or epochs < 1):
            self.problems.append(f"{key}: epochs must be a whole number from 1")
        if epochs is not None and not self.envelope.epochs:
            self.problems.append(f"{key}: this model's trainer takes no epoch count")
        if ("selection" in given) == ("training" in given):
            self.problems.append(f"{key}: train needs exactly one of selection or training")
        items = values.get("selection") or []
        previous = None
        for number, item in enumerate(items, 1):
            accumulate = f"{key}-selection" if number == len(items) else f"{key}-selection{number}"
            request = {"schema_version": SCHEMA_VERSION, "previous": previous, "selection": item}
            self.steps.append(_graph_step(accumulate, ComponentId.ACCUMULATOR.value, request))
            previous = output_of(accumulate)
        validation = values.get("validation") if "validation" in given else self._staged(key, Role.PROXY)
        data = (
            {"training": values.get("training")}
            if "training" in given
            else {"pool": self._staged(key, Role.MINING_POOL), "selection": previous}
        )
        sets = []
        for item in values.get("generated") or []:
            sets.extend(item if isinstance(item, list) else [item])
        request = {
            "schema_version": SCHEMA_VERSION,
            "checkpoint": values.get("checkpoint"),
            "validation": validation,
            **data,
            **({"generated": sets} if sets else {}),
            **({"epochs": epochs} if epochs is not None else {}),
            **({"hyperparameters": dict(params["hyperparameters"])} if "hyperparameters" in params else {}),
        }
        return _graph_step(key, operation_component(Operation.TRAIN, self.envelope.model), request)

    def _keep_best(self, key, step, given, params):
        """Keep the candidate evaluation's checkpoint only if it beats the kept one under the KPI."""
        values = self._inputs(key, "keep_best", given)
        if params:
            self.problems.append(f"{key}: keep_best takes no params")
        request = {
            "schema_version": SCHEMA_VERSION,
            "previous": self._kept_evaluation(key),
            "candidate": values.get("candidate"),
            "kpi": dict(self.envelope.kpi),
        }
        return _graph_step(key, ComponentId.CHECKPOINT_SELECTOR.value, request)

    def _kept_evaluation(self, key: str) -> Any:
        """The evaluation a keep_best step compares against: the segment's last keep_best, else the
        plan's kept one, else this segment's evaluation of ``@start``.
        """
        earlier = [k for k, kind in self.kinds.items() if kind == "keep_best"]
        if earlier:
            return output_of(earlier[-1], "evaluation")
        kept = best(self.envelope, self.history)
        if kept is not None:
            return kept["evaluation"]
        for step in self.segment["steps"]:
            if (
                step.get("id") in self.kinds
                and step.get("op") == "evaluate"
                and step["in"].get("checkpoint") == "@start"
            ):
                return output_of(step["id"])
        self.problems.append(f"{key}: keep_best needs a baseline: evaluate @start on role:proxy first")
        return None


def _within(value: Any, *path: str) -> Any:
    """``path`` inside ``value``: a runner link extended by it, or a saved result read at it."""
    if value is None:
        return None
    if is_link(value):
        return output_of(value["$from"], *value["path"], *path)
    return value_at(value, path)


def _graph_step(key: str, component: str, request: Any) -> dict[str, Any]:
    """One runner graph step."""
    return {"id": key, "component": component, "version": COMPONENT_VERSION, "input": request}


def _kinds(sources: Mapping[str, Any]) -> str:
    """The references an input takes, for a message."""
    names = []
    for source in sources:
        if source == "role":
            names.append("a role")
        elif source in PLAN_REFERENCES:
            names.append(f"@{source}")
        else:
            names.append(f"a {source} step")
    return " or ".join(names)


# --- the digest


def summary(segment: Mapping[str, Any], run: Mapping[str, Any], results: Mapping[str, Any]) -> str:
    """The supervisor's wake message for an ended segment, written from the run and its results:
    one line per step with its state, key numbers and evidence id (``<segment>.<step>``).
    """
    name = segment["segment"]
    states = run.get("steps", {})
    done = sum(
        1 for step in segment["steps"] if states.get(step["id"], {}).get("status") == StepState.COMPLETED
    )
    seconds = sum(states.get(step, {}).get("duration_seconds", 0) or 0 for step in states)
    status = run.get("status")
    ended = "segment_ended" if status in (RunState.SUCCEEDED, RunState.STOPPED) else "segment_failed"
    if status == RunState.CANCELLED:
        ended = "segment_cancelled"
    lines = [f"{ended} {name} · {done} of {len(segment['steps'])} steps succeeded · {seconds / 60:.1f} min"]
    for step in segment["steps"]:
        key = step["id"]
        kind = step.get("op") or step.get("builtin")
        state = states.get(key, {})
        lines.append(f"{key:<8} {kind:<10} {_fact(kind, state, results.get(key))}  {name}.{key}")
    for key, result in results.items():
        choice = result.get("choice") if isinstance(result, Mapping) else None
        if key.endswith("-route") and choice:
            did = " and ".join(_ACTIONS[action] for action in choice["actions"]) or "routes no failure"
            lines.append(f"{key}: the round {did}: {choice['reason']}  {name}.{key}")
    if status not in (RunState.SUCCEEDED, RunState.STOPPED, RunState.CANCELLED) and run.get("reason"):
        lines.append(f"reason: {mask_secrets(str(run['reason']))[:500]}")
    if status == RunState.STOPPED and run.get("reason"):
        lines.append(f"stopped early: {run['reason']}")
    return "\n".join(lines)


def _fact(kind: str, state: Mapping[str, Any], result: Any) -> str:
    """One step's key numbers, or why it has none."""
    status = state.get("status", StepState.PENDING)
    if status == StepState.FAILED or status == StepState.UNCERTAIN:
        detail = state.get("error_detail") or {}
        code = detail.get("error_code") or detail.get("code") or "error"
        return f"{status}: {code}: {mask_secrets(str(detail.get('message', state.get('error', ''))))[:300]}"
    if status != StepState.COMPLETED or result is None:
        return "not run" if status == StepState.PENDING else str(status)
    minutes = (state.get("duration_seconds") or 0) / 60
    if kind == "evaluate":
        return f"{_metrics(result.get('metrics', {}))}, {minutes:.1f} min"
    if kind == "analyze":
        failures = result.get("failures", [])
        kinds: dict[str, int] = {}
        for failure in failures:
            kinds[failure["kind"]] = kinds.get(failure["kind"], 0) + failure["affected_count"]
        top = ", ".join(f"{k} {n}" for k, n in sorted(kinds.items(), key=lambda item: -item[1])[:4])
        groups = f"{len(failures)} failure groups in {result.get('sample_count')} samples"
        return f"{groups} ({top}), {minutes:.1f} min"
    if kind == "mine":
        provenance = result.get("provenance") or {}
        if not result.get("count") and provenance.get("reason"):
            return f"nothing mined: {provenance['reason']}, {minutes:.1f} min"
        seeds = len(provenance.get("query_sample_ids") or [])
        return f"{result.get('count')} rows mined from {seeds} failed queries, {minutes:.1f} min"
    if kind == "generate":
        provenance = result.get("provenance") or {}
        if not result.get("count"):
            return f"nothing generated: {provenance.get('reason', 'the round mines')}, {minutes:.1f} min"
        causes = ", ".join(provenance.get("causes") or []) or "the routed causes"
        return f"{result['count']} synthetic rows for {causes}, {minutes:.1f} min"
    if kind == "train":
        return f"trained on {len(result.get('trained_sample_ids', []))} samples, {minutes:.1f} min"
    if kind == "keep_best":
        kept = "kept the candidate" if result.get("accepted") else "kept the previous checkpoint"
        return f"{kept}: {_metrics(result.get('evaluation', {}).get('metrics', {}))}"
    return "done"


_ACTIONS = {"mine": "mines", "generate": "generates"}


def _metrics(metrics: Mapping[str, Any]) -> str:
    """Up to four metrics with four decimals."""
    shown = [
        f"{key} {value:.4f}"
        for key, value in list(metrics.items())[:4]
        if isinstance(value, (int, float)) and math.isfinite(value)
    ]
    return ", ".join(shown) or "no metrics"
