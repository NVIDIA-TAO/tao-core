# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CV for the compile step (``khai.harness.workflow.compile.Kit``).

The compile step knows what a step, an input and a setting are. This module knows what the steps of a CV plan
do. It completes the file with what no card and no supervisor can know, and refuses what a CV plan never does:

- each Job gets the approved model with its settings, the approved method with all of its settings, and every
  other value that it decides with (``khai.harness.cv.jobs`` lists them)
- the step that proposes the settings of a trial knows the model and the settings that all trials share
- a Job may call only the servers that its method needs
- the failures of a round go to the step that they were routed to, and the router knows whether there is one
  that generates
- each step reads the data of its own role, and the test set stays closed (``khai.harness.cv.roles``)
- what a file has made with GPU time is handed on: its best model, or its rows
"""

from collections.abc import Collection, Iterator, Mapping
from typing import Any

from khai.core.cv.config.tuning import as_config
from khai.core.cv.container import Stage
from khai.core.cv.defaults import with_methods
from khai.core.cv.resolved import Uses, method_choice, resolve
from khai.core.cv.schema.methods import params_model
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import Method, Module, Operation, Role, operation_component
from khai.core.workflow.cards import NO_NETWORK, VALUE_TYPES, StepCard
from khai.core.workflow.references import references, whole
from khai.harness.cv.contracts import OPERATION_USES, contract
from khai.harness.cv.deft.steps import KEEP_BEST, ROUTE
from khai.harness.cv.formats import CHECKPOINT, EVALUATION, GENERATED, ROWS, SELECTION, formats
from khai.harness.cv.hpo.propose import PROPOSE
from khai.harness.cv.jobs import GPU_FIELDS
from khai.harness.cv.methods import called_servers, missing_servers
from khai.harness.cv.mining import KNN, KNN_POLICY
from khai.harness.cv.registries.models import ModelBinding
from khai.harness.cv.roles import DATA, connect_test_set, data_problems
from khai.harness.cv.schema import merged
from khai.harness.workflow.compile import Approved, Draft, DraftStep, OwnSettings, Part

# Under ``deliver``: the best model with its score, and the rows that a loop has collected
BEST, COLLECTED = "best", "rows"
HYPERPARAMETERS = "hyperparameters"  # of a training step: changes of the model's settings, by dotted name
NAMESPACE_CHARS = 32  # of the name that keeps the rows of one generation apart from all others
# What a step that made rows hands on, when nothing trains on them
_ROWS_OF = {Operation.MINE: (SELECTION, "picks"), Operation.GENERATE: (GENERATED, "makes")}
_ROUTES = {Operation.MINE: "to_mine", Operation.GENERATE: "to_generate"}
_BOUNDS = {"minimum": "min", "maximum": "max", "enum": "enum"}  # JSON Schema's words, and a card's


class CvKit:
    """The kit for one approved plan. ``binding``: its model with all settings, for the number of GPUs that it
    gets. ``methods``: its methods, ``{module: {name, params}}``, where ``params`` are the ones that the plan
    itself says. ``defaults``: the CV defaults of the site, for everything else.

    What the plan may narrow: ``kinds``, the kinds of failure that are mined for (None: every kind that the
    model's analysis knows); ``only_kinds``, the kinds that it is about, so that all others are left out;
    ``scores_model``: False when the user wants no score of the model that the plan trains.

    ``hands_on_rows``: a later gear of the plan trains on the rows of this one, so the file must hand them on.

    ``training``: for a gear that tries out training settings, the ones that hold for all of its trainings, by
    step card. (Settings under ``Approved.settings`` would be all that a training step can have.)"""

    def __init__(
        self,
        defaults: Mapping[str, Any],
        binding: ModelBinding,
        methods: Mapping[str, Mapping[str, Any]],
        *,
        kinds: Collection[str] | None = None,
        only_kinds: Collection[str] | None = None,
        scores_model: bool = True,
        hands_on_rows: bool = False,
        training: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        self.binding, self.methods, self.scores_model = binding, methods, scores_model
        self.hands_on_rows = hands_on_rows
        self.kinds, self.only_kinds, self.training = kinds, only_kinds, training or {}
        self.defaults = with_methods(defaults, methods)
        self.config = dict(binding.config)  # one object for all steps: the compiled file has it once

    # ---- settings and formats ----------------------------------------------------------------------------
    def settings(self, card: StepCard, approved: Approved) -> OwnSettings:
        """The settings of the plan's method, and the ones on the model card that cannot change a result."""
        module, job = card.body["params_from"], card.body["task"].get("job", {})
        rules = self._method_rules(module) if module in self.methods else {}
        runs_model = job.get("operation") in OPERATION_USES
        runtime = self.binding.spec.manifest.get("runtime_config") or () if runs_model else ()
        return OwnSettings(rules, frozenset(runtime))

    def _method_rules(self, module: str) -> dict[str, dict[str, Any]]:
        chosen, said = method_choice(self.defaults, module), self.methods[module].get("params") or {}
        schema = json_schema(params_model(module, chosen["name"]))
        return {
            name: {
                **_rule(one, name in schema.get("required", ())),
                "default": chosen["params"].get(name),
                "approved": name in said,
            }
            for name, one in schema["properties"].items()
        }

    def fields(self, kind: str) -> Mapping[str, str | None] | None:
        """What a file can read inside a value of this format."""
        form = formats().get(kind)
        return None if form is None else form.fields

    # ---- the whole file ----------------------------------------------------------------------------------
    def finish(self, draft: Draft, approved: Approved) -> list[str]:
        """Complete each step, and give every problem."""
        connect_test_set(draft)
        found: list[str] = []
        for step in draft.steps:
            if step.operation is not None:
                found += [f"{step.name}: {text}" for text in self._complete_job(step)]
            elif step.task.get("function") == ROUTE:
                self._complete_route(step, draft)
        for step in draft.steps:
            if step.task.get("function") == PROPOSE:
                found += [f"{step.name}: {text}" for text in self._complete_proposal(step, draft)]
        found += _wrong_routes(draft)
        found += data_problems(draft, approved)
        found += _lost_results(draft, approved, self.scores_model)
        if self.hands_on_rows:
            found += _lost_rows(draft)
        return found

    def _complete_job(self, step: DraftStep) -> Iterator[str]:
        """Add to the Job what ``khai.harness.cv.jobs`` lists."""
        job, spec = step.task["job"], self.binding.spec
        operation, component = job["operation"], job.get("component")
        if operation in OPERATION_USES and operation not in spec.manifest["operations"]:
            yield f"the model {spec.id} cannot {operation}. Leave the step out"
            return
        form = contract(operation, component, spec)
        if form is None:
            yield f"KHAI has no Job {operation}{f' with {component}' if component else ''} for {spec.id}"
            return
        if component == operation_component(operation, spec.id):
            job.update(model=self.binding.model, pack=self.binding.pack, config=self._config_of(step))
            job.update(binding=self.binding.fingerprint, task_profiles=[self.binding.profile])
        elif operation == Operation.ANALYZE:
            job.update(model=spec.id, task_profiles=[spec.task_profile])
        yield from self._complete_methods(step, job)
        others = [module for module in form.uses.modules if module.value not in job.get("method", {})]
        values = resolve(self.defaults, Uses(tuple(others), form.uses.values))
        if values:
            job["values"] = values
        if step.part is Part.FINAL and operation == Operation.EVALUATE:
            job["stage"] = Stage.FINAL_BENCHMARK.value
        self._complete_request(step, job)
        if step.runtime and (problem := self._config_problem(step.runtime)):
            yield problem

    def _config_of(self, step: DraftStep) -> dict[str, Any]:
        """The model's settings for a step. Those that the user has approved for a training step are part of
        them, and not of its request: there the training program takes only what a search may change, and
        refuses any other setting, such as the batch size."""
        approved = step.settings.get(HYPERPARAMETERS)
        changes = dict(self.training.get(step.card.uses) or {})
        if isinstance(approved, Mapping):  # else there are none, or another step gives them
            changes.update(approved)
            del step.settings[HYPERPARAMETERS]
        return merged(self.config, as_config(changes)) if changes else self.config

    def settings_problem(self, card: StepCard, settings: Mapping[str, Any]) -> str | None:
        """Whether the model takes the training settings of a step (``hyperparameters``)."""
        changes = {**(self.training.get(card.uses) or {}), **(settings.get(HYPERPARAMETERS) or {})}
        for name in changes:
            if name.rsplit(".", 1)[-1] in GPU_FIELDS:
                return f"{name}: a step runs on all the GPUs that it gets, so nobody sets this"
        return self._config_problem(changes) if changes else None

    def _config_problem(self, changes: Mapping[str, Any]) -> str | None:
        """What is wrong with changes of the model's configuration, given by dotted name."""
        try:
            self.binding.spec.configure(merged(self.config, as_config(changes)))
        except ValueError as error:
            return str(error)
        return None

    def _complete_methods(self, step: DraftStep, job: dict[str, Any]) -> Iterator[str]:
        """Which settings of the step belong to the Job's own method, and which servers that method calls."""
        called: dict[str, None] = {}
        for module, written in job.get("method", {}).items():
            name, chosen = step.connected(written), (self.methods.get(module) or {}).get("name")
            if chosen is None or name != chosen:
                yield f"runs the {module} method {name}, but the approved plan has {chosen or 'none'}"
                continue
            names = list(params_model(module, name).model_fields)
            job.setdefault("settings", {})[module] = names
            if job["operation"] == Operation.MINE:
                job["configuration"] = list(KNN_POLICY) if name == KNN else names
            params = {one: step.settings.get(one) for one in names}
            missing = missing_servers(name, params)
            if missing:
                yield (
                    f"the method {name} needs {' and '.join(missing)}, but this plan has no such server."
                    " Leave the step out"
                )
            called |= dict.fromkeys(called_servers(module, params))
        listed = step.requirements.get("network", NO_NETWORK)
        listed = [] if listed == NO_NETWORK else listed
        for server in called:
            if server not in listed:
                yield f"its method calls the {server}, but the card {step.card.uses} does not list it"
        step.requirements["network"] = [one for one in listed if one in called] or NO_NETWORK
        secrets = step.requirements.get("secrets", [])
        step.requirements["secrets"] = [one for one in secrets if one in called]

    def _complete_request(self, step: DraftStep, job: Mapping[str, Any]) -> None:
        """Lines of a card that are only for the rounds of a loop."""
        request, inside = job.get("request", {}), step.part is Part.LOOP
        if job["operation"] == Operation.ANALYZE:
            # only this method remembers the rounds before, and no analysis outside the loop is one of them
            method = (self.methods.get(Module.GAP_ANALYSIS.value) or {}).get("name")
            if not inside or method != Method.ASTRA_ATTRIBUTE:
                request.pop("options", None)
        if job["operation"] == Operation.GENERATE and not inside:
            request["namespace"] = step.id.replace("_", "-")[:NAMESPACE_CHARS]

    def _complete_route(self, step: DraftStep, draft: Draft) -> None:
        """What the router must know: the kinds of failure of this model, and whether the file generates."""
        generates = any(
            one.operation == Operation.GENERATE and step.id in _routers(one, draft) for one in draft.steps
        )
        entry = self.defaults["methods"][Module.SYNTHETIC.value]
        groups = entry[entry["default"]].get("groups") or [] if generates else []
        kinds = self.binding.spec.failure_kinds if self.kinds is None else self.kinds
        step.settings.update(kinds=list(kinds), generate=generates, groups=list(groups))
        if self.only_kinds is not None:
            step.settings["only_kinds"] = list(self.only_kinds)

    def _complete_proposal(self, step: DraftStep, draft: Draft) -> Iterator[str]:
        """What the rule that proposes training settings compares them by: whole trainings, of the plan's
        model and with the settings that all trials share. Those are the ones of the training that uses
        them."""
        training = next((one for one in draft.steps if step.id in _proposers(one)), None)
        if training is None:
            line = f"{HYPERPARAMETERS}: {_output_named(step, HYPERPARAMETERS)}"
            yield f"no training uses its settings. Add this line under with: of the training step:  {line}"
            return
        config = training.task["job"].get("config", self.config)
        step.task["request"].update(model=self.binding.spec.id, config=config)


def _rule(schema: Mapping[str, Any], required: bool) -> dict[str, Any]:
    """The rule of one setting, as on a card, from the JSON Schema of a method's parameter. What a card cannot
    say, such as a bound that is excluded itself, the method checks when the Job is made."""
    allowed = [one for one in schema.get("anyOf", [schema]) if one.get("type") != "null"]
    may_be_empty = len(allowed) < len(schema.get("anyOf", [schema]))
    rule: dict[str, Any] = {"type": "json", "required": required and not may_be_empty}
    if len(allowed) == 1 and allowed[0].get("type") in VALUE_TYPES:
        rule["type"] = allowed[0]["type"]
        rule.update({mine: allowed[0][its] for its, mine in _BOUNDS.items() if its in allowed[0]})
    return rule


# ---- failures ----------------------------------------------------------------------------------------------
def _routers(step: DraftStep, draft: Draft) -> dict[str, str]:
    """The steps that route failures to this one, each with the output that it reads."""
    routing = step.connected((step.task["job"].get("request") or {}).get("routing"))
    steps = {one.path[0]: one.path[-1] for one in draft.origins(routing) if one.source == "steps"}
    return {
        id: output
        for id, output in steps.items()
        if (draft.step(id) and draft.step(id).task.get("function") == ROUTE)
    }


def _proposers(step: DraftStep) -> set[str]:
    """The steps whose training settings this one uses."""
    if step.operation != Operation.TRAIN:
        return set()
    return {one.path[0] for one in references(step.settings.get(HYPERPARAMETERS)) if one.source == "steps"}


def _wrong_routes(draft: Draft) -> Iterator[str]:
    """A step that reads the failures of the other one: it would find none that are its own."""
    for step in draft.steps:
        wanted = _ROUTES.get(step.operation)
        for router, output in _routers(step, draft).items() if wanted else ():
            if output != wanted:
                yield f"{step.name}: reads {output} of {router}. Use ${{steps.{router}.outputs.{wanted}}}"


# ---- what the file hands on --------------------------------------------------------------------------------
def _lost_results(draft: Draft, approved: Approved, scores_model: bool) -> Iterator[str]:
    """What the file makes with GPU time, but does not hand on or does not score."""
    done, kinds = {step.operation for step in draft.steps}, set(draft.delivers.values())
    if Operation.TRAIN in done:
        yield from _lost_model(draft, approved, scores_model)
        return
    for operation, (form, does) in _ROWS_OF.items():
        if operation in done and not kinds & {form, ROWS}:
            step = next(step for step in draft.steps if step.operation == operation)
            line = f"rows: {_output(step, form)}" if step.part is Part.MAIN else ""
            yield f"deliver: {step.name} {does} rows and nothing trains on them, so hand them on{_add(line)}"


def _lost_rows(draft: Draft) -> Iterator[str]:
    """The rows of all rounds, when a later gear of the plan trains on them."""
    if draft.delivers.get(COLLECTED) == ROWS:
        return
    name = next((name for name, kind in draft.variables.items() if kind == ROWS), None)
    line = _add(f"{COLLECTED}: ${{vars.{name}}}" if name else "")
    yield f"deliver: a later gear of the plan trains on the rows of this one, so hand them on{line}"


def _lost_model(draft: Draft, approved: Approved, scores_model: bool) -> Iterator[str]:
    """A file that trains hands on its best model, with its score unless the user wants none. With a test set,
    ``final:`` scores that model."""
    best = draft.deliver.get(BEST)
    if best is None:
        found = _best_so_far(draft, scores_model)
        line = _add(f"{BEST}: {found}" if found else "")
        yield f"deliver: a file that trains hands on its best model{line}"
        return
    if BEST not in draft.delivers:
        return  # the compile step has said what is wrong with the line
    kind = draft.delivers[BEST]
    if kind != EVALUATION and (scores_model or kind != CHECKPOINT):
        yield f"deliver.{BEST}: takes {EVALUATION}, but {best} is {kind}"
        return
    if Role.BENCHMARK not in (approved.values.get(DATA) or {}):
        return
    model = _model_of(draft, best) if kind == EVALUATION else _same_model(draft, best)
    scored = [_same_model(draft, _checkpoint(step)) for step in draft.steps if step.part is Part.FINAL]
    if model not in scored:
        yield f"final: must score the model that is handed on as {BEST}. Its checkpoint is {model}"


def _best_so_far(draft: Draft, scores_model: bool) -> str | None:
    """Where the file has its best model: a value that the loop carries, or the result of a step."""
    keeps = {step.id: step for step in draft.steps if step.task.get("function") == KEEP_BEST}
    for name, rule in (draft.loop.variables if draft.loop else {}).items():
        if any(one.path[0] in keeps for one in references(rule["next"])):
            if draft.variables.get(name) == EVALUATION:
                return f"${{vars.{name}}}"
    outside = [step for step in draft.steps if step.part is Part.MAIN]
    kept = [_output(step, EVALUATION) for step in outside if step.id in keeps]
    trained = [_output(step, CHECKPOINT) for step in outside if step.operation == Operation.TRAIN]
    scores = [step for step in outside if step.operation == Operation.EVALUATE]
    scored = [_output(step, EVALUATION) for step in scores if _checkpoint(step) in trained]
    found = kept or scored or ([] if scores_model else trained)
    return found[-1] if found else None


def _checkpoint(step: DraftStep) -> Any:
    return step.connected((step.task.get("job", {}).get("request") or {}).get("checkpoint"))


def _model_of(draft: Draft, evaluation: str) -> str:
    """The reference to the model of an evaluation: what the step that made it was given, or its field."""
    one = whole(evaluation)
    step = draft.step(one.path[0]) if one.source == "steps" and len(one.path) == 3 else None
    if step is not None and step.operation == Operation.EVALUATE:
        return _same_model(draft, _checkpoint(step))
    return f"{evaluation[:-1]}.checkpoint}}"


def _same_model(draft: Draft, checkpoint: Any) -> Any:
    """``checkpoint`` in the one form that all references to the same model have."""
    one = whole(checkpoint)
    if one is not None and one.source == "steps" and len(one.path) == 4 and one.path[-1] == "checkpoint":
        return _model_of(draft, f"{checkpoint.removesuffix('.checkpoint}')}}}")
    return checkpoint


def _output(step: DraftStep, form: str) -> str:
    return _output_named(
        step, next(name for name, rule in step.card.outputs.items() if rule.get("format") == form)
    )


def _output_named(step: DraftStep, name: str) -> str:
    return f"${{steps.{step.id}.outputs.{name}}}"


def _add(line: str) -> str:
    return f". Add this line:  {line}" if line else ""


__all__ = ["BEST", "COLLECTED", "HYPERPARAMETERS", "CvKit"]
