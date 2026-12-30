# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CV for the compile step (``khai.harness.workflow.compile.Kit``).

The compile step knows what a step, an input and a setting are. This module knows what the steps of a CV plan
do. It completes the file with what no card and no supervisor can know, and refuses what a CV plan never does:

- each Job gets the approved model with its settings, the approved method with all of its settings, and every
  other value that it decides with (``khai.harness.cv.jobs`` lists them)
- a Job that opens the model runs in the image that has it, which can be one of the site's own
- a step whose method is chosen while the plan runs can choose only among the approved ones
- the step that proposes the settings of a trial knows the model and the settings that all trials share
- a Job may call only the servers that its method needs
- the failures of a round go to the step that they were routed to, and the router knows whether there is one
  that generates
- each step reads the data of its own role, and the test set stays closed (``khai.harness.cv.roles``)
- what a file has made with GPU time is handed on (``khai.harness.cv.handed_on``)
"""

from collections.abc import Collection, Iterator, Mapping, Sequence
from typing import Any

from khai.core.cv.config.tuning import as_config
from khai.core.cv.container import Stage
from khai.core.cv.defaults import with_methods
from khai.core.cv.resolved import Uses, method_choice, resolve
from khai.core.cv.schema.methods import params_model
from khai.core.cv.validation import json_schema
from khai.core.cv.vocab import ComponentId, Module, Operation, operation_component
from khai.core.workflow.cards import NO_NETWORK, VALUE_TYPES, StepCard
from khai.core.workflow.references import fill, references, whole
from khai.harness.cv.calibration import calibration_problems
from khai.harness.cv.context import VLM_GAP_METHODS
from khai.harness.cv.contracts import OPERATION_USES, contract
from khai.harness.cv.formats import formats
from khai.harness.cv.handed_on import lost_for_later, lost_results
from khai.harness.cv.jobs import GPU_FIELDS, pin_gpus
from khai.harness.cv.methods import called_servers, missing_servers
from khai.harness.cv.mining import KNN, KNN_POLICY
from khai.harness.cv.registries.models import ModelBinding
from khai.harness.cv.roles import connect_test_set, data_problems
from khai.harness.cv.rules import PROPOSE, ROUTE
from khai.harness.cv.schema import merged
from khai.harness.workflow.compile import Approved, Draft, DraftStep, OwnSettings, Part

HYPERPARAMETERS = "hyperparameters"  # of a training step: changes of the model's settings, by dotted name
NAMESPACE_CHARS = 32  # of the name that keeps the rows of one generation apart from all others
_ROUTES = {Operation.MINE: "to_mine", Operation.GENERATE: "to_generate"}
TO_OWN, OWN_GROUPS = "to_own", "groups"  # what a step of the site reads, and its setting that says which
_BOUNDS = {"minimum": "min", "maximum": "max", "enum": "enum"}  # JSON Schema's words, and a card's


class CvKit:
    """The kit for one approved plan. ``binding``: its model with all settings, for the number of GPUs that it
    gets. ``methods``: its methods, ``{module: {name, params}}``, where ``params`` are the ones that the plan
    itself says. A module can have a list of them, when a step chooses one of them while the plan runs.
    ``defaults``: the CV defaults of the site, for everything else.

    What the plan may narrow: ``kinds``, the kinds of failure that are mined for (None: every kind that the
    model's analysis knows); ``only_kinds``, the kinds that it is about, so that all others are left out;
    ``scores_model``: False when the user wants no score of the model that the plan trains.

    ``read_later``: what a later gear of the plan reads of this one, by its name under ``deliver``.

    ``copied``: for a gear that makes small copies of a model, the one that they are made from, as a file
    names it.

    ``training``: for a gear that tries out training settings, the ones that hold for all of its trainings, by
    step card. (Settings under ``Approved.settings`` would be all that a training step can have.)"""

    def __init__(
        self,
        defaults: Mapping[str, Any],
        binding: ModelBinding,
        methods: Mapping[str, Mapping[str, Any] | Sequence[Mapping[str, Any]]],
        *,
        kinds: Collection[str] | None = None,
        only_kinds: Collection[str] | None = None,
        scores_model: bool = True,
        read_later: Collection[str] = (),
        copied: str | None = None,
        training: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        self.binding, self.scores_model = binding, scores_model
        self.read_later, self.copied = frozenset(read_later), copied
        self.kinds, self.only_kinds, self.training = kinds, only_kinds, training or {}
        # one or several for each module
        self.methods = {
            module: [given] if isinstance(given, Mapping) else list(given)
            for module, given in methods.items()
        }
        self.defaults = with_methods(
            defaults, {module: several[0] for module, several in self.methods.items()}
        )
        for module, several in self.methods.items():
            for one in several[1:]:
                self.defaults = with_methods(self.defaults, {module: one})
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
        """The settings of the module's method. When it has several, a step has the settings of all of them,
        and its Job gets those of the one that it runs."""
        rules = {}
        for one in self.methods[module]:
            chosen = method_choice(self.defaults, module, {"method": {"name": one["name"]}})
            schema, said = json_schema(params_model(module, chosen["name"])), one.get("params") or {}
            for name, form in schema["properties"].items():
                rules[name] = {
                    **_rule(form, name in schema.get("required", ())),
                    "default": chosen["params"].get(name),
                    "approved": name in said,
                }
        return rules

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
                if step.operation == Operation.GENERATE:
                    _name_rows(step, draft, approved.plan_id)
            elif step.rule == ROUTE:
                self._complete_route(step, draft)
        for step in draft.steps:
            if step.rule == PROPOSE:
                found += [f"{step.name}: {text}" for text in self._complete_proposal(step, draft)]
        found += _wrong_routes(draft)
        found += _wrong_own_steps(draft)
        found += data_problems(draft, approved)
        found += calibration_problems(draft, approved)
        found += lost_results(draft, approved, self.scores_model)
        found += lost_for_later(draft, self.read_later)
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
        own_program = component == operation_component(operation, spec.id)
        if own_program:
            job.update(model=self.binding.model, pack=self.binding.pack, config=self._config_of(step))
            job.update(binding=self.binding.fingerprint, task_profiles=[self.binding.profile])
        elif operation == Operation.ANALYZE:
            job.update(model=spec.id, task_profiles=[spec.task_profile])
        elif component == ComponentId.QUANTIZER:
            yield from self._complete_copy(step, job)
        if spec.image is not None and (own_program or component == ComponentId.QUANTIZER):
            step.task["image"] = spec.image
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

    def _complete_copy(self, step: DraftStep, job: Mapping[str, Any]) -> Iterator[str]:
        """The program that makes a small copy opens the model itself, so its request says how."""
        request, count = job["request"], step.requirements["gpu"]
        config = pin_gpus(self.config, count) if count else self.config
        request.update(model=self.binding.model, pack=self.binding.pack, config=config)
        source = step.connected(request.get("checkpoint"))
        if source is not None and self.copied not in (None, source):
            yield f"makes a copy of {source}, but the best model of the plan is {self.copied}"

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
            approved = [one["name"] for one in self.methods.get(module, ())]
            chooser = _chooser(step, written)
            if chooser is None and _is_unfinished(step, written):
                continue  # the compile step has said which setting is missing
            if chooser is None:
                names = [fill(written, {"with": step.settings})]
            else:  # another step says which one, so this step can run each of those that the plan has
                by_value = _methods_by_value(step, written, chooser)
                if not by_value:
                    values = f"must list the values of {chooser} (enum:): they say which method runs"
                    yield f"the card {step.card.uses} {values}"
                    continue
                able = {value: name for value, name in by_value.items() if name in approved}
                step.checks[chooser]["enum"] = list(able)
                names = list((able or by_value).values())
            if names[0] not in approved:
                runs, has = " or ".join(map(str, names)), " or ".join(approved) or "none"
                yield f"runs the {module} method {runs}, but the approved plan has {has}"
                continue
            settings = {name: list(params_model(module, name).model_fields) for name in names}
            job.setdefault("settings", {})[module] = settings if chooser else settings[names[0]]
            if job["operation"] == Operation.MINE:
                name = names[0]
                job["configuration"] = list(KNN_POLICY) if name == KNN else settings[name]
            for name, own in settings.items():
                params = {one: step.settings.get(one) for one in own}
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
            # only these methods remember the rounds before, and no analysis outside the loop is one of them
            methods = [one["name"] for one in self.methods.get(Module.GAP_ANALYSIS.value, ())]
            if not inside or not set(VLM_GAP_METHODS) & set(methods):
                request.pop("options", None)

    def _complete_route(self, step: DraftStep, draft: Draft) -> None:
        """What the router must know: the kinds of failure of this model, whether the file generates, and
        which groups of failures are for a step of the site."""
        generates = any(
            one.operation == Operation.GENERATE and step.id in _routers(one, draft) for one in draft.steps
        )
        entry = self.defaults["methods"][Module.SYNTHETIC.value]
        groups = entry[entry["default"]].get("groups") or [] if generates else []
        kinds = self.binding.spec.failure_kinds if self.kinds is None else self.kinds
        step.settings.update(kinds=list(kinds), generate=generates, groups=list(groups))
        own = [one.settings.get(OWN_GROUPS) for one in _own_steps(step.id, draft)]
        step.settings["own_groups"] = list(own[0]) if own and isinstance(own[0], list) else []
        if self.only_kinds is not None:
            step.settings["only_kinds"] = list(self.only_kinds)

    def _complete_proposal(self, step: DraftStep, draft: Draft) -> Iterator[str]:
        """What the rule that proposes training settings compares them by: whole trainings, of the plan's
        model and with the settings that all trials share. Those are the ones of the training that uses
        them."""
        training = next((one for one in draft.steps if step.id in _proposers(one)), None)
        if training is None:
            line = f"{HYPERPARAMETERS}: ${{steps.{step.id}.outputs.{HYPERPARAMETERS}}}"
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


# ---- the method of a step ----------------------------------------------------------------------------------
def _chooser(step: DraftStep, written: str) -> str | None:
    """The setting that says which method the step runs, when another step gives its value while the plan
    runs: ``precision`` in ``ptq_${with.precision}``. None: the method is known now."""
    named = (one.path[0] for one in references(written) if one.source == "with")
    return next((name for name in named if name in step.checks), None)


def _is_unfinished(step: DraftStep, written: str) -> bool:
    """Whether the name of the method lacks a part, because a setting has no value."""
    return whole(written) is None and any(
        step.settings.get(one.path[0]) is None for one in references(written)
    )


def _methods_by_value(step: DraftStep, written: str, chooser: str) -> dict[str, str]:
    """The method that each value of the setting ``chooser`` stands for, as far as the card lists them."""
    return {
        value: fill(written, {"with": {**step.settings, chooser: value}})
        for value in step.checks[chooser].get("enum") or ()
    }


# ---- made rows ---------------------------------------------------------------------------------------------
def _name_rows(step: DraftStep, draft: Draft, plan_id: str) -> None:
    """The name that keeps the rows of a generation outside a loop apart from all others. The images follow
    from it too: the same name makes the same images again. When nothing trains on the rows, the user gets
    them, and may put them together with those of another plan. So the name of the plan is in it then."""
    if step.part is Part.LOOP:
        return
    name, own = step.id.replace("_", "-"), ""
    if not any(one.operation == Operation.TRAIN for one in draft.steps):
        own = f"-{plan_id.removeprefix('plan-')}"
    step.task["job"]["request"]["namespace"] = name[: NAMESPACE_CHARS - len(own)] + own


# ---- failures ----------------------------------------------------------------------------------------------
def _routers(step: DraftStep, draft: Draft) -> dict[str, str]:
    """The steps that route failures to this one, each with the output that it reads."""
    routing = step.connected((step.task["job"].get("request") or {}).get("routing"))
    steps = {one.path[0]: one.path[-1] for one in draft.origins(routing) if one.source == "steps"}
    return {id: output for id, output in steps.items() if (draft.step(id) and draft.step(id).rule == ROUTE)}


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


def _own_steps(router: str, draft: Draft) -> list[DraftStep]:
    """The steps that read what the router sends to a step of the site."""
    wanted = (router, "outputs", TO_OWN)
    return [
        step
        for step in draft.steps
        if any(one.path == wanted for value in step.inputs.values() for one in draft.origins(value))
    ]


def _wrong_own_steps(draft: Draft) -> Iterator[str]:
    """The router has one path for the site, and the step on it has to say which groups it is for."""
    for router in [step.id for step in draft.steps if step.rule == ROUTE]:
        readers = [step for step in _own_steps(router, draft) if step.operation not in _ROUTES]
        for step in readers:
            groups = step.settings.get(OWN_GROUPS)
            if not isinstance(groups, list) or not all(isinstance(one, str) for one in groups):
                yield (
                    f"{step.name}: reads {TO_OWN} of {router}, so its card {step.card.uses} needs a setting"
                    f" {OWN_GROUPS} with the names of the groups of failures that it is for"
                )
        if len(readers) > 1:
            names = " and ".join(step.name for step in readers)
            only_one = f"only one step can read {TO_OWN} of {router}"
            yield f"{names}: {only_one}, because each failure goes to one step"


__all__ = ["HYPERPARAMETERS", "CvKit"]
