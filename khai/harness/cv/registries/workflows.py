# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The workflow registry: workflow configs, loaded and checked as data.

The predefined workflows (deft, deft_mining, train, evaluate, compress, hpo) are the installed gear
declarations' ``workflows`` (``khai.core.cv.workflows.declarations`` — the host installs them from
the site's ``Offers``). A user or agent may also bring their own config (``khai.cv.workflow.v1``,
composed from the step catalogs the same declarations carry): ``resolve_workflow`` accepts a
predefined id or a config, and a config passes the same checks as the predefined ones
(``khai.core.cv.schema.Workflow.check``). This module reads them without importing runner code, so the
planner can validate requests and bound budgets from the same declarations the runner runs (as
registries read pack manifests; D103 publishes both in the registry release). Adding a workflow is
adding it to a gear's ``gear/workflows/``.

The rules that read a config against the catalog (option defaults, roles, slots, settings) are
khai.core's (``khai.core.cv.workflows.definitions``); this module adds the runtime view: derived
dataset roles, model operations, component kinds and the model-operation bound, and the registry with
aliases and checksum-pinned references.
"""

import json
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from khai.harness.cv.offers import Offers

import yaml
from jsonschema import Draft202012Validator, ValidationError

from khai.core.cv.schema import WorkflowRef
from khai.core.cv.schema.workflow import is_single_step, single_step_config
from khai.core.cv.validation import digest
from khai.core.cv.vocab import ErrorCode, Part, WorkflowSource
from khai.core.cv.workflows import declarations as _declarations
from khai.core.cv.workflows.definitions import (
    UNDECLARED_STEP,
    check_workflow,
    incomplete_workflows,
    is_setting,
    predefined_workflows,
    resolve,
    settings_schema,
)
from khai.core.cv.workflows.steps import options, step_gives, step_needs, step_roles, step_type
from khai.core.validation import validate_json
from khai.harness.cv.errors import fail

__all__ = [
    "CHECKPOINT",
    "MINED_SELECTION",
    "PlanProfile",
    "Workflow",
    "WorkflowRegistry",
    "default_workflows",
    "is_setting",
    "load_workflow",
    "options",
    "resolve",
    "resolve_ref",
    "resolve_workflow",
    "step_gives",
    "step_needs",
    "step_roles",
    "unoffered_reason",
]


def _expected(error: ValidationError) -> str:
    """What the settings schema expects where ``error`` is."""
    if error.validator == "required":
        return f"needs {sorted(set(error.validator_value) - set(error.instance))}"
    if error.validator == "additionalProperties":
        accepted = error.schema.get("properties", {})
        return (
            f"does not accept {sorted(set(error.instance) - set(accepted))}; "
            f"it accepts {sorted(accepted)}"
        )
    return f"must satisfy {error.validator}: {json.dumps(error.validator_value)}"


# What makes a workflow the DEFT loop: a KPI check, or mining that feeds training. The plan supervisor may
# then propose another teacher or the Model Gear, and the plan needs a deployment and a KPI target. Mining
# without training (a mining-only plan) delivers what it mined instead.
MINE_STEP = "mine"
CHECK_STEP = "check"
TRAIN_STEP = "train"
CHECKPOINT = "checkpoint"  # a plan profile delivers it: the trained checkpoint
MINED_SELECTION = "mined_selection"  # a plan profile delivers it: the pool samples a mining-only plan mined


@dataclass(frozen=True)
class PlanProfile:
    """What a plan running a workflow needs and may do, derived from its steps (``Workflow.profile``).

    ``requires``: what the request must give (``deployment``, ``kpi_target``); ``actions``: the plan
    supervisor's actions (``propose``, ``model-gear``, ``finish``); ``delivers``: what the delivery holds
    besides the model card and the run record; ``ends_as``: the kinds a ``finish`` may give.
    """

    requires: tuple[str, ...]
    actions: tuple[str, ...]
    delivers: tuple[str, ...]
    ends_as: tuple[str, ...]


@dataclass(frozen=True)
class Workflow:
    """One workflow config (one run's loop: ``gate``, ``baseline``, ``round`` x ``rounds``,
    ``final``) with the views the planner and runner derive from it (roles, operations, kinds).

    ``rounds_spec`` is the config's ``rounds`` (a count or a setting reference; ``rounds`` resolves it);
    ``optional_roles`` are dataset roles the planner accepts but does not require (a step may read
    one only as a held-out role to exclude); ``stops`` the stop
    reasons it can end with; ``source`` a ``vocab.WorkflowSource``. Derived from the steps:
    ``dataset_roles`` they read, the model ``operations`` they spend, the ``component_kinds`` they
    invoke (their step types' ``kind`` texts) and the ``gears`` the workflow needs (the gears its
    step types are part of; the base steps of a model are part of none).
    """

    id: str
    version: int
    title: str
    description: str
    baseline: tuple
    round: tuple
    rounds_spec: object
    settings: dict  # JSON Schema properties of the request's workflow block
    required_settings: tuple
    round_failures: object = None  # resolved by ``max_failed_rounds`` (a count or a setting reference)
    gate: tuple = ()
    final: tuple = ()
    optional_roles: tuple = ()
    aliases: tuple = ()
    stops: tuple = ()
    result: str | None = None  # the decision component that gives the stage result of an ended run
    sha256: str = ""  # digest of the config: the workflow's identity
    source: str = WorkflowSource.PREDEFINED.value
    config: dict = field(default_factory=dict, compare=False, repr=False)  # the config as written
    dataset_roles: tuple = field(default=())  # derived
    operations: tuple = field(default=())  # derived
    component_kinds: tuple = field(default=())  # derived
    gears: tuple = field(default=())  # derived

    def steps(self) -> tuple[dict[str, Any], ...]:
        """Every step entry, in the order the sections run."""
        return (*self.gate, *self.baseline, *self.round, *self.final)

    @property
    def required_roles(self) -> tuple:
        """The dataset roles a run cannot start without: every role read minus the optional ones."""
        return tuple(sorted(set(self.dataset_roles) - set(self.optional_roles)))

    def profile(self) -> PlanProfile:
        """The plan profile its steps give: a workflow that checks a deployment, or mines to train, is the
        DEFT loop (today's behaviour); one that keeps the better checkpoint is judged under the KPI; any
        other ends ``completed`` with what its steps made (its targets judged, the plan not ended by them):
        a mining-only workflow delivers the samples it mined.
        """
        kinds = {step["step"] for step in self.steps()}
        loop = CHECK_STEP in kinds or {MINE_STEP, TRAIN_STEP} <= kinds
        judged = loop or "keep_best" in kinds
        delivers = (
            *((CHECKPOINT, "training_artifacts") if TRAIN_STEP in kinds else ()),
            *(("gap_report",) if "analyze" in kinds else ()),
            *((MINED_SELECTION,) if MINE_STEP in kinds and not loop else ()),
        )
        return PlanProfile(
            # a target is what a judged plan stops at or keeps by; any other plan reports what it measured
            requires=("deployment", "kpi_target") if loop else ("kpi_target",) if judged else (),
            actions=("propose", "model-gear", "finish") if loop else ("finish",),
            delivers=delivers,
            ends_as=("candidate_found", "exhausted") if judged else ("completed",),
        )

    def mines(self) -> bool:
        """Whether a step mines the pool (only then do the mining checks apply)."""
        return any(step["step"] == MINE_STEP for step in self.steps())

    def rounds(self, settings: Mapping[str, Any]) -> int:
        """Maximum rounds for these settings (0 without a round)."""
        return 0 if not self.round else resolve(self.rounds_spec, settings, self.settings) or 0

    def max_failed_rounds(self, settings: Mapping[str, Any]) -> int:
        """Failed rounds this workflow tolerates for these settings (0 when it declares none)."""
        if self.round_failures is None:
            return 0
        max_failed = resolve(self.round_failures.get("max"), settings, self.settings)
        if type(max_failed) is not int or max_failed < 0:
            raise ValueError(f"Workflow {self.id}: round_failures.max must be a non-negative integer")
        return max_failed

    def check_version(self, approved: int) -> None:
        """Refuse an incompatible replay before any operation runs."""
        if self.version != approved:
            fail(
                ErrorCode.WORKFLOW_MISMATCH,
                f"Workflow {self.id} was approved at version {approved}, "
                f"but version {self.version} is available. Reapprove the workflow to continue.",
            )

    def ref(self) -> dict[str, Any]:
        """The WorkflowRef a run spec pins (``khai.cv.workflow-ref.v1``)."""
        return {"id": self.id, "version": self.version, "sha256": self.sha256, "source": self.source}

    def settings_schema(self) -> dict[str, Any]:
        """The JSON Schema of the request's workflow block."""
        return settings_schema(self.config)

    def settings_issues(self, settings: Any, path: list) -> list[dict[str, Any]]:
        """Every way ``settings`` (at ``path``) breaks the settings schema, each at its own path and
        saying what the schema expects there: field names and bounds, never the rejected value.
        """
        schema = self.settings_schema()
        try:
            validate_json(settings, schema)
            return []
        except ValueError as error:
            errors = list(Draft202012Validator(schema).iter_errors(settings))
            if not errors:
                return [{"code": ErrorCode.INVALID_SETTINGS, "path": path, "message": str(error)}]
        issues = {}  # by message: jsonschema reports each missing required field on its own
        for error in sorted(errors, key=lambda error: error.json_path):
            where = [*path, *error.absolute_path]
            message = f"{'.'.join(map(str, where))} {_expected(error)}"
            issues.setdefault(
                message, {"code": ErrorCode.INVALID_SETTINGS, "path": where, "message": message}
            )
        return list(issues.values())

    def describe(self) -> dict[str, Any]:
        """The workflow as catalog data: identity, roles, operations, sections, rounds and settings."""
        return {
            "id": self.id,
            "version": self.version,
            "title": self.title,
            "description": self.description,
            "operations": list(self.operations),
            "dataset_roles": list(self.dataset_roles),
            "optional_roles": list(self.optional_roles),
            "component_kinds": list(self.component_kinds),
            "gears": list(self.gears),
            **{part.value: deepcopy(list(getattr(self, part.value))) for part in Part},
            "rounds": deepcopy(self.rounds_spec),
            "stops": list(self.stops),
            "settings": deepcopy(self.settings),
            "required_settings": list(self.required_settings),
            "aliases": list(self.aliases),
            "plan": {key: list(value) for key, value in asdict(self.profile()).items()},
        }


def load_workflow(
    source: str | Mapping[str, Any],
    *,
    origin: str = WorkflowSource.CUSTOM.value,
    given: Iterable[str] = (),
) -> Workflow:
    """A Workflow from a config: YAML text or the parsed mapping. ``origin``: a
    ``vocab.WorkflowSource``. ``given``: the slots a run stages in before the first step (a request's
    ``inputs``); they count as given for the needs check. ``ValueError`` when the config breaks the
    schema or the catalog rules (``khai.core.cv.schema.Workflow.check``).
    """
    raw = deepcopy(dict(source)) if isinstance(source, Mapping) else yaml.safe_load(source)
    check_workflow(
        raw, f"workflow {raw.get('id') if isinstance(raw, dict) else ''}", given=given
    )
    steps = [step for part in Part for step in raw.get(part.value, [])]
    return Workflow(
        id=raw["id"],
        version=raw["version"],
        title=raw["title"],
        description=raw["description"].strip(),
        baseline=tuple(raw["baseline"]),
        round=tuple(raw["round"]),
        rounds_spec=raw["rounds"],
        round_failures=raw.get("round_failures"),
        gate=tuple(raw.get("gate", [])),
        final=tuple(raw.get("final", [])),
        settings=dict(raw.get("settings") or {}),
        required_settings=tuple(raw.get("required_settings", [])),
        optional_roles=tuple(raw.get("optional_roles", [])),
        aliases=tuple(raw.get("aliases", [])),
        stops=tuple(raw.get("stops", [])),
        result=raw.get("result"),
        sha256=digest(raw),
        source=origin,
        config=raw,
        dataset_roles=tuple(sorted(set().union(*(step_roles(s) for s in steps)))),
        operations=tuple(sorted({step_type(s["step"]).operation for s in steps} - {None})),
        component_kinds=tuple(sorted({step_type(s["step"]).kind for s in steps})),
        gears=tuple(sorted({step_type(s["step"]).gear for s in steps} - {None})),
    )


class WorkflowRegistry:
    """Workflows by id, each also reachable by its aliases. ``unavailable``: the predefined
    workflows a site's offers cannot run (``default_workflows(offers)``), id -> why."""

    def __init__(
        self,
        workflows: Iterable[Workflow] = (),
        unavailable: Mapping[str, str] | None = None,
    ):
        self._workflows, self._aliases = {}, {}
        self._unavailable = dict(unavailable or {})
        for workflow in workflows:
            self.register(workflow)

    def register(self, workflow: Workflow) -> None:
        """Add a workflow and its aliases; ``ValueError``, with nothing added, when its id or one of its
        aliases is already a registered id or alias.
        """
        taken = [
            name
            for name in (workflow.id, *workflow.aliases)
            if name in self._workflows or name in self._aliases
        ]
        if taken:
            raise ValueError(f"Workflow {workflow.id}: already registered as an id or alias: {taken}")
        self._workflows[workflow.id] = workflow
        for alias in workflow.aliases:
            self._aliases[alias] = workflow.id

    def get(self, workflow_id: str) -> Workflow:
        """The workflow ``workflow_id`` (an id or an alias). ``no_image_for_operation`` with the
        reason for a declared workflow the site cannot run (``unavailable``: the step type, the
        operation and the image it lacks); ``unknown_workflow`` for any other name."""
        key = self._aliases.get(workflow_id, workflow_id)
        if key in self._unavailable:
            fail(ErrorCode.NO_IMAGE_FOR_OPERATION, self._unavailable[key])
        if key not in self._workflows:
            fail(
                ErrorCode.UNKNOWN_WORKFLOW,
                f"Unknown workflow: {workflow_id}; available: {', '.join(self.ids())}",
            )
        return self._workflows[key]

    def ids(self) -> list[str]:
        """Every registered workflow id, sorted."""
        return sorted(self._workflows)

    def describe(self, workflow_id: str) -> dict[str, Any]:
        """One workflow's description."""
        return self.get(workflow_id).describe()

    def unavailable(self) -> dict[str, str]:
        """The declared workflows not listed (one of their step types is not offered: no described
        image declares it, or none offers the operation it spends), id -> the reason."""
        return dict(self._unavailable)


@lru_cache(maxsize=1)
def _predefined() -> tuple[Workflow, ...]:
    """The predefined workflows, loaded once per process (and per installed declarations value —
    ``declarations.install`` clears this cache)."""
    return tuple(
        load_workflow(config, origin=WorkflowSource.PREDEFINED.value)
        for config in predefined_workflows().values()
    )


_declarations.register_cache_reset(_predefined.cache_clear)


def unoffered_reason(workflow_id: str, lacking: Mapping[str, str]) -> str:
    """Why ``workflow_id`` cannot run: its step types that are not offered, each with what it
    lacks (``Offers.unoffered``: the operation no configured image offers, the operation the
    image of a declared component does not offer, or ``UNDECLARED_STEP``).
    """
    detail = ", ".join(f"{name} ({need})" for name, need in sorted(lacking.items()))
    return f"Workflow {workflow_id} needs {detail}, which no configured image offers"


def default_workflows(offers: "Offers | None" = None) -> WorkflowRegistry:
    """A registry of the predefined workflows (the installed declarations). A workflow is listed
    only when every step type it uses is offered: one that uses a step type no installed
    declaration declares is not listed, and with ``offers`` (an ``Offers``) neither is one whose
    steps spend an operation no configured image offers or call a declared component whose
    operation its image does not offer (``Offers.unoffered``); the registry's ``unavailable``
    records the reason and ``get`` refuses the workflow with it. While a configured image lacks
    its describe document every workflow whose step types are declared stays listed — planning
    then refuses the request with ``undescribed_image``."""
    workflows = list(_predefined())
    unavailable = {
        workflow_id: unoffered_reason(workflow_id, dict.fromkeys(missing, UNDECLARED_STEP))
        for workflow_id, missing in incomplete_workflows().items()
    }
    if offers is not None and not offers.undescribed:
        kept = []
        for workflow in workflows:
            lacking = offers.unoffered(workflow.config, workflow.dataset_roles)
            capabilities = offers.unprovided_capabilities(workflow.config)
            if lacking:
                unavailable[workflow.id] = unoffered_reason(workflow.id, lacking)
            elif capabilities:
                detail = ", ".join(
                    f"{name} ({capability})" for name, capability in sorted(capabilities.items())
                )
                unavailable[workflow.id] = (
                    f"Workflow {workflow.id} needs the capabilities of {detail}, "
                    "which no configured image provides"
                )
            else:
                kept.append(workflow)
        workflows = kept
    return WorkflowRegistry(workflows, unavailable)


def recorded_version(reference: Any, version: int | None) -> int:
    """A historical request's pin, embedded config version, or original predefined version."""
    if version is not None:
        return version
    return reference.get("version", 1) if isinstance(reference, Mapping) else 1


def resolve_workflow(
    reference: str | Mapping[str, Any],
    workflows: WorkflowRegistry | None = None,
    given: Iterable[str] = (),
) -> Workflow:
    """The Workflow a request, experiment or run spec names: a predefined id (or alias), or a custom
    config.

    A custom config may not reuse a predefined id or alias, so a name always means one thing. A
    single-step request (``{"step": ..., "options": {...}}``) expands to a one-step workflow config
    first (``schema.workflow.single_step_config``). Fails with ``unknown_workflow``,
    ``invalid_workflow`` (a config that does not load) or ``workflow_id_taken``.
    """
    workflows = workflows or default_workflows()
    if isinstance(reference, str):
        return workflows.get(reference)
    if not isinstance(reference, Mapping):
        fail(
            ErrorCode.INVALID_WORKFLOW,
            f"A workflow is a predefined workflow id or a workflow config, not {type(reference).__name__}",
        )
    if is_single_step(reference):
        try:
            reference = single_step_config(reference)
        except ValueError as error:
            fail(ErrorCode.INVALID_WORKFLOW, str(error))
    try:
        workflow = load_workflow(reference, given=given)
    except ValueError as error:
        fail(
            ErrorCode.INVALID_WORKFLOW,
            str(error),
            remediation="Compose the workflow from the step catalog (the catalog action's steps), "
            "or give the user's ask as workflow: {intent: {...}} (planning.workflow_intent)",
        )
    taken = {
        *workflows.ids(),
        *(alias for key in workflows.ids() for alias in workflows.get(key).aliases),
    }
    if workflow.id in taken:
        fail(
            ErrorCode.WORKFLOW_ID_TAKEN,
            f"Workflow id {workflow.id} is predefined; give your workflow another id",
        )
    return workflow


def resolve_ref(
    ref: Mapping[str, Any],
    configs: Mapping[str, Any] | None = None,
    workflows: WorkflowRegistry | None = None,
    *,
    defaults: Mapping[str, Any],
    given: Iterable[str] = (),
) -> Workflow:
    """The Workflow a WorkflowRef names, verified by checksum.

    ``configs`` maps sha256 -> config for custom workflows (the plan's request). A
    predefined workflow whose checksum differs from the pinned one is ``workflow_changed``: the runner's
    files are not the ones planned. A custom workflow missing from ``configs`` is ``workflow_missing``;
    one whose config does not match the reference is ``workflow_mismatch``.
    """
    WorkflowRef.check(ref, "workflow ref")
    if ref["source"] == WorkflowSource.PREDEFINED:
        workflow = (workflows or default_workflows()).get(ref["id"])
        if (workflow.version, workflow.sha256) != (ref["version"], ref["sha256"]):
            fail(
                ErrorCode.WORKFLOW_CHANGED,
                f"Predefined workflow {ref['id']} differs from the planned one",
                remediation="Plan again with this release, or run the release the plan pins",
            )
        return workflow
    config = (configs or {}).get(ref["sha256"])
    if config is None:
        fail(
            ErrorCode.WORKFLOW_MISSING,
            f"Custom workflow {ref['id']} "
            f"({ref['sha256'][: defaults['display']['digest_chars']]}) is not in the plan",
            remediation="The plan's request must carry every custom workflow its revisions run",
        )
    workflow = resolve_workflow(config, workflows, given=given)
    if (workflow.id, workflow.version, workflow.sha256) != (ref["id"], ref["version"], ref["sha256"]):
        fail(
            ErrorCode.WORKFLOW_MISMATCH,
            f"The plan's config for {ref['id']} does not match its reference",
        )
    return workflow
