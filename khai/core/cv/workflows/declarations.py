# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gear's declarations as data: ``gear.yaml`` (the gear itself: what it works on, its run state,
its defaults, its decision points), ``steps.yaml`` (its step types, each with the ``build`` list or
the ``layout`` decision that turns it into Jobs), ``components.yaml`` (the components those
``build`` lists call, each with the operation that runs it and the JSON Schemas of its request and
result) and ``workflows/<id>.yaml`` (its predefined workflows). They travel in an image's
describe document under ``capabilities.gears.<name>``; the host installs the joined documents at
start-up (``Offers``) and tests install fixtures.

``<name>`` is the gear's name when the repo is the gear's home (it has a ``gear.yaml``). A repo
that is only an image of a gear (no ``gear.yaml``: it declares step types and components, no
workflow and no decision) files its entry under its stack's name with ``gear: null``; that key is
then not a gear, so each of its step types names the gear it is part of (``gear: <name>`` or
``gear: null``) and ``GearEntry`` refuses one that does not, and any workflow there.

``install(declarations)`` sets the installed value for the process (the host's start-up, from the
site's ``Offers``); ``installed(declarations)`` is the context manager tests use. ``builtin()`` is
the fallback when nothing was installed: empty — tao-khai offers components and declares no step
type; every step type and workflow arrives in a gear's describe document or a test fixture, and
this package ships no workflow files.

``check_build`` refuses a ``build`` list that uses a form or field outside the build grammar. The
grammar's names live here (``BUILD_FORMS``, ``BUILD_STATES``, ``BUILD_RECORDS``, ``build_reference``,
``placeholder``) so the check and the builder that resolves the lists
(``khai.harness.cv.runner.steps.build``, whose docstring is the grammar's table) share them.
``BUILD_STATES`` and ``BUILD_RECORDS`` hold the engine's own run state; a gear adds its names in
``gear.yaml`` ``state:`` (``Declarations.state_names``: one namespace over the installed gears, so
a step type of no gear can read what another gear's step set).

A step type without a ``build`` list may name a ``layout`` instead: a decision component of its
home image whose ``decide`` Job returns the list when the graph is built (``Layout``: the entries
and the gear's run-state updates; ``LAYOUT_STATE``: the names the engine fills in its input).
"""

from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Literal, Optional

import yaml
from pydantic import Field, ValidationError, model_validator

from khai.core.cv.kinds import SLOT_KINDS, Kind
from khai.core.cv.loading import load
from khai.core.cv.resolved import DATASETS, EMBEDDING_SPACE, POOL, SCORING
from khai.core.cv.schema.common import Document, Text, Versioned, first_error
from khai.core.cv.schema.metrics import MetricDefinition
from khai.core.cv.validation import inline_refs, schema_documents
from khai.core.cv.vocab import (
    StopCause,
    StopReason,
)
from khai.core.cv.workflows.build_grammar import (
    BUILD_FORMS,
    BUILD_RECORDS,
    BUILD_STATES,
    BuildReference,
    StepNames,
    build_reference,
    check_entry,
    check_states,
    placeholder,
)
from khai.core.cv.workflows.build_grammar import (
    REFERENCE_FIELDS as REFERENCE_FIELDS,
)
from khai.core.cv.workflows.compaction import compact
from khai.core.cv.workflows.engine import ENGINE_ENTRY, ENGINE_GEAR
from khai.core.cv.workflows.steps import _OPTIONAL_SLOT, _PLACEHOLDER, BuildEntry
from khai.core.errors import ValidationError as SchemaViolation
from khai.core.validation import validate_json, validate_schema

RESERVED_DEFAULTS = frozenset({"methods"})  # a layout's ``state.defaults`` key the engine fills
METHODS_KEY, GEARS_KEY = "methods", "gears"  # the CV defaults' sections ``methods_table`` reads
BOUND_BINDING, BOUND_MODEL = "binding", "model"
# The names of a layout decision's ``input.state`` the engine fills (the table of
# ``khai.harness.cv.runner.steps.layout`` says what each holds); a gear's own ``state:`` names
# join them, so none may repeat one.
LAYOUT_STATE = frozenset(
    {
        "model",
        "configuration",
        "binding",
        "round",
        "rounds",
        "part",
        "kpi",
        "scoring",
        "answerer",
        "settings",
        "slots",
        "sources",
        "steps",
        "datasets",
        "snapshots",
        "defaults",
        "trained",
        "kept",
        "evidence",
    }
)

COMPONENTS_FILE = "components.yaml"  # beside steps.yaml in a repo's gear folder
# ``uses.values``: the decision value groups a component's Job may carry (``khai.core.cv.resolved``)
COMPONENT_VALUES = (DATASETS, EMBEDDING_SPACE, POOL, SCORING)


def _checked_schema(schema: Optional[dict[str, Any]], what: str) -> Optional[dict[str, Any]]:
    """``schema`` when it is absent or a valid JSON Schema; ``ValueError`` naming ``what``."""
    if schema is None:
        return None
    try:
        validate_schema(schema)
    except ValueError:
        raise ValueError(f"{what} is not a valid JSON Schema") from None
    return schema


class DecisionDeclaration(Document):
    """One decision point of ``gear.yaml`` ``decisions``: the registered ``component`` a ``decide``
    Job names, a ``summary``, the JSON Schema of the point's ``answer`` and the ``guide`` text the
    gear agent reads before it answers.
    """

    component: Text
    summary: Optional[Text] = None
    answer: Optional[dict[str, Any]] = None
    guide: Optional[Text] = None

    @model_validator(mode="after")
    def _answer_is_a_schema(self):
        """``answer`` is a JSON Schema; ``ValueError`` otherwise."""
        _checked_schema(self.answer, f"the answer of decision component {self.component}")
        return self


class GearDefaults(Document):
    """``gear.yaml`` ``defaults``: the gear's own settings (``values``) and their JSON Schema
    (``schema``). The values fit the schema, and so do the values a site overrides
    (``overridden``).
    """

    values: dict[str, Any]
    json_schema: dict[str, Any] = Field(alias="schema")

    @model_validator(mode="after")
    def _values_fit(self):
        """The schema is a JSON Schema and the values fit it; no value is named like a key the
        engine fills (``RESERVED_DEFAULTS``). ``ValueError`` otherwise.
        """
        _checked_schema(self.json_schema, "defaults.schema")
        try:
            validate_json(self.values, self.json_schema)
        except ValueError as error:
            raise ValueError(f"defaults.values do not fit defaults.schema: {error}") from None
        reserved = sorted(RESERVED_DEFAULTS & set(self.values))
        if reserved:
            raise ValueError(f"defaults.values may not name {reserved}: the engine fills it")
        return self

    def overridden(self, overrides: Mapping[str, Any]) -> dict[str, Any]:
        """The values with a site's ``overrides`` on top: an override replaces the value of its
        key whole (the engine does not know what a gear's value means, so it merges nothing
        inside one). ``ValueError`` naming the key and the schema issue when the result does not
        fit the schema, or the key the engine fills (``RESERVED_DEFAULTS``) when one is named.
        """
        if not overrides:
            return deepcopy(self.values)
        reserved = sorted(RESERVED_DEFAULTS & set(overrides))
        if reserved:
            raise ValueError(f"{reserved[0]} may not be overridden: the engine fills it")
        merged = {**deepcopy(self.values), **deepcopy(dict(overrides))}
        try:
            validate_json(merged, self.json_schema)
        except SchemaViolation as error:
            raise ValueError(_override_issue(error, sorted(overrides))) from None
        return merged


def _override_issue(error: SchemaViolation, keys: list[str]) -> str:
    """What a site's override of a gear's defaults breaks: the overridden key the schema issue is
    at (every overridden key when the issue is at the root, such as a key the schema does not
    know) and the schema keyword that refused it.
    """
    path = [str(part) for part in error.detail.get("path") or ()]
    where = ".".join(path) if path else ", ".join(keys)
    return f"{where} does not fit the gear's defaults.schema ({error.detail.get('validator')})"


def _check_stops(gear: str, stops: Mapping[str, str]) -> None:
    """``gear.yaml`` ``stops``: no cause is the engine's own (``vocab.StopCause``) and each
    one's reason is a contract reason (``vocab.StopReason``); ``ValueError`` otherwise.
    """
    engine = sorted(set(stops) & set(StopCause.values()))
    if engine:
        raise ValueError(f"gear {gear}: stops names the engine's own stop cause {engine}")
    unknown = sorted(set(stops.values()) - set(StopReason.values()))
    if unknown:
        raise ValueError(
            f"gear {gear}: stops gives the reason {unknown}: a reason is one of "
            f"{', '.join(StopReason.values())}"
        )


class GearDeclaration(Document):
    """``gear.yaml``: the gear's name and title; what an unmet KPI it works on (``addresses``:
    the concerns it works on — ``system`` or a concern a task profile's metrics declare,
    ``task`` when they name none); the run state only its steps and decisions read or write (``state``:
    names, each null until a step sets it); the ``workflow`` a stage of it runs when the request
    names none; its own settings (``defaults``); the JSON Schema of its part of a stage result
    (``result``); the ``guide`` text for whoever chooses and judges a stage of it; its decision
    points (``decisions``) and its skill folder. ``stops``: the stop causes of its own that its
    steps end a run with (a ``stop_if`` item's ``cause``), each with the contract reason a run
    result reports for it (``vocab.StopReason``); a cause it does not list reports none.
    ``methods``: the default method of each module its steps use (``{module: method}``), which
    a site replaces under ``gears.<gear name>.methods.<module>``.
    ``metrics``: the non-task metric definitions the gear reports (``khai.cv.metric-definition.v1``
    documents; a task's own metrics stay in its task contract).
    """

    name: Text
    title: Text
    addresses: list[Text] = []
    state: list[Text] = []
    workflow: Optional[Text] = None
    defaults: Optional[GearDefaults] = None
    result: Optional[dict[str, Any]] = None
    guide: Optional[Text] = None
    decisions: dict[str, DecisionDeclaration] = {}
    skill: Optional[str] = None
    stops: dict[Text, Text] = {}
    methods: dict[Text, Text] = {}
    metrics: list[MetricDefinition] = []

    @model_validator(mode="after")
    def _checked(self):
        """The state names are unique and none is the engine's own; ``result`` is a JSON Schema;
        the stops are the gear's own (``_check_stops``). ``ValueError`` otherwise.
        """
        _check_stops(self.name, self.stops)
        if len(set(self.state)) != len(self.state):
            raise ValueError(f"gear {self.name}: state names a name twice")
        taken = sorted(set(self.state) & (BUILD_STATES | LAYOUT_STATE))
        if taken:
            raise ValueError(f"gear {self.name}: state names the engine's own run state {taken}")
        _checked_schema(self.result, f"gear {self.name}: result")
        return self


class GearDecision(Document):
    """One decision point of a gear as its image describes it: the registered ``component`` a
    ``decide`` Job names and the JSON Schemas of the component's input and of its decision.
    """

    component: Text
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]


class ComponentUses(Document):
    """What a component's Job carries (``khai.core.cv.resolved.Uses``): the modules whose
    method does its work (``methods``: names the described images declare under
    ``capabilities.methods``; the host checks them where it checks a workflow,
    ``Offers.unoffered``) and the decision value groups it reads (``values``).
    """

    methods: list[Text] = []
    values: list[Text] = []


class ComponentDeclaration(Document):
    """One entry of ``components.yaml``: a component a ``build`` entry may name. ``operation`` is
    the operation whose Job does the work (``None``: a decision, answered by a decide Job in the
    gear's image). The name is the gear's own: it need not be one tao-khai lists
    (``vocab.Operation``), it is valid when the image that declares the component offers it in
    its describe document, which the host checks where it checks a workflow
    (``Offers.unoffered``). ``request`` and ``result`` are the JSON Schemas the engine checks
    every request and result against.
    """

    operation: Optional[Text] = None
    bound: Optional[Literal["binding", "model"]] = None
    kind: Optional[Text] = None
    uses: ComponentUses = ComponentUses()
    summary: Text
    request: dict[str, Any]
    result: dict[str, Any]

    @model_validator(mode="after")
    def _bound_operation(self) -> "ComponentDeclaration":
        """Only an operation component can be bound to a model."""
        if self.bound is not None and self.operation is None:
            raise ValueError("a bound component needs an operation")
        return self


class GearEntry(Document):
    """One repo's declarations under ``capabilities.gears.<name>``: its ``gear.yaml`` (``gear``;
    ``None`` for a repo that is only an image of a gear), its ``steps.yaml`` entries (``steps``:
    step type name -> entry, the ``StepType`` fields plus ``build``), its ``components.yaml``
    entries (``components``: component name -> ``ComponentDeclaration``, checked by
    ``check_components``), its workflows (``workflows``: workflow id -> ``khai.cv.workflow.v1``
    config, checked by ``workflows.validate.check_workflow`` when the catalog loads) and what its
    image registered for each decision point ``gear.yaml`` names (``decisions``: point ->
    ``GearDecision``), and its ``steps.yaml`` top-level ``slots:`` table (``slots``: the gear's
    private slots -> their kind ids; the engine's and the exchange slots' kinds are
    ``kinds.SLOT_KINDS``), and the metric definitions the image reports that no task contract
    declares (``metrics``: its ``metrics.yaml`` list — a gear home may instead name them in
    ``gear.yaml`` ``metrics:``; ``khai.cv.metric-definition.v1`` documents).
    """

    gear: Optional[GearDeclaration] = None
    steps: dict[str, dict[str, Any]] = {}
    slots: dict[str, Text] = {}
    workflows: dict[str, dict[str, Any]] = {}
    components: dict[str, dict[str, Any]] = {}
    preparations: dict[str, dict[str, Any]] = {}
    schemas: dict[str, dict[str, Any]] = {}
    decisions: dict[str, GearDecision] = {}
    metrics: list[MetricDefinition] = []

    @model_validator(mode="after")
    def _slots_are_kind_ids(self) -> "GearEntry":
        """Every ``slots:`` value is a kind id ``<owner>/<name>@<major>``; ``ValueError`` otherwise."""
        for slot, kind in self.slots.items():
            try:
                Kind.of(kind)
            except ValueError as error:
                raise ValueError(f"slots {slot}: {error}") from None
        return self

    @model_validator(mode="after")
    def _schemas_are_local(self) -> "GearEntry":
        schema_documents(self.schemas, "gear schemas")
        for name, schema in self.preparations.items():
            try:
                validate_schema(schema)
            except SchemaViolation as error:
                raise ValueError(f"prepare {name}: {error}") from None
        return self

    @model_validator(mode="after")
    def _workflow_is_declared(self):
        """The workflow ``gear.yaml`` names as the gear's own is one of the entry's workflows;
        ``ValueError`` otherwise.
        """
        named = self.gear.workflow if self.gear is not None else None
        if named is not None and named not in self.workflows:
            raise ValueError(
                f"gear {self.gear.name}: workflow {named!r} is not one of its workflows "
                f"({sorted(self.workflows)})"
            )
        return self

    @model_validator(mode="after")
    def _image_only_names_its_gears(self) -> "GearEntry":
        """An entry without ``gear.yaml`` is a repo that is only an image of a gear: it has no
        workflow, and each of its step types names its gear (the entry's key is a stack, not a
        gear).
        """
        if self.gear is not None:
            return self
        if self.workflows:
            raise ValueError(
                f"an entry without gear.yaml declares no workflow (it has {sorted(self.workflows)}):"
                " a workflow belongs to the gear's home repo"
            )
        unnamed = sorted(name for name, spec in self.steps.items() if "gear" not in spec)
        if unnamed:
            raise ValueError(
                f"an entry without gear.yaml names the gear of each step type: {unnamed} have no"
                " gear field (gear: <name>, or gear: null for a step that is part of no gear)"
            )
        return self


class PrepareJob(Document):
    """One dataset-service Job a ``layout`` decision asks the engine to run when the graph is
    built, before the entries are laid out: ``operation`` is a dataset service
    declared by an image and ``options`` its plain-JSON options.
    """

    operation: Text
    options: dict[str, Any] = {}


class Layout(Versioned):
    """What a ``layout`` decision returns (the ``decision`` of its ``decide`` Job): the step's
    ``build`` list, in the build grammar, the dataset-service Jobs to run first (``prepare``)
    and the updates of the gear's run state (``state``: only names the running gears declare in
    ``gear.yaml`` ``state:``), stored before the list is resolved.
    """

    build: list[BuildEntry]
    state: dict[str, Any] = {}
    prepare: list[PrepareJob] = []


def _spec_slots(spec: Mapping[str, Any]) -> set[str]:
    """The slot names a raw steps.yaml entry may need or give: literal names, ``name?`` (the slot
    itself) and every choice of a ``{option}`` placeholder's option.
    """
    options, names = spec.get("options") or {}, set()
    for entry in (spec.get("needs") or []) + (spec.get("gives") or []):
        match = _PLACEHOLDER.match(entry)
        if match:
            names.update((options.get(match.group(1)) or {}).get("choices") or [])
        else:
            names.add(entry.removesuffix(_OPTIONAL_SLOT))
    return names


class Declarations(Document):
    """The installed gear declarations: ``{gear name: GearEntry}`` — every gear's step types and
    workflows joined; names are unique across gears.
    """

    gears: dict[str, GearEntry] = {}

    def check_preparation(self, operation: str, options: Mapping[str, Any]) -> None:
        """Validate a layout Job against its owning image's declared options."""
        owners = [
            gear.preparations[operation]
            for gear in self.gears.values()
            if operation in gear.preparations
        ]
        if not owners:
            raise ValueError(f"prepare operation {operation!r} is not a dataset service declared by an image")
        if len(owners) != 1:
            raise ValueError(f"prepare operation {operation!r} is declared by multiple images")
        try:
            validate_json(options, {})
        except SchemaViolation as error:
            raise ValueError(f"prepare {operation}: options are not plain JSON ({error})") from None
        try:
            validate_json(options, owners[0])
        except SchemaViolation as error:
            raise ValueError(f"prepare {operation}: invalid options ({error})") from None

    def _with_engine(self) -> dict[str, "GearEntry"]:
        """The gears' entries and the engine's own (``workflows.engine``: what every image runs,
        ``run_code``), which no gear declares."""
        return (
            {**self.gears, ENGINE_GEAR: _engine_entry()}
            if ENGINE_GEAR not in self.gears
            else dict(self.gears)
        )

    def step_types(self) -> dict[str, tuple[str | None, dict[str, Any]]]:
        """Every declared step type as ``{name: (gear name or None, steps.yaml entry)}``; names are
        unique across gears. A step's gear is its entry's ``gear`` field (``None`` for the gearless
        step types), else the gear document it is filed under. The engine's own step types
        (``run_code``) are among them.
        """
        catalog = {}
        for gear_name, gear in self._with_engine().items():
            for name, spec in gear.steps.items():
                if name in catalog:
                    raise ValueError(f"Step catalog: step type {name!r} is defined twice")
                catalog[name] = (spec["gear"] if "gear" in spec else gear_name, spec)
        return catalog

    def slot_kinds(self) -> dict[str, str]:
        """The installed slot-kind table ``{slot: kind id}``: ``kinds.SLOT_KINDS`` (the engine's
        own slots and the exchange slots) merged with every gear's ``slots:`` table of private
        slots. ``ValueError`` ``slot_kind_conflict`` when a gear names a kind another table
        gives the same slot, ``slot_kind_missing`` when a slot a step type needs or gives has
        no kind in either table.
        """
        kinds = dict(SLOT_KINDS)
        for gear_name, entry in self.gears.items():
            for slot, kind in entry.slots.items():
                if slot in kinds and kinds[slot] != kind:
                    raise ValueError(
                        f"slot_kind_conflict: gear {gear_name} gives slot {slot!r} kind {kind!r},"
                        f" but it is {kinds[slot]!r}"
                    )
                kinds[slot] = kind
        missing = set()
        for entry in self.gears.values():
            for spec in entry.steps.values():
                missing.update(_spec_slots(spec) - kinds.keys())
        if missing:
            raise ValueError(
                f"slot_kind_missing: no kind for {sorted(missing)} — a slot's kind is"
                f" SLOT_KINDS or its gear's steps.yaml slots:"
            )
        return kinds

    def workflows(self) -> dict[str, dict[str, Any]]:
        """Every declared workflow config by id (``{id: config}``); ids are unique across gears."""
        configs = {}
        for gear_name, gear in self.gears.items():
            for workflow_id, config in gear.workflows.items():
                if config.get("id") != workflow_id:
                    raise ValueError(
                        f"Workflow {workflow_id} of gear {gear_name} must be filed under its own id"
                    )
                if workflow_id in configs:
                    raise ValueError(f"Workflow {workflow_id} is defined twice")
                configs[workflow_id] = config
        return configs

    def components(self) -> dict[str, dict[str, Any]]:
        """Every declared component by name (``{name: components.yaml entry}``), each checked
        (``check_components``); names are unique across the entries.
        """
        found: dict[str, dict[str, Any]] = {}
        bound: dict[tuple[str, str], str] = {}
        for entry_name, entry in self._with_engine().items():
            check_components(entry.components, f"components of {entry_name}")
            for name, spec in entry.components.items():
                if name in found:
                    raise ValueError(f"Component {name!r} is declared twice")
                if spec.get("bound") is not None:
                    key = (spec["bound"], spec["operation"])
                    if key in bound:
                        raise ValueError(
                            f"Bound operation {key[1]} ({key[0]}) is declared twice:"
                            f" {bound[key]} and {entry_name}"
                        )
                    bound[key] = entry_name
                found[name] = spec
        return found

    def bound_operations(self) -> frozenset[str]:
        """Every model-pack operation: one a declared component runs bound to the model
        (``bound: model|binding`` in ``components.yaml``). A workflow whose steps spend one needs
        the request's ``model``.
        """
        return frozenset(
            spec["operation"]
            for entry in self.gears.values()
            for spec in entry.components.values()
            if spec.get("bound") is not None and spec.get("operation") is not None
        )

    def schemas(self) -> dict[str, dict[str, Any]]:
        """The images' published schemas, refusing duplicate names even if their bodies agree."""
        found, owners = {}, {}
        for image, entry in self.gears.items():
            for name, schema in entry.schemas.items():
                if name in owners:
                    raise ValueError(f"Schema {name!r} is declared by both {owners[name]} and {image}")
                owners[name], found[name] = image, schema
        return deepcopy(found)

    def state_names(self) -> frozenset[str]:
        """Every run-state name an installed gear declares (``gear.yaml`` ``state:``): the names
        build lists and layout decisions may use beside the engine's own.
        """
        names: set[str] = set()
        for entry in self.gears.values():
            if entry.gear is not None:
                names.update(entry.gear.state)
        return frozenset(names)

    def stop_reasons(self) -> dict[str, str]:
        """Every stop cause an installed gear declares (``gear.yaml`` ``stops``) with its contract
        reason: one namespace over the installed gears, as a run may hold steps of several.
        ``ValueError`` for a cause two gears declare with different reasons.
        """
        reasons: dict[str, str] = {}
        for entry in self.gears.values():
            declared = entry.gear.stops if entry.gear is not None else {}
            for cause, reason in declared.items():
                if reasons.setdefault(cause, reason) != reason:
                    raise ValueError(f"Stop cause {cause!r} is declared with two reasons")
        return reasons

    def step_home(self, step_type: str) -> Optional[str]:
        """The gear document (``gears`` key) the step type ``step_type`` is filed under — the
        home of a step type of no gear; ``None`` for an undeclared step type.
        """
        for name, entry in self.gears.items():
            if step_type in entry.steps:
                return name
        return None

    def gear_defaults(
        self, gear: Optional[str], overrides: Optional[Mapping[str, Mapping[str, Any]]] = None
    ) -> dict[str, Any]:
        """The defaults of gear ``gear`` (its name, or the ``gears`` key its document is filed
        under): the ``defaults.values`` of its ``gear.yaml`` with the site's overrides of them on
        top (``overrides``: by gear name, the ``gears`` section of the CV defaults), checked
        against the gear's ``defaults.schema``. This is the one place the two are merged.

        Empty for a name that is no declared gear, or a gear that declares no defaults: a stage
        of steps that are no gear's is named after its workflow and has no gear defaults.
        ``ValueError`` naming the gear, the key and the schema issue for an override the gear's
        schema refuses.
        """
        for name, entry in self.gears.items():
            declared = entry.gear
            if declared is not None and gear in (name, declared.name) and declared.defaults:
                given = (overrides or {}).get(declared.name) or {}
                _check_method_overrides(declared, given.get(METHODS_KEY))
                return _overridden(declared, _own_defaults(given))
        return {}

    def method_defaults(
        self, overrides: Optional[Mapping[str, Mapping[str, Any]]] = None
    ) -> dict[str, str]:
        """The default method of every module an installed gear declares one for
        (``gear.yaml`` ``methods``), with the site's ``gears.<gear name>.methods.<module>`` on top
        (``overrides``: by gear name, the ``gears`` section of the CV defaults). ``ValueError``
        naming both gears when two declare a default for one module.
        """
        found: dict[str, str] = {}
        owner: dict[str, str] = {}
        for entry in self.gears.values():
            declared = entry.gear
            if declared is None:
                continue
            given = ((overrides or {}).get(declared.name) or {}).get(METHODS_KEY) or {}
            for module, method in declared.methods.items():
                if module in owner:
                    raise ValueError(
                        f"module {module} has a default method in two gears:"
                        f" {owner[module]} and {declared.name} (gear.yaml methods)"
                    )
                owner[module] = declared.name
                found[module] = given.get(module, method)
        return found

    def check_gear_overrides(self, overrides: Mapping[str, Mapping[str, Any]]) -> None:
        """A site's overrides of the gears' defaults (by gear name) against the installed gears:
        ``ValueError`` naming the gear for one no installed ``gear.yaml`` declares defaults for
        (with the gears that do), or naming the gear, the key and the schema issue for a value
        the gear's ``defaults.schema`` refuses.
        """
        declared = {
            entry.gear.name: entry.gear
            for entry in self.gears.values()
            if entry.gear is not None and (entry.gear.defaults or entry.gear.methods)
        }
        for gear, given in overrides.items():
            if gear not in declared:
                raise ValueError(
                    f"gears.{gear}: no installed gear of that name declares defaults"
                    f" (gear.yaml defaults); the gears that do are {sorted(declared)}"
                )
            _check_method_overrides(declared[gear], given.get(METHODS_KEY))
            own = _own_defaults(given)
            if declared[gear].defaults:
                _overridden(declared[gear], own)
            elif own:
                raise ValueError(
                    f"gears.{gear}.{sorted(own)[0]}: the gear declares no defaults (gear.yaml defaults)"
                )

    def decision_components(self) -> dict[str, "DeclaredDecision"]:
        """Every decision component the installed documents describe (a ``gear.yaml`` decision
        point whose image registered its component), by component name; the first gear in
        installation order wins a component two gears name. ``point`` is the one decision point
        that names the component, ``None`` when several do (the component says which it asks).
        """
        found: dict[str, DeclaredDecision] = {}
        for entry in self.gears.values():
            points: dict[str, list[str]] = {}
            for point, described in entry.decisions.items():
                points.setdefault(described.component, []).append(point)
            for point, described in entry.decisions.items():
                named = points[described.component]
                only = named[0] if len(named) == 1 else None
                found.setdefault(described.component, DeclaredDecision(only, described))
        return found


def _own_defaults(given: Mapping[str, Any]) -> dict[str, Any]:
    """A site's overrides of one gear without its ``methods`` (the default method per module,
    which is not one of the gear's ``defaults.values``)."""
    return {key: value for key, value in given.items() if key != METHODS_KEY}


def _check_method_overrides(gear: GearDeclaration, given: Any) -> None:
    """A site's ``gears.<gear name>.methods``: a mapping of a module the gear declares a default
    method for to a method's name. ``ValueError`` naming the key otherwise.
    """
    if given is None:
        return
    if not isinstance(given, Mapping):
        raise ValueError(f"gears.{gear.name}.{METHODS_KEY}: expected a mapping of module to method")
    for module, method in given.items():
        if module not in gear.methods:
            raise ValueError(
                f"gears.{gear.name}.{METHODS_KEY}.{module}: the gear declares no default method"
                f" for that module; the modules it does are {sorted(gear.methods)}"
            )
        if not isinstance(method, str) or not method:
            raise ValueError(f"gears.{gear.name}.{METHODS_KEY}.{module}: must name a method")


def methods_table(defaults: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Each module's default method and the site's params overrides, as the CV defaults name them
    (``{module: {"default": method, method: overrides}}``): the site's ``methods`` section, and
    for a module it names no default for, the installed gears' (``Declarations.method_defaults``,
    with the site's ``gears.<gear name>.methods.<module>`` on top). A site that names two
    different defaults for one module is refused when its defaults load (``defaults.check``).
    """
    table = {module: dict(entry) for module, entry in (defaults.get(METHODS_KEY) or {}).items()}
    for module, method in declarations().method_defaults(defaults.get(GEARS_KEY)).items():
        table.setdefault(module, {}).setdefault("default", method)
    return table


def method_levels(defaults: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Each module's default method by the level that chose it, ``{module: {"site", "gear"}}``:
    ``site`` is the ``methods`` section's ``<module>.default`` first, else the site's
    ``gears.<gear name>.methods.<module>`` override of the gear declaring the module; ``gear`` is
    the installed gear's own ``gear.yaml`` ``methods`` declaration. Refuses (``ValueError``) like
    ``Declarations.method_defaults`` when two gears declare one module's default.
    """
    levels: dict[str, dict[str, str]] = {}
    for module, entry in (defaults.get(METHODS_KEY) or {}).items():
        if entry.get("default"):
            levels.setdefault(module, {})["site"] = entry["default"]
    owners: dict[str, str] = {}
    site_gears = defaults.get(GEARS_KEY) or {}
    for entry in declarations().gears.values():
        gear = entry.gear
        if gear is None:
            continue
        override = (site_gears.get(gear.name) or {}).get(METHODS_KEY) or {}
        for module, method in gear.methods.items():
            level = levels.setdefault(module, {})
            if module in override:
                level.setdefault("site", override[module])
            if "gear" in level and level["gear"] != method:
                raise ValueError(
                    f"gears {owners[module]} and {gear.name} both declare the default method"
                    f" of {module}"
                )
            level["gear"] = method
            owners[module] = gear.name
    return levels


def _overridden(gear: GearDeclaration, overrides: Mapping[str, Any]) -> dict[str, Any]:
    """The defaults of ``gear`` with a site's ``overrides`` on top (``GearDefaults.overridden``);
    its ``ValueError`` names the gear.
    """
    try:
        return gear.defaults.overridden(overrides)
    except ValueError as error:
        raise ValueError(f"gears.{gear.name}: {error}") from None


@dataclass(frozen=True)
class DeclaredDecision:
    """One described decision component: the ``gear.yaml`` decision ``point`` that names it
    (``None`` when several points name it) and what its image registered for it (``described``:
    the component and its schemas).
    """

    point: Optional[str]
    described: GearDecision


_INSTALLED: Optional[Declarations] = None
_DEPENDENT_RESETS: list = []


def register_cache_reset(reset) -> None:
    """Register a cache reset for a module whose caches derive from the declarations (the harness
    workflow registry); ``install``/``installed`` run every registered reset.
    """
    _DEPENDENT_RESETS.append(reset)


def install(declarations: Declarations | dict[str, Any]) -> None:
    """Install ``declarations`` (a ``Declarations`` or its JSON shape) for the process — the host's
    start-up path; tests use ``installed`` instead. Pass ``builtin()`` to restore the engine
    declarations.
    """
    global _INSTALLED
    _INSTALLED = (
        declarations
        if isinstance(declarations, Declarations)
        else Declarations.model_validate(declarations)
    )
    _clear_caches()


@contextmanager
def installed(declarations: Declarations | dict[str, Any]) -> Iterator[None]:
    """Install ``declarations`` for the block, then restore the previous value (tests)."""
    global _INSTALLED
    previous = _INSTALLED
    install(declarations)
    try:
        yield
    finally:
        _INSTALLED = previous
        _clear_caches()


def declarations() -> Declarations:
    """The installed declarations, or ``builtin()`` when none were installed."""
    return _INSTALLED if _INSTALLED is not None else builtin()


def _clear_caches() -> None:
    """Drop the caches of the readers built on the declarations. They are named by reference and
    resolved through ``loading.load``: they import this module at top level, so importing them
    here would be circular.
    """
    load("khai.core.cv.schema.request:_workflow_names").cache_clear()
    load("khai.core.cv.workflows.definitions:_predefined").cache_clear()
    steps_module = load("khai.core.cv.workflows.steps")
    steps_module.steps.cache_clear()
    steps_module._ADAPTERS.clear()  # keyed by a step type object's id, which a later catalog may reuse
    for reset in _DEPENDENT_RESETS:
        reset()


def check_build(name: str, step: Any) -> None:
    """Refuse a step type's ``build`` list that uses a form or field outside the grammar, or run
    state that is neither the engine's nor a gear's (``step``: its ``StepType``):
    ``ValueError`` naming the step type, the entry and the problem. Unknown entry fields are
    refused before, when the ``StepType`` is validated.
    """
    names = StepNames(frozenset(step.options), declarations().state_names())
    for index, entry in enumerate(step.build or ()):
        try:
            check_entry(entry.model_dump(), names)
        except ValueError as error:
            raise ValueError(f"Step catalog: {name} build entry {index}: {error}") from None


def check_layout(layout: Mapping[str, Any], names: StepNames) -> "Layout":
    """What a ``layout`` decision returned, as a ``Layout``: its shape, every ``state`` name one a
    gear declares (``names.states``; the engine's own run state is not a layout's to set), every
    ``prepare`` a dataset-service Job with plain-JSON options and every build entry inside the
    grammar. ``ValueError`` naming the problem.
    """
    try:
        parsed = Layout.model_validate(layout)
    except ValidationError as error:
        raise ValueError(
            f"not a layout ({{schema_version, build, state, prepare}}): {first_error(error)}"
        ) from None
    undeclared = sorted(set(parsed.state) - names.states)
    if undeclared:
        raise ValueError(
            f"state names {undeclared}, which no gear declares in gear.yaml state "
            f"(declared: {sorted(names.states)})"
        )
    for job in parsed.prepare:
        declarations().check_preparation(job.operation, job.options)
    for index, entry in enumerate(parsed.build):
        try:
            check_entry(entry.model_dump(), names)
        except ValueError as error:
            raise ValueError(f"build entry {index}: {error}") from None
    return parsed


# ---- components.yaml -----------------------------------------------------------------------------
def _check_component(name: str, spec: Any, where: str) -> None:
    """One ``components.yaml`` entry: the ``ComponentDeclaration`` shape (its ``operation`` and
    the modules of its ``uses.methods`` any names: whether an image offers the operation and
    describes a method of each module is the host's check), value groups this tao-khai can carry
    in a Job, and two valid JSON Schemas. ``ValueError`` naming the entry.
    """
    declared = ComponentDeclaration.parse(spec, f"{where}: component {name}")
    problems = []
    unknown = sorted(set(declared.uses.values) - set(COMPONENT_VALUES))
    if unknown:
        problems.append(f"uses.values {unknown} are not value groups ({sorted(COMPONENT_VALUES)})")
    for field in ("request", "result"):
        try:
            validate_schema(getattr(declared, field))
        except SchemaViolation as error:
            problems.append(f"{field} is not a valid JSON Schema ({error.code})")
    if problems:
        raise ValueError(f"{where}: component {name}: {'; '.join(problems)}")


def check_components(components: Any, where: str = COMPONENTS_FILE) -> Mapping[str, Any]:
    """Check a ``components.yaml`` mapping (``{component name: entry}``) and return it unchanged;
    ``ValueError`` naming ``where``, the component and every problem of its entry.
    """
    if not isinstance(components, Mapping):
        raise ValueError(f"{where}: expected a mapping of component name to its declaration")
    for name, spec in components.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"{where}: component name {name!r} is not a name")
        _check_component(name, spec, where)
    return components


def load_components(gear_root: Path) -> dict[str, Any]:
    """The checked ``components.yaml`` of a repo's gear folder (beside its ``steps.yaml``) as plain
    data; ``{}`` when the repo declares no component. ``$defs`` is a reserved top-level key: a
    mapping of definition name to schema that the entries' ``request`` and ``result`` may
    reference as ``{"$ref": "#/$defs/<name>"}`` (``compact`` writes them). Each entry is returned
    with its references expanded (``validation.inline_refs``), so the result is the same mapping
    whether or not the file hoists its repeated schemas. ``ValueError`` naming the file for an
    entry ``check_components`` refuses, a ``$defs`` that is no mapping, or a reference to a name
    it lacks.
    """
    path = Path(gear_root) / COMPONENTS_FILE
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, Mapping):
        return dict(check_components(raw, str(path)))
    definitions = raw.pop("$defs", None)
    if definitions is None:
        return dict(check_components(raw, str(path)))
    if not isinstance(definitions, Mapping):
        raise ValueError(f"{path}: $defs is a mapping of definition name to schema")
    components = {}
    for name, spec in raw.items():
        if isinstance(spec, Mapping):
            spec = dict(spec)
            for field in ("request", "result"):
                if field in spec:
                    try:
                        spec[field] = inline_refs(spec[field], definitions)
                    except KeyError as error:
                        raise ValueError(
                            f"{path}: component {name}: $defs has no definition {error.args[0]!r}"
                        ) from None
        components[name] = spec
    return dict(check_components(components, str(path)))


@lru_cache(maxsize=1)
def _engine_entry() -> GearEntry:
    """The engine's own declarations as a gear entry (``workflows.engine.ENGINE_ENTRY``)."""
    return GearEntry.model_validate(ENGINE_ENTRY)


@lru_cache(maxsize=1)
def builtin() -> Declarations:
    """The declarations tao-khai itself carries: none. Every step type and workflow arrives in a
    gear's describe document (the host installs them from ``Offers``) or a test fixture; the engine
    offers components (``keep_best``'s ``select.checkpoint.best`` among them) but declares no step
    type.
    """
    return Declarations()


__all__ = [
    "BUILD_FORMS",
    "BUILD_RECORDS",
    "BUILD_STATES",
    "COMPONENTS_FILE",
    "COMPONENT_VALUES",
    "BuildReference",
    "ComponentDeclaration",
    "ComponentUses",
    "DeclaredDecision",
    "DecisionDeclaration",
    "Declarations",
    "GearDeclaration",
    "GearDecision",
    "GearDefaults",
    "GearEntry",
    "LAYOUT_STATE",
    "Layout",
    "RESERVED_DEFAULTS",
    "StepNames",
    "build_reference",
    "builtin",
    "check_build",
    "check_components",
    "check_entry",
    "check_layout",
    "check_states",
    "compact",
    "declarations",
    "install",
    "installed",
    "load_components",
    "method_levels",
    "methods_table",
    "placeholder",
]
