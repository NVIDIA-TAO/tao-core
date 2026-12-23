# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decision values a Job carries, resolved once from the CV defaults; the worker decides nothing itself.

When the host builds a Job (a component Job or a dataset service), it resolves every value the Job's work
decides with, once, from the defaults its composition root loaded
(``khai.core.cv.defaults.load(overrides)``),
and puts them in the PackJob. The worker (``khai.op.resolved``) reads them only from the Job and
fails it (``invalid_arguments``) when one it needs is missing. So the host and the worker cannot disagree,
and changing a value needs no image rebuild. The mapping lives here because both sides use it: the host to
build Jobs, the worker's tools to run a pack's scripts by hand with the same values.

PackJob key and value, and where it is resolved from:

- ``options.methods.<module>``: ``{name, params}``, the method with complete params, from
  ``methods.<module>`` with the request's ``method`` (``MethodSpec``) and ``configuration`` on top.
  ``methods`` (the described contracts, ``{"<module>.<method>": {"schema", "defaults"}}`` — the
  ``capabilities.methods`` a ``khai-op describe`` reports, joined by the host's ``Offers``) supplies
  each method's schema and defaults; a method no described contract declares is unknown — the
  params contracts live in the stack plug-ins.
- ``options.embedding_space``: ``{name, version}``, from ``packs.embedding_space``.
- ``options.pool``: ``{identity_policy}``, from ``planner.plan.reuse_identity``.
- ``options.datasets``: ``{image_extensions}``, from ``planner.datasets.image_extensions``.
- ``scoring.tolerance``: ``{relative, absolute}``, from ``packs.scoring.tolerance``.
- ``scoring.coco``: ``{iou_thresholds, recall_points, area_ranges}``, from ``packs.scoring.coco``.
- ``scoring.retrieval``: ``{block_scores}``, from ``packs.scoring.retrieval``.

A Job carries only what its work uses (``Uses``: the modules whose method it runs and the value groups);
``job_values`` resolves everything, for running a pack's scripts by hand.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from khai.core.cv.loading import load
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ValidationError
from khai.core.validation import validate_json

# PackJob.options keys
METHODS, EMBEDDING_SPACE, POOL, DATASETS = ("methods", "embedding_space", "pool", "datasets")
SCORING = "scoring"  # the PackJob field
TOLERANCE, COCO, RETRIEVAL = "tolerance", "coco", "retrieval"  # PackJob.scoring keys
# Request fields that override a method: MethodSpec, a policy
METHOD, CONFIGURATION = ("method", "configuration")


@dataclass(frozen=True)
class Uses:
    """What a Job's work decides with: the modules whose method it runs (``modules``: names the
    described images declare, text) and the value groups it reads (``values``: ``VALUE_GROUPS``).
    """

    modules: tuple = ()
    values: tuple = ()


def _merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """``base`` with ``override`` on top (nested mappings merge, other values replace)."""
    merged = deepcopy(dict(base))
    for key, value in override.items():
        nested = isinstance(value, Mapping) and isinstance(merged.get(key), Mapping)
        merged[key] = _merge(merged[key], value) if nested else deepcopy(value)
    return merged


def methods_table(defaults: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Each module's default method and the site's params overrides
    (``{module: {"default": method, method: overrides}}``): the site's ``methods`` section of
    ``defaults`` and, for a module it names no default for, the installed gears' declared one
    (``workflows.declarations.methods_table``, named by reference: that module imports this one).
    """
    return load("khai.core.cv.workflows.declarations:methods_table")(defaults)


def method_levels(defaults: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """``workflows.declarations.method_levels``, named by reference like ``methods_table``."""
    return load("khai.core.cv.workflows.declarations:method_levels")(defaults)


def _model_facts(model: Mapping[str, Any] | None) -> dict[str, tuple]:
    """The facts a method's ``default_for`` may name of a bound ``model`` (its manifest)."""
    model = model or {}
    facts = {
        field: tuple(model.get(field) or ()) for field in ("traits", "tasks")
    }
    if model.get("data_format"):
        facts["data_format"] = (model["data_format"],)
    return facts


def _claims_default(entry: Mapping[str, Any], facts: Mapping[str, tuple]) -> bool:
    """Whether a method's ``default_for`` matches ``facts``: for every key it names, the model
    states at least one listed value (``traits``, ``tasks``, ``data_format``)."""
    claim = entry.get("default_for")
    if not claim:
        return False
    return all(
        any(value in facts.get(field, ()) for value in values)
        for field, values in claim.items()
    )


def default_method(
    module: str,
    named: Mapping[str, Any],
    methods: Mapping[str, Any] | None = None,
) -> tuple[str | None, str]:
    """``(name, source)``: one level's choice of ``module``'s method, the first that names one.

    ``named`` holds the explicit levels in precedence order — ``request``, ``site``, ``model``
    (the bound model manifest's own methods) — plus ``model_facts`` (the manifest) and ``gear``
    (the declaring gear's ``gear.yaml`` default). Between ``model`` and ``gear`` sits a described
    method whose ``default_for`` matches the bound model's facts, and below ``gear`` one marked
    ``module_default`` in its own describe entry (``methods``: the joined
    ``capabilities.methods``); both report source ``method``. Two described methods claiming one
    module's default the same way is ``ambiguous_method_default``, naming both.
    """
    for source in ("request", "site", "model"):
        if named.get(source):
            return named[source], source
    offered = [
        key.rpartition(".")[2]
        for key, entry in (methods or {}).items()
        if key.partition(".")[0] == module and _claims_default(entry, _model_facts(named.get("model_facts")))
    ]
    if len(offered) > 1:
        raise ValidationError(
            ErrorCode.AMBIGUOUS_METHOD_DEFAULT.value,
            f"Methods {sorted(offered)} of module {module} each claim to be its default"
            f" for this model (default_for)",
            {"path": [METHODS, module], "methods": sorted(offered)},
        )
    if offered:
        return offered[0], "method"
    if named.get("gear"):
        return named["gear"], "default"
    marked = [
        key.rpartition(".")[2]
        for key, entry in (methods or {}).items()
        if key.partition(".")[0] == module and entry.get("module_default")
    ]
    if len(marked) > 1:
        raise ValidationError(
            ErrorCode.AMBIGUOUS_METHOD_DEFAULT.value,
            f"Methods {sorted(marked)} of module {module} are each marked its module's default",
            {"path": [METHODS, module], "methods": sorted(marked)},
        )
    if marked:
        return marked[0], "method"
    return None, "default"


def bound_levels(
    manifest: Mapping[str, Any] | None,
    module: str,
    levels: Mapping[str, Any],
) -> dict[str, Any]:
    """``default_method``'s ``named`` for a bound model and one module: the module's
    ``site``/``gear`` split (``method_levels``) with the bound model's manifest as its
    ``model`` level (the manifest's own ``methods.<module>``) and ``model_facts``."""
    manifest = manifest or {}
    return {
        "site": levels.get("site"),
        "model": (manifest.get("methods") or {}).get(module),
        "model_facts": manifest,
        "gear": levels.get("gear"),
    }


def method_choice(
    defaults: Mapping[str, Any],
    module: str,
    request: Mapping[str, Any] | None = None,
    methods: Mapping[str, Any] | None = None,
    *,
    selected: Mapping[str, Any] | None = None,
    model: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """``{name, params}`` of ``module`` for one Job: the request's ``method`` (``MethodSpec``) or the
    module's default method (``default_method``: the site's, the bound ``model``'s own, a described
    method's ``default_for`` match, the declaring gear's, a method marked ``module_default``).
    Its params are the described contract's defaults, with the deployment's
    ``methods.<module>.<method>`` values (the ``defaults.py`` values and the site's ``cv_defaults``),
    the request's ``configuration`` keys the schema names and the ``MethodSpec`` params on top,
    validated against the contract's schema. ``methods``: the described contracts
    (``{"<module>.<method>": {"schema", "defaults"}}``, ``Offers.methods()``); a method no described
    contract declares is ``unknown_method``, and so is a module the request names no method for and
    the defaults name no default for.
    """
    module, request = str(module), request or {}
    entry, spec = methods_table(defaults).get(module) or {}, request.get(METHOD) or {}
    selected = selected or {}
    levels = method_levels(defaults).get(module) or {}
    name = spec.get("name") or selected.get("name")
    if name is None:
        name, _ = default_method(module, bound_levels(model, module, levels), methods)
    if not name:
        raise ValidationError(
            ErrorCode.UNKNOWN_METHOD.value,
            f"No method for module {module}: the request names none, no installed gear declares"
            f" a default for it (gear.yaml methods) and the CV defaults name none"
            f" ({METHODS}.{module}.default)",
            {"path": [METHODS, module]},
        )
    contract = (methods or {}).get(f"{module}.{name}")
    if contract is None:
        raise ValidationError(
            ErrorCode.UNKNOWN_METHOD.value,
            f"No described contract for method {name!r} of module {module}"
            " (capabilities.methods of khai-op describe)",
            {"path": [METHODS, module, name]},
        )
    overrides = entry.get(name) or {}
    if selected.get("name") == name:
        overrides = _merge(overrides, selected.get("params") or {})
    return _contract_choice(contract, _Choice(module, name, overrides), request)


def method_choices(
    defaults: Mapping[str, Any],
    requested: Mapping[str, Any] | None,
    methods: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve a run's requested methods against image contracts, without changing site defaults.

    A step may specialize the resolved choice through its own method/configuration fields. Its
    complete Job values are still checked against the selected method's declared schema.
    """
    return {
        module: method_choice(defaults, module, {METHOD: spec}, methods=methods)
        for module, spec in (requested or {}).items()
    }


@dataclass(frozen=True)
class _Choice:
    """A module's chosen method before its params resolve: the module, the method's name and the
    deployment's values for it (``methods.<module>.<method>`` of the CV defaults).
    """

    module: str
    name: str
    overrides: Mapping[str, Any]


def _contract_choice(
    contract: Mapping[str, Any], choice: _Choice, request: Mapping[str, Any]
) -> dict[str, Any]:
    """``method_choice`` against a described contract (``{"schema", "defaults"}``): the contract's
    defaults, the deployment's values on top (``choice.overrides``), the request's
    ``configuration`` keys the schema names and the ``MethodSpec`` params on top, checked against
    the schema.
    """
    configuration = request.get(CONFIGURATION) or {}
    properties = (contract.get("schema") or {}).get("properties") or {}
    chosen = {key: configuration[key] for key in properties if key in configuration}
    given = (request.get(METHOD) or {}).get("params") or {}
    params = _merge(_merge(_merge(contract["defaults"], choice.overrides), chosen), given)
    try:
        validate_json(params, contract["schema"])
    except ValidationError as error:
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value,
            f"params of {choice.module}.{choice.name}: {error}",
            {"path": [METHODS, choice.module, choice.name]},
        ) from None
    return {"name": choice.name, "params": params}


def _value_group(defaults: Mapping[str, Any], group: str) -> Any:
    """One value group's resolved value (a PackJob ``options`` entry, or the ``scoring`` block)."""
    if group == EMBEDDING_SPACE:
        return dict(defaults["packs"]["embedding_space"])
    if group == POOL:
        return {"identity_policy": defaults["planner"]["plan"]["reuse_identity"]}
    if group == DATASETS:
        return {"image_extensions": list(defaults["planner"]["datasets"]["image_extensions"])}
    if group == SCORING:
        scoring = defaults["packs"]["scoring"]
        return {TOLERANCE: dict(scoring[TOLERANCE]), COCO: deepcopy(scoring[COCO]),
                RETRIEVAL: dict(scoring[RETRIEVAL])}
    raise ValueError(f"Unknown decision value group {group!r}")


def resolve(
    defaults: Mapping[str, Any],
    uses: Uses,
    request: Mapping[str, Any] | None = None,
    methods: Mapping[str, Any] | None = None,
    *,
    choices: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """``{options, scoring}``: the decision values a Job that ``uses`` them carries, resolved from
    ``defaults`` (the composition root's) with ``request``'s method overrides (``method_choice``) and
    the described method contracts ``methods`` (``Offers.methods()``). Empty groups are left out.
    A module whose method no described contract declares fails ``unknown_method``.
    """
    options: dict[str, Any] = {}
    if uses.modules:
        options[METHODS] = {
            str(module): method_choice(
                defaults, module, request, methods=methods,
                selected=(choices or {}).get(str(module)),
            )
            for module in uses.modules
        }
    options.update({group: _value_group(defaults, group) for group in uses.values if group != SCORING})
    values = {"options": options} if options else {}
    if SCORING in uses.values:
        values[SCORING] = _value_group(defaults, SCORING)
    return values


def with_values(payload: Mapping[str, Any], values: Mapping[str, Any]) -> dict[str, Any]:
    """``payload`` (a PackJob) with the resolved ``values`` merged into its ``options`` and ``scoring``."""
    merged = dict(payload)
    for field, value in values.items():
        merged[field] = {**(payload.get(field) or {}), **value}
    return merged


VALUE_GROUPS = (EMBEDDING_SPACE, POOL, DATASETS, SCORING)  # every value group a Job may carry


def job_values(defaults: Mapping[str, Any], methods: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Every decision value (the default method of each module ``defaults`` names one for), as
    ``{options, scoring}``: what a pack's scripts take as ``--values`` when they run by hand.
    ``methods``: the described contracts (``Offers.methods()`` or ``khai.op.registry.contracts()``);
    a module whose default method no described contract declares is ``unknown_method`` — except that
    with ``methods`` given, modules whose default method has no contract are left out, so a
    single-stack environment resolves the values its own methods offer.
    """
    table = methods_table(defaults)
    modules = tuple(module for module, entry in table.items() if entry.get("default"))
    if methods is not None:
        candidates = list(modules) + sorted(
            {key.partition(".")[0] for key in methods} - set(modules)
        )
        modules = tuple(
            module
            for module in candidates
            if f"{module}.{default_method(module, _site_levels(table, module), methods)[0]}"
            in methods
        )
    return resolve(defaults, Uses(modules, VALUE_GROUPS), methods=methods)


def _site_levels(table: Mapping[str, Any], module: str) -> dict[str, Any]:
    """``default_method``'s ``named`` for a module with no request/model: the site's own level
    is folded into the table's ``default``, so it stands in for ``site``/``gear`` here."""
    return {"site": (table.get(module) or {}).get("default")}


__all__ = [
    "COCO",
    "DATASETS",
    "EMBEDDING_SPACE",
    "METHODS",
    "POOL",
    "RETRIEVAL",
    "SCORING",
    "TOLERANCE",
    "Uses",
    "VALUE_GROUPS",
    "bound_levels",
    "job_values",
    "default_method",
    "method_choice",
    "method_choices",
    "method_levels",
    "methods_table",
    "resolve",
    "with_values",
]
