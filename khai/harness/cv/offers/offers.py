# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The joined, read-only view of the configured images' ``khai-op describe`` documents.

``Offers.from_documents({image key: document})`` plus the config's routing (``ImageRouting``:
``default_image``, the ``operation_images`` overrides and the config's image order) answers which
image runs a Job (``image_for``, ``khai/harness/cv/site/``: a Job of a component an
image declares runs in that image, any other in an image that offers its operation, method and
model) and which step types of a workflow are not offered (``unoffered``: not declared, spending
an operation no image offers, or calling a component whose operation its image does not offer).
The gear declarations join as a union: an image describes only its own repo's, and a name two
images declare is refused (``duplicate_declaration``). The offers read only the store and never
guess: while a configured image has no document every query fails ``undescribed_image`` naming it
and how to fetch it. A site that has a compute fetches the missing documents itself before it
asks (``ExecutionSite.offers``: at the worker check, before a Job, and for planning).
"""

from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import PurePosixPath
from typing import Any

from khai.core.cv.schema.scorers import compatible
from khai.core.cv.schema.tasks import AnalyzerDeclaration
from khai.core.cv.validation import digest
from khai.core.cv.vocab import ErrorCode, Operation
from khai.core.cv.workflows.declarations import Declarations
from khai.core.cv.workflows.definitions import UNDECLARED_STEP
from khai.core.cv.workflows.steps import StepType, steps
from khai.core.errors import ValidationError
from khai.harness.cv.errors import fail
from khai.harness.cv.offers.catalog import DUPLICATE_DECLARATION as DUPLICATE_DECLARATION
from khai.harness.cv.offers.catalog import _joined, _joined_digests, _refuse_duplicates, _refuse_twice
from khai.harness.cv.offers.check import check_image, refuse_incompatible
from khai.harness.cv.offers.store import DescribeStore, digest_of

UNDESCRIBED_IMAGE = "undescribed_image"
_WORKFLOW_SECTIONS = ("baseline", "round", "final", "gate")

# The parsed views the describe documents produce — the joined catalogs and the installed
# ``Declarations`` — are cached in the process keyed by the configured routing and the tuple of
# the documents' sha256 (DESIGN §7.3): a changed document hashes differently and its joins
# rebuild; an unchanged set serves every query from the cache. Small and bounded: a process
# sees few distinct describe sets.
_PARSED: dict[tuple[Any, ...], dict[str, Any]] = {}
_PARSED_LIMIT = 16


@dataclass(frozen=True)
class ImageRouting:
    """How ``Offers.image_for`` settles what the documents leave open: an explicit
    ``operation_images`` override, then a packless Job's CPU image (empty
    ``capabilities.models``), then ``default_image``, then the config's ``order`` of image keys.
    None of them moves a Job of a component an image declares: that Job runs in its declarer."""

    default_image: str
    order: tuple[str, ...]
    operation_images: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class JobNeeds:
    """What a Job request needs of the image that runs it: its ``operation``, the ``method`` it names
    for the operation and that method's gear ``module`` (``Offers._job_method``, from the documents;
    None: none) and how it is bound to a model: ``model`` and
    ``pack`` of its payload. ``pack`` is what ``ModelRegistry.bind`` gave the binding: the model id
    for an image's built-in pack, the pack's folder (an absolute path) for a pack the Job brings,
    "" for a Job with no pack. ``component``: the component the Job runs
    (``payload.options.component``; "" when it names none) and ``declarer``: the one image the Job
    may run in because its document declares that component (``Offers._declarer``; None: any
    image that offers the Job). ``gear``: the gear whose home image a ``run_code`` Job asks for
    (``payload.options.request.gear``; None: any image). ``image``: the one image a ``read_source``
    Job names (``payload.options.request.image``; None: any image)."""

    operation: Any
    method: str | None = None
    model: str = ""
    pack: str = ""
    module: str | None = None
    component: str = ""
    declarer: str | None = None
    gear: str | None = None
    image: str | None = None

    @classmethod
    def of(cls, job: Mapping[str, Any]) -> "JobNeeds":
        """The needs of ``job`` (a Job request: its ``operation`` and ``payload``) that the Job
        states itself; which method it names for its operation the documents say
        (``Offers._job_method``)."""
        payload = _payload(job)
        options = payload.get("options") or {}
        request = options.get("request") if isinstance(options.get("request"), Mapping) else {}
        return cls(
            operation=job.get("operation") or payload.get("operation"),
            model=str(payload.get("model") or ""),
            pack=str(payload.get("pack") or ""),
            component=str(options.get("component") or ""),
            gear=request.get("gear") if isinstance(request.get("gear"), str) else None,
            image=request.get("image") if isinstance(request.get("image"), str) else None,
        )

    @property
    def packless(self) -> bool:
        """The Job runs no pack."""
        return not self.pack

    @property
    def builtin_model(self) -> str | None:
        """The model whose built-in pack the Job runs on — the image must have it; None for a Job
        with no pack or one that brings its own pack folder (any image that runs the operation
        loads it)."""
        if self.packless or PurePosixPath(self.pack).is_absolute():
            return None
        return self.model


@dataclass(frozen=True)
class Offers:
    """``documents``: image key -> its describe document; ``routing``: the configured images' tie-breaks
    (``ImageRouting.order`` names every configured image)."""

    documents: Mapping[str, Mapping[str, Any]]
    routing: ImageRouting

    @classmethod
    def from_documents(
        cls, documents: Mapping[str, Mapping[str, Any]], routing: ImageRouting
    ) -> "Offers":
        """The offers of ``documents`` (image key -> document) under ``routing``."""
        return cls(dict(documents), routing)

    @classmethod
    def configured(cls, execution: Any) -> "Offers":
        """The offers of ``execution``'s configured images (a ``GearExecution``): each image's document
        from ``DescribeStore(execution.root)``; an image without a stored document stays undescribed."""
        store = DescribeStore(execution.root)
        documents = {
            key: document
            for key, image in execution.images.items()
            if (document := store.load(digest_of(image))) is not None
        }
        refuse_incompatible([
            (key, check) for key, document in documents.items()
            if not (check := check_image(document)).ok
        ])
        routing = ImageRouting(
            execution.default_image, tuple(execution.images), execution.operation_images
        )
        if len(documents) == len(execution.images):
            _refuse_untied(documents, routing)
        return cls.from_documents(documents, routing)

    @property
    def undescribed(self) -> tuple[str, ...]:
        """The configured image keys that have no document."""
        return tuple(key for key in self.routing.order if key not in self.documents)

    def hardware_profiles(self) -> list[str]:
        """The hardware profile names the described images publish for a deployment's device
        (``khai.cv.hardware-profile.v1``: ``capabilities.gears.<gear>.hardware_profiles``, a name or
        ``{"name": ...}`` each). Empty when nothing publishes one — the non-local ``deployment.device``
        check then warns rather than refuses."""
        names = set()
        for document in self.documents.values():
            gears = (document.get("capabilities") or {}).get("gears") or {}
            for gear in gears.values():
                for entry in (gear or {}).get("hardware_profiles") or ():
                    name = entry.get("name") if isinstance(entry, Mapping) else entry
                    if isinstance(name, str) and name.strip():
                        names.add(name)
        return sorted(names)

    def check_described(self) -> None:
        """Raise ``undescribed_image`` when any configured image lacks its describe document
        (``_configured``, which names the images and how to fetch their documents)."""
        self._configured()

    def _configured(self) -> list[tuple[str, Mapping[str, Any]]]:
        """``(image key, document)`` of every configured image, in config order; ``undescribed_image``
        while one lacks a document."""
        missing = self.undescribed
        if missing:
            raise ValidationError(
                UNDESCRIBED_IMAGE,
                "Configured image(s) have no describe document in the store: "
                + ", ".join(missing)
                + ". Fetch each by running `khai-op describe --output` in its container"
                " (the gateway does this itself once a worker is connected to it) or ship"
                " describe/<digest>.json with the release",
                {"images": list(missing), "store": "state/describe"},
            )
        return [(key, self.documents[key]) for key in self.routing.order]

    @cached_property
    def _parsed_key(self) -> tuple[Any, ...]:
        """This set's cache slot in ``_PARSED``: the configured routing and each document's
        sha256 — the join's first-in-config-order wins, so the order is part of the key."""
        return (
            self.routing.default_image,
            tuple(self.routing.order),
            tuple(sorted(self.routing.operation_images.items())),
            tuple(sorted((key, digest(document)) for key, document in self.documents.items())),
        )

    def _parsed(self, name: str, build: Callable[[], Any]) -> Any:
        """The ``name`` view of this documents set, built once per ``_parsed_key`` (``_PARSED``);
        a ``build`` that raises stores nothing, so a refused set fails on every call."""
        views = _PARSED.get(self._parsed_key)
        if views is None:
            while len(_PARSED) >= _PARSED_LIMIT:
                _PARSED.pop(next(iter(_PARSED)))
            _PARSED[self._parsed_key] = views = {}
        if name not in views:
            views[name] = build()
        return views[name]

    def _view(self, name: str, build: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """``_parsed`` for a joined dict: a fresh copy per call (callers keep what they get)."""
        return deepcopy(self._parsed(name, build))

    def image_for(self, job: Mapping[str, Any], among: Iterable[str] | None = None) -> str:
        """The image key that runs ``job`` (a Job request: its ``operation`` and ``payload``);
        ``among`` restricts the asked images to a subset (the site uses it to keep an
        ``evaluate_predictions`` Job on the worker its predictions are on).

        A packless Job of an operation component that a described image declares in its
        ``components.yaml`` (``payload.options.component``) runs in that image and no other: only
        the declarer is asked, whatever else offers the operation. Every other Job (one bound to
        a model, one of a component no image declares, one that names no component) asks every
        configured image.

        Candidates are the asked images whose document lists the operation, the Job's method
        for it when the Job names one (``payload.options.methods.<module>.name``) and, for a Job on
        a built-in pack (``payload.pack`` names the model), its model in ``capabilities.models``. A
        Job that brings its own pack (``payload.pack`` is the pack's folder) matches on operation and
        method alone: no image lists that model. An image whose method for the Job is a registered
        skeleton (``built: false`` in its ``capabilities.methods`` entry) is no candidate. Of several
        candidates: for a ``decide`` Job the image that answers its component (``decision``), then
        an ``evaluate_predictions`` Job prefers the candidates whose published ``scorer_runtime``
        runs its staged bundle (``scorer_runtime_compatible``), then the ``operation_images``
        override, then for a packless Job the first with empty ``capabilities.models``, then
        ``default_image``, then config order. ``no_image_for_operation``
        when none offers the Job, naming the operation, method and built-in model, the component
        and its declarer when only that image was asked, the images that register the method
        without having built it, and what each asked image offers.
        """
        configured = self._configured()
        needs = JobNeeds.of(job)
        module, method = self._job_method(_payload(job), needs.operation)
        needs = replace(needs, module=module, method=method, declarer=self._declarer(needs))
        asked = [(key, document) for key, document in configured if needs.declarer in (None, key)]
        if among is not None:
            asked = [(key, document) for key, document in asked if key in among]
        candidates = [key for key, document in asked if _offers(document, needs)]
        if not candidates:
            raise _no_image(needs, asked)
        return self._chosen(candidates, needs, job)

    def _chosen(self, candidates: list[str], needs: JobNeeds, job: Mapping[str, Any]) -> str:
        """The one of ``candidates`` (image keys, in config order) that runs the Job of ``needs``."""
        if needs.operation == Operation.EVALUATE_PREDICTIONS.value:
            runnable = [key for key in candidates if self.scorer_runtime_compatible(key, job)]
            if runnable:
                candidates = runnable
        if needs.image and needs.image in candidates:
            return needs.image
        home = self._decision_image(needs) or self._gear_home(needs.gear)
        if home in candidates:
            return home
        override = self.routing.operation_images.get(needs.operation)
        if override in candidates:
            return override
        if needs.packless:
            for key in candidates:
                if not _models(self.documents[key]):
                    return key
        if self.routing.default_image in candidates:
            return self.routing.default_image
        return candidates[0]

    def _job_method(self, payload: Mapping[str, Any], operation: Any) -> tuple[str | None, str | None]:
        """``(gear module, method)`` that ``payload`` resolved for ``operation``: the entry of
        its ``options.methods`` (``<module>: {name, ...}``, in module order) whose module's
        methods a described image serves the operation with (``_serves``); ``(None, None)`` when
        the Job names no such method (the bound model's own operation, a dataset service, a
        decision, a choice the Job carries for another operation's selection).
        """
        chosen = (payload.get("options") or {}).get("methods") or {}
        for module in sorted(chosen):
            entry = chosen[module]
            name = entry.get("name") if isinstance(entry, Mapping) else None
            served = name and any(
                _serves(document, operation, f"{module}.{name}")
                for document in self.documents.values()
            )
            if served:
                return str(module), str(name)
        return None, None

    def _declarer(self, needs: JobNeeds) -> str | None:
        """The image whose document declares the operation component a packless Job runs
        (``components.yaml``: an entry with an ``operation``); ``None`` for a ``decide`` Job
        (``_decision_image``), a Job bound to a model, one that names no component and one whose
        component no described image declares."""
        if not needs.component and needs.packless:
            for key, _, entry in self._gears():
                if needs.operation in (entry.get("preparations") or {}):
                    return key
        if not needs.component or needs.operation == Operation.DECIDE.value:
            return None
        declared = self.components().get(needs.component)
        if declared is None:
            for candidate in self.components().values():
                entry = candidate["entry"]
                if entry.get("operation") != needs.operation:
                    continue
                prefix = f"{needs.operation}.{needs.model}"
                if (entry.get("bound") == "binding" and needs.component == prefix) or (
                    entry.get("bound") == "model" and needs.component.startswith(prefix + ".")
                ):
                    declared = candidate
                    break
        elif not needs.packless:
            return None
        if declared is None or (declared["entry"] or {}).get("operation") is None:
            return None
        return declared["image"]

    def _gear_home(self, gear: str | None) -> str | None:
        """The home image of ``gear`` (the first whose document carries its ``gear.yaml``), or None."""
        if not gear:
            return None
        for key, name, entry in self._gears():
            if name == gear and entry.get("gear"):
                return key
        return None

    def _decision_image(self, needs: JobNeeds) -> str | None:
        """The image that answers a ``decide`` Job's component; ``None`` for any other Job and for
        a component no described image declares."""
        if needs.operation != Operation.DECIDE.value:
            return None
        answering = self.decision(needs.component) if needs.component else None
        return answering["image"] if answering else None

    def models(self) -> dict[str, dict[str, Any]]:
        """The joined catalog: ``capabilities.catalog`` of every described configured image, by model
        id, in config order — an undescribed image contributes nothing (``image_for``/``missing``
        still refuse ``undescribed_image``; the catalog is read before the describes are fetched).
        The join is cached (``_view``).
        A model several images offer keeps the first image's manifest with ``operations`` the union
        over the images that offer it, in first-seen order (a model every image declares
        identically keeps its manifest's own order)."""
        return self._view("models", self._models)

    def _models(self) -> dict[str, dict[str, Any]]:
        joined: dict[str, dict[str, Any]] = {}
        for key in self.routing.order:
            document = self.documents.get(key)
            if document is None:
                continue
            catalog = (document.get("capabilities") or {}).get("catalog") or {}
            for model_id, manifest in catalog.items():
                if model_id in joined:
                    known = joined[model_id].get("operations", [])
                    joined[model_id]["operations"] = [
                        *known,
                        *[op for op in manifest.get("operations", []) if op not in known],
                    ]
                else:
                    joined[model_id] = dict(manifest)
        return joined

    def model(self, model_id: str) -> dict[str, Any]:
        """One model's joined manifest; ``unknown_model`` when no image's catalog offers it."""
        models = self.models()
        if model_id not in models:
            fail(
                ErrorCode.UNKNOWN_MODEL,
                f"Supported models are {', '.join(sorted(models))}",
            )
        return models[model_id]

    def configurations(self) -> dict[str, dict[str, Any]]:
        """The joined ``capabilities.configurations``: model id -> ``{"schema", "defaults",
        "tunable"}``. Like ``models()``, an undescribed image contributes nothing; of several
        images declaring one model the first in config order wins (a configuration cannot union
        the way operations do — the host binds one)."""
        return self._view("configurations", self._configurations)

    def _configurations(self) -> dict[str, dict[str, Any]]:
        joined: dict[str, dict[str, Any]] = {}
        for key in self.routing.order:
            document = self.documents.get(key)
            if document is None:
                continue
            capabilities = document.get("capabilities") or {}
            for model_id, entry in (capabilities.get("configurations") or {}).items():
                joined.setdefault(model_id, entry)
        return joined

    def configuration(self, model_id: str) -> dict[str, Any]:
        """One model's ``{"schema", "defaults", "tunable"}`` entry; ``unknown_model`` when no
        described image's ``capabilities.configurations`` declares it."""
        configurations = self.configurations()
        if model_id not in configurations:
            fail(
                ErrorCode.UNKNOWN_MODEL,
                f"Supported models are {', '.join(sorted(configurations))}",
            )
        return configurations[model_id]

    def methods(self) -> dict[str, dict[str, Any]]:
        """The joined ``capabilities.methods``: ``"<module>.<method>"`` -> ``{"operation",
        "schema", "defaults", "built"}``. Like ``configurations()``, an undescribed image
        contributes nothing and the first image in config order declaring a method wins (a params
        contract cannot union the way operations do — the host binds one)."""
        return self._view("methods", self._methods)

    def _methods(self) -> dict[str, dict[str, Any]]:
        joined: dict[str, dict[str, Any]] = {}
        marked: dict[str, tuple[str, str]] = {}  # module -> (method, image) marked module_default
        for key in self.routing.order:
            document = self.documents.get(key)
            if document is None:
                continue
            capabilities = document.get("capabilities") or {}
            for method_key, entry in (capabilities.get("methods") or {}).items():
                joined.setdefault(method_key, entry)
                if (entry or {}).get("module_default"):
                    module, _, method = method_key.partition(".")
                    if module in marked:
                        other_method, other_image = marked[module]
                        fail(
                            ErrorCode.AMBIGUOUS_METHOD_DEFAULT,
                            f"Images {other_image} and {key} both mark a method"
                            f" ({other_method}, {method}) as module {module}'s default",
                        )
                    marked[module] = (method, key)
        return joined

    def method(self, method_key: str) -> dict[str, Any]:
        """One method's ``{"operation", "schema", "defaults", "built", …}`` entry; ``unknown_method`` when no
        described image's ``capabilities.methods`` declares ``"<module>.<method>"``."""
        methods = self.methods()
        if method_key not in methods:
            fail(
                ErrorCode.UNKNOWN_METHOD,
                f"Supported methods are {', '.join(sorted(methods))}",
            )
        return methods[method_key]

    def modules(self) -> frozenset[str]:
        """Every module a described image declares: the ``<module>`` of each
        ``capabilities.methods`` key (``<module>.<method>``). A module is valid when it is one of
        these: tao-khai lists none."""
        return frozenset(key.partition(".")[0] for key in self.methods())

    def offered_operations(self) -> frozenset[str]:
        """Every operation a configured, described image offers; undescribed images contribute none."""
        return frozenset(
            operation
            for key in self.routing.order
            for operation in ((self.documents.get(key) or {}).get("operations") or {})
        )

    def unoffered(self, workflow: Mapping[str, Any], staged_roles: Iterable[str] = ()) -> dict[str, str]:
        """The step types of ``workflow`` (its ``baseline``/``round``/``final``/``gate`` entries)
        that are not offered, each with what it lacks: no installed declaration declares the
        step type (``UNDECLARED_STEP``); no configured image offers the operation it spends (the
        operation); or its ``build`` list names a declared component whose operation the image
        that declares the component does not offer, or whose ``uses.methods`` names a module no
        described image declares a method of (``_component_needs``: that image is the only one a
        Job of the component runs in, ``image_for``). A declared step that spends no operation
        and calls no such component is offered. A step a ``layout`` decision lays out has no
        ``build`` list to check: its Jobs are refused when they are routed."""
        offered = {key: set(document.get("operations") or {}) for key, document in self._configured()}
        everywhere = set().union(*offered.values())
        declared, described = steps(), _Described(self.components(), offered, self.modules())
        lacking = {}
        if any(staged_roles):
            needs = {Operation.PROBE, Operation.SNAPSHOT, Operation.CHECK_DISJOINT} - everywhere
            if needs:
                lacking["dataset staging"] = ", ".join(sorted(needs))
        for name in _step_names(workflow):
            step = declared.get(name)
            if step is None:
                lacking[name] = UNDECLARED_STEP
            elif step.operation is not None and str(step.operation) not in everywhere:
                lacking[name] = str(step.operation)
            elif needs := _component_needs(step, described):
                lacking[name] = "; ".join(needs)
        return dict(sorted(lacking.items()))

    def unbuilt_methods(
        self, workflow: Mapping[str, Any], resolved: Mapping[str, Any]
    ) -> dict[str, str]:
        """``{step type: "<module>.<method>"}`` for each step type of ``workflow`` (a workflow
        config) whose ``operation`` a resolved module method serves (``resolved``: the table
        ``method_defaults`` resolves, ``{module: {"default": <method>}}``) that no configured
        image offers as built. A step's Job names the first module of ``resolved``, in module
        order, whose default a described image serves the operation with (the Job's own pick,
        ``_job_method``); the method is unbuilt when every image serving it marks its
        ``capabilities.methods`` entry ``built: false`` — it could never be routed
        (``image_for`` takes no image whose method is a registered skeleton). Steps spending
        no operation, or whose resolved method no described image serves, are not checked
        here: ``unoffered`` covers an operation no image offers, and a Job naming no served
        method routes on the operation alone.
        """
        documents = list(self.documents.values())
        unbuilt = {}
        for name in _step_names(workflow):
            step = steps().get(name)
            operation = step.operation if step is not None else None
            if operation is None:
                continue
            for module in sorted(resolved):
                method = (resolved.get(module) or {}).get("default")
                key = f"{module}.{method}" if isinstance(method, str) else None
                if key is None or not any(
                    _serves(document, operation, key) for document in documents
                ):
                    continue
                if not any(
                    _serves(document, operation, key) and _built(document, module, method)
                    for document in documents
                ):
                    unbuilt[name] = key
                break
        return unbuilt

    def _gears(self) -> list[tuple[str, str, Mapping[str, Any]]]:
        """``(image key, entry name, entry)`` of every described configured image's
        ``capabilities.gears``, in config order; undescribed images contribute nothing. A
        ``gear.yaml`` for one gear, a step type, a workflow id or a component declared by two
        images is refused ``duplicate_declaration`` naming both."""
        found = []
        for key in self.routing.order:
            document = self.documents.get(key)
            if document is None:
                continue
            gears = (document.get("capabilities") or {}).get("gears") or {}
            for name, entry in gears.items():
                found.append((key, name, entry or {}))
        _refuse_duplicates(found)
        return found

    def declarations(self) -> Declarations | None:
        """The joined gear declarations of the configured images as a ``Declarations``
        (``_joined``: an image describes only its own repo's declarations, so the join is a union;
        a name two images declare is refused ``duplicate_declaration``). Two answers mean "no
        declarations" and they differ:

        - ``None`` while a configured image lacks its document: the site's gears are not known
          yet, and a partial catalog is worse than none, so the caller keeps what it has
          installed;
        - an empty ``Declarations`` when every configured image is described and none declares a
          gear: the site has no gear, and the caller installs that — a gear whose image left the
          config leaves the catalog with it. The parse is cached (``_parsed``): a changed
          document hashes differently and the join revalidates.
        """
        if self.undescribed:
            return None
        return self._parsed("declarations", self._declarations)

    def _declarations(self) -> Declarations:
        return Declarations.model_validate({"gears": _joined(self._gears())})

    def components(self) -> dict[str, dict[str, Any]]:
        """Every declared component as ``{name: {"image", "entry"}}``: the image whose document
        declared it (the repo that runs it) and its ``components.yaml`` entry (``operation``,
        ``uses``, ``summary`` and the ``request`` / ``result`` JSON Schemas). Undescribed images
        contribute nothing."""
        return self._view("components", self._components)

    def _components(self) -> dict[str, dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        for key, _, entry in self._gears():
            for name, spec in (entry.get("components") or {}).items():
                found[name] = {"image": key, "entry": spec}
        return found

    def provides(self) -> dict[str, dict[str, Any]]:
        """Every capability a ``{capability: name, of: bound_model}`` build entry may name: the
        joined ``capabilities.provides`` of the configured images, ``name -> {operation, bound,
        request, gives, image}`` (a name two images give is the first in config order, like
        ``methods``). Undescribed images contribute nothing."""
        return self._view("provides", self._provides)

    def _provides(self) -> dict[str, dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        for key, document in self._configured():
            for name, entry in ((document.get("capabilities") or {}).get("provides") or {}).items():
                found.setdefault(name, {**dict(entry or {}), "image": key})
        return found

    def unprovided_capabilities(self, workflow: Mapping[str, Any]) -> dict[str, str]:
        """``{step type: capability name}`` for every entry of a declared ``build`` list naming a
        capability no configured image provides (``provides``). ``of: task`` entries resolve to
        the engine's own components — every image runs them — so only ``of: bound_model``
        entries check ``provides``. A capability a ``layout`` decision's entries name is refused
        when the list is laid out (``capability_not_offered``)."""
        provided = set(self.provides())
        declared = steps()
        lacking = {}
        for name in _step_names(workflow):
            step = declared.get(name)
            for entry in (step.build if step is not None else None) or []:
                capability = entry.capability
                if (
                    capability is not None
                    and entry.of != "task"
                    and capability not in provided
                ):
                    lacking[name] = capability
        return dict(sorted(lacking.items()))

    def tasks(self) -> dict[str, dict[str, Any]]:
        """The joined ``capabilities.tasks``: task id -> ``{"sha256", "contract", "image"}`` (the
        task contract and its ``task_digest``, and the first configured image publishing it).
        One task id published by two images under different digests is ``task_digest_conflict``
        naming the images and digests — a plan must not guess which contract a Job runs against.
        Undescribed images contribute nothing."""
        return self._view("tasks", self._tasks)

    def _tasks(self) -> dict[str, dict[str, Any]]:
        return _joined_digests(
            self._capability("tasks"), ErrorCode.TASK_DIGEST_CONFLICT, "task contract"
        )

    def metrics(self) -> dict[str, dict[str, Any]]:
        """The joined ``capabilities.metrics``: metric id -> ``{"sha256", "definition", "image"}``
        (the metric definitions the site publishes: each image's task metrics plus its
        gear-declared ones). One id under two different definitions across images is
        ``metric_digest_conflict`` naming the images and digests. Undescribed images contribute
        nothing."""
        return self._view("metrics", self._metrics)

    def _metrics(self) -> dict[str, dict[str, Any]]:
        return _joined_digests(
            self._capability("metrics"), ErrorCode.METRIC_DIGEST_CONFLICT, "metric definition",
            document_key="definition",
        )

    def _capability(self, name: str) -> list[tuple[str, str, Mapping[str, Any]]]:
        """``(image key, entry id, entry)`` over ``capabilities.<name>`` of the described configured
        images, in config order; undescribed images contribute nothing."""
        found = []
        for key in self.routing.order:
            document = self.documents.get(key)
            if document is None:
                continue
            for entry_id, entry in ((document.get("capabilities") or {}).get(name) or {}).items():
                found.append((key, entry_id, entry or {}))
        return found

    def scorers(self) -> dict[str, dict[str, Any]]:
        """The joined ``capabilities.scoring``: task id -> ``{"scorer", "image"}`` plus the scorer
        bundle it ships in (``bundle``: the bundle's sha256, ``requires``: the runtime it needs —
        a describe document without bundles contributes the scorer name alone). Undescribed images
        contribute nothing."""
        return self._view("scorers", self._scorers)

    def _scorers(self) -> dict[str, dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        for key, task_id, entry in self._capability("scoring"):
            found.setdefault(
                task_id,
                {
                    "scorer": entry.get("scorer"),
                    "image": key,
                    **({"bundle": entry["bundle"], "requires": entry.get("requires") or {}}
                       if entry.get("bundle") else {}),
                },
            )
        return found

    def scorer_bundles(self) -> dict[str, dict[str, Any]]:
        """The joined ``capabilities.scorer_bundles``: bundle sha256 -> the bundle document, the
        first configured image publishing it winning (one digest can only name one document).
        Undescribed images contribute nothing."""
        return self._view("scorer_bundles", self._scorer_bundles)

    def _scorer_bundles(self) -> dict[str, dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        for key, sha256, entry in self._capability("scorer_bundles"):
            found.setdefault(sha256, dict(entry))
        return found

    def slots(self, model: str) -> dict[str, Any]:
        """The pack slots the stack publishing ``model`` offers a Job's ``overrides``: the joined
        ``capabilities.slots`` of the described images that list the model, slot name -> its base
        class. ``{}`` when no described image publishes the model or it offers no slots."""
        found: dict[str, Any] = {}
        for key in self.routing.order:
            document = self.documents.get(key)
            if document is None:
                continue
            capabilities = document.get("capabilities") or {}
            if model not in (capabilities.get("models") or ()):
                continue
            for table in (capabilities.get("slots") or {}).values():
                found.update(table or {})
        return dict(sorted(found.items()))

    def scorer_runtime(self, image_key: str) -> dict[str, Any]:
        """The image's published ``capabilities.scorer_runtime`` (``{python, numpy, api}``); ``{}``
        when it is undescribed or publishes none."""
        document = self.documents.get(image_key) or {}
        return dict((document.get("capabilities") or {}).get("scorer_runtime") or {})

    def scorer_runtime_compatible(self, image_key: str, request: Mapping[str, Any]) -> bool:
        """Whether ``image_key``'s published ``scorer_runtime`` satisfies the requires of the scorer
        bundle a Job request stages (``payload.scorer_bundle.sha256`` -> the joined bundle's
        ``requires`` + ``api``); True when the request names no bundle the site knows (normal
        placement decides)."""
        reference = ((request.get("payload") or {}).get("scorer_bundle") or {})
        sha256 = reference.get("sha256")
        bundle = self.scorer_bundles().get(sha256) if sha256 else None
        if bundle is None:
            return True
        runtime = self.scorer_runtime(image_key)
        if not runtime:
            return False
        return compatible({**(bundle.get("requires") or {}), "api": bundle.get("api")}, runtime)

    def task_analyzer(self, profile: str) -> dict[str, Any]:
        """The described analyzer's vocabulary and defaults; empty when no image declares one."""
        return self._view(f"task_analyzer:{profile}", lambda: self._task_analyzer(profile))

    def _task_analyzer(self, profile: str) -> dict[str, Any]:
        found = [
            (key, (document.get("capabilities") or {}).get("task_analyzers", {}).get(profile))
            for key, document in self.documents.items()
        ]
        declared = [(key, entry) for key, entry in found if entry is not None]
        _refuse_twice("task analyzer", ((profile, key) for key, _ in declared))
        if not declared:
            return {}
        key, entry = declared[0]
        checked = AnalyzerDeclaration.parse(entry, f"task analyzer {profile} of image {key}")
        return checked.model_dump(mode="json")

    def step_types(self) -> dict[str, dict[str, Any]]:
        """Every declared step type as ``{name: {"gear", "image", "entry"}}``: the gear it belongs
        to (its entry's ``gear`` field, ``None`` for the shared types, else the gear document it is
        filed under), the image whose document declared it (a step type two images declare is
        refused ``duplicate_declaration``) and the ``steps.yaml`` entry. Undescribed images
        contribute nothing."""
        return self._view("step_types", self._step_types)

    def _step_types(self) -> dict[str, dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        for key, gear_name, entry in self._gears():
            for name, spec in (entry.get("steps") or {}).items():
                if name in found:
                    continue
                spec = spec or {}
                found[name] = {
                    "gear": spec["gear"] if "gear" in spec else gear_name,
                    "image": key,
                    "entry": spec,
                }
        return found

    def workflows(self) -> dict[str, dict[str, Any]]:
        """Every declared workflow as ``{id: {"gear", "image", "config"}}``: the gear document it
        is filed under, the image whose document declared it (a workflow id two images declare is
        refused ``duplicate_declaration``) and the ``khai.cv.workflow.v1`` config. Undescribed
        images contribute nothing."""
        return self._view("workflows", self._workflows)

    def _workflows(self) -> dict[str, dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        for key, gear_name, entry in self._gears():
            for workflow_id, config in (entry.get("workflows") or {}).items():
                if workflow_id in found:
                    continue
                found[workflow_id] = {"gear": gear_name, "image": key, "config": config}
        return found

    def gears(self) -> dict[str, dict[str, Any]]:
        """Every declared gear's ``gear.yaml`` mapping by gear name (``name``, ``title``,
        ``addresses``, ``state``, ``workflow``, ``defaults``, ``result``, ``guide``, ``decisions``,
        ``skill``): the first image in config order whose document carries the gear's
        ``gear.yaml`` wins. Undescribed images contribute nothing."""
        return self._view("gears", self._gears_joined)

    def _gears_joined(self) -> dict[str, dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        for _, gear_name, entry in self._gears():
            declared = entry.get("gear")
            if declared:
                found.setdefault(str(declared.get("name") or gear_name), dict(declared))
        return found

    def gear(self, name: str) -> dict[str, Any]:
        """One gear's ``gear.yaml`` mapping; ``unknown_id`` naming the declared gears when no
        described image carries it."""
        gears = self.gears()
        if name not in gears:
            fail(
                ErrorCode.UNKNOWN_ID,
                f"Unknown gear {name!r}; the declared gears are {', '.join(sorted(gears))}",
            )
        return gears[name]

    def gear_images(self) -> dict[str, str]:
        """Each declared gear's home image: the first image in config order whose document
        carries the gear's ``gear.yaml``, by the gear's name."""
        homes: dict[str, str] = {}
        for key, gear_name, entry in self._gears():
            declared = entry.get("gear")
            if declared:
                homes.setdefault(str(declared.get("name") or gear_name), key)
        return homes

    def decision(self, name: str) -> dict[str, Any] | None:
        """Who answers the decision ``name`` — a ``gear.yaml`` decision point, or a decision
        component (one an image described for a point, a step type's ``layout`` or a
        ``components.yaml`` entry without an ``operation``):
        ``{"gear", "image", "component", "point"}``, the image being the one whose ``decide`` Job
        runs it. A described component runs in the image that registered it; a ``layout`` runs in
        the home image of its step type's gear (the image declaring the step type when it is of no
        gear). ``point`` is ``None`` for a layout and for a component no decision point names (a
        workflow's ``result``). ``None`` when no described image declares it."""
        for key, gear_name, entry in self._gears():
            for point, described in (entry.get("decisions") or {}).items():
                if name in (point, described.get("component")):
                    return {
                        "gear": gear_name,
                        "image": key,
                        "component": described["component"],
                        "point": point,
                    }
        return self._layout(name) or self._component(name)

    def _component(self, name: str) -> dict[str, Any] | None:
        """``decision`` for a ``components.yaml`` component without an ``operation`` (a decision no
        ``gear.yaml`` point names, such as a workflow's ``result``); ``None`` when no image
        declares it or its entry names an operation."""
        for key, gear_name, entry in self._gears():
            spec = (entry.get("components") or {}).get(name)
            if spec is not None and spec.get("operation") is None:
                return {"gear": gear_name, "image": key, "component": name, "point": None}
        return None

    def _layout(self, component: str) -> dict[str, Any] | None:
        """``decision`` for a step type's ``layout`` component; ``None`` when no step type names it."""
        homes = self.gear_images()
        for found in self.step_types().values():
            if (found["entry"] or {}).get("layout") == component:
                image = homes.get(found["gear"], found["image"])
                return {"gear": found["gear"], "image": image, "component": component, "point": None}
        return None


def _step_names(workflow: Mapping[str, Any]) -> list[str]:
    """The step type of every step entry of ``workflow``, in section order."""
    entries = [entry for section in _WORKFLOW_SECTIONS for entry in workflow.get(section) or []]
    return [str(entry["step"]) for entry in entries if isinstance(entry, Mapping) and entry.get("step")]


@dataclass(frozen=True)
class _Described:
    """What the configured images describe that a ``build`` list is checked against: the declared
    ``components`` (``Offers.components``), the operations each image offers (``offered``: image
    key -> its operations) and every described module (``Offers.modules``)."""

    components: Mapping[str, Mapping[str, Any]]
    offered: Mapping[str, set]
    modules: frozenset


def _component_needs(step: StepType, described: _Described) -> list[str]:
    """What the ``build`` list of ``step`` lacks, for each operation component it names by name
    (a ``components.yaml`` entry of a described image): the operation, the component and the
    image when that image's document does not offer the component's operation; the module and
    the component when its ``uses.methods`` names a module no described image declares a method
    of. A component named by reference, an engine component and a decision are not checked here."""
    built = [entry.model_dump() for entry in step.build or []]
    called = [entry.get("component") for entry in (*built, *(entry["prepare"] or {} for entry in built))]
    needs = []
    for name in called:
        found = described.components.get(name) if isinstance(name, str) else None
        entry = (found["entry"] or {}) if found else {}
        operation = entry.get("operation")
        if operation is None:
            continue
        if operation not in described.offered[found["image"]]:
            needs.append(f"{operation} for component {name} in image {found['image']}")
        for module in (entry.get("uses") or {}).get("methods") or []:
            if module not in described.modules:
                needs.append(f"a method of module {module} for component {name}")
    return needs


def _offers(document: Mapping[str, Any], needs: JobNeeds) -> bool:
    """Whether ``document`` offers the Job of ``needs``: its operation, its method when it names one
    (built: an image whose method is a registered skeleton does not offer the Job), and its model
    when it runs on the image's built-in pack."""
    if needs.operation not in (document.get("operations") or {}):
        return False
    if needs.method is not None:
        if needs.method not in _methods(document, needs.operation):
            return False
        if needs.module is not None and not _built(document, needs.module, needs.method):
            return False
    return needs.builtin_model is None or needs.builtin_model in _models(document)


def _built(document: Mapping[str, Any], module: str, method: str) -> bool:
    """Whether ``module.method`` is built in ``document``'s image: its ``capabilities.methods``
    entry does not say ``built: false`` (a document without the entry or the mark predates it and
    lists only what it runs)."""
    contracts = (document.get("capabilities") or {}).get("methods") or {}
    entry = contracts.get(f"{module}.{method}")
    return not isinstance(entry, Mapping) or entry.get("built") is not False


def _methods(document: Mapping[str, Any], operation: Any) -> set[str]:
    """Every method ``document`` lists for ``operation``, over its stacks."""
    stacks = (document.get("capabilities") or {}).get("stacks") or {}
    return {
        method
        for stack in stacks.values()
        for method in ((stack or {}).get(operation) or [])
    }


def _models(document: Mapping[str, Any]) -> list[str]:
    """``capabilities.models`` of ``document``."""
    return list((document.get("capabilities") or {}).get("models") or [])


def _payload(job: Mapping[str, Any]) -> Mapping[str, Any]:
    """The ``payload`` of a Job request (empty when it has none)."""
    payload = job.get("payload")
    return payload if isinstance(payload, Mapping) else {}


def _serves(document: Mapping[str, Any], operation: Any, method_key: str) -> bool:
    """Whether a Job of ``operation`` carries the choice ``"<module>.<method>"`` as its method, by
    ``document``: the module is one whose methods the image serves the operation with. A method
    of the module names the operation as its own (``capabilities.methods.<key>.operation``) or a
    stack lists it for the operation (``capabilities.stacks``). A document without method
    contracts names no module: there the Job's own method must be listed for the operation.
    """
    contracts = (document.get("capabilities") or {}).get("methods") or {}
    module, _, name = method_key.partition(".")
    listed = _methods(document, operation)
    if not contracts:
        return name in listed
    return any(
        key.partition(".")[0] == module
        and (entry.get("operation") == operation or key.partition(".")[2] in listed)
        for key, entry in contracts.items()
        if isinstance(entry, Mapping)
    )


def _not_built(needs: JobNeeds, asked: list[tuple[str, Mapping[str, Any]]]) -> list[str]:
    """The images of ``asked`` that register the Job's method for its operation without having
    built it (``built: false``); none for a Job that names no method."""
    if needs.method is None or needs.module is None:
        return []
    return [
        key
        for key, document in asked
        if needs.operation in (document.get("operations") or {})
        and needs.method in _methods(document, needs.operation)
        and not _built(document, needs.module, needs.method)
    ]


def _no_image(needs: JobNeeds, asked: list[tuple[str, Mapping[str, Any]]]) -> ValidationError:
    """``no_image_for_operation`` naming the operation, the method and the built-in model the Job of
    ``needs`` asks for, its component and the one image that declares it when only that image was
    asked (``asked``: the images the Job may run in), the images whose method for the Job is
    registered but not built (``not_built``) and what each asked image offers."""
    offers = {
        key: {"operations": sorted(document.get("operations") or {}), "models": _models(document)}
        for key, document in asked
    }
    not_built = _not_built(needs, asked)
    message = f"No configured image offers operation {needs.operation!r}"
    if needs.method is not None:
        message += f" with method {needs.method!r}"
    if needs.builtin_model is not None:
        message += f" on the built-in pack of model {needs.builtin_model!r}"
    if needs.declarer is not None:
        message += (
            f": component {needs.component!r} runs only in image {needs.declarer}, which declares"
            " it, and that image's describe document does not offer the Job"
        )
    if not_built:
        message += (
            f": {needs.module}.{needs.method} is registered but not built (built: false)"
            f" in image(s) {', '.join(not_built)}"
        )
    details = {
        "operation": needs.operation,
        "method": needs.method,
        "model": needs.builtin_model,
        "not_built": not_built,
        "offers": offers,
    }
    if needs.declarer is not None:
        details |= {"component": needs.component, "declarer": needs.declarer}
    return ValidationError(ErrorCode.NO_IMAGE_FOR_OPERATION.value, message, details)


def _refuse_untied(documents: Mapping[str, Mapping[str, Any]], routing: ImageRouting) -> None:
    """``invalid_config`` unless every ``operation_images`` entry breaks a real tie: its operation
    is offered by two or more configured images and its image is one of them. Any other entry
    names an operation the routing already decides from the describe documents alone."""
    untied = {}
    for operation, key in sorted(routing.operation_images.items()):
        offering = [name for name in routing.order if operation in (documents[name].get("operations") or ())]
        if len(offering) < 2 or key not in offering:
            untied[operation] = {"image": key, "offered_by": offering}
    if untied:
        raise ValidationError(
            "invalid_config",
            "execution.operation_images may only break a tie between images that offer "
            "the same operation; drop " + ", ".join(sorted(untied)),
            {"untied": untied},
        )
