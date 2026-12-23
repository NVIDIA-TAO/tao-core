# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decision values a Job carries. The worker decides nothing from its own khai.core defaults.

The host (``khai.core.cv.resolved``) resolves every value a Job's work decides with from the CV defaults its
composition root loaded (``khai.core.cv.defaults.load(overrides)``), once, when it builds the Job, and sends them in
the PackJob. The worker reads them only here. A value the work needs and the Job lacks fails the Job with
``ValidationError`` (``invalid_arguments``: exit 2); there is no fallback to the image's copy of khai.core. So the
host and the worker cannot disagree, and changing a value needs no image rebuild.

| PackJob key                  | value                                                   | read by                                |
|------------------------------|---------------------------------------------------------|----------------------------------------|
| ``options.methods.<module>`` | ``{name, params}``: a module's method, full params      | method registry, gap analysis, mining, |
|                              | (checked against the method's declared contract)       | pseudo-labels, model-gear components   |
| ``options.embedding_space``  | ``{name, version}``: a model's own embedding space      | the model stack's ``Embedder``         |
| ``options.pool``             | ``{identity_policy}``                                   | the pool check (``profile``)           |
| ``options.datasets``         | ``{image_extensions}``                                  | ``probe``                              |
| ``scoring.tolerance``        | ``{relative, absolute}``                                | re-verified metrics                    |
| ``scoring.coco``             | ``{iou_thresholds, recall_points, area_ranges}``        | COCO matching and AP (``tasks``)       |
| ``scoring.retrieval``        | ``{block_scores}``                                      | retrieval ranking (``tasks``)          |
| ``scoring.options``          | the plan's task scoring options (a native Job; a        | the ``Evaluator``                      |
|                              | component's request carries its own)                    |                                        |

Worker-local settings that describe the image rather than decide anything (the CUDA smoke tensor, distribution
names, the pack module digest length, the self-check timeouts) stay in the image, read lazily where they are used.
"""
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from khai.core.cv.defaults import Coco as CocoValues  # schema models only
from khai.core.cv.defaults import EmbeddingSpace
from khai.core.cv.defaults import RetrievalScoring as RetrievalValues
from khai.core.cv.defaults import Tolerance as ToleranceValues
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ValidationError

METHODS, EMBEDDING_SPACE, POOL, DATASETS = "methods", "embedding_space", "pool", "datasets"   # PackJob.options keys
DECISION_OPTIONS = (METHODS, EMBEDDING_SPACE, POOL, DATASETS)
TOLERANCE, COCO, RETRIEVAL, TASK_OPTIONS = "tolerance", "coco", "retrieval", "options"  # PackJob.scoring keys
IDENTITY_POLICY, IMAGE_EXTENSIONS = "identity_policy", "image_extensions"


def missing(path: str) -> ValidationError:
    """The typed failure of a Job that lacks the decision value at ``path``."""
    return ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                           f"The Job carries no {path}: the host resolves it (the worker has no defaults of its own)",
                           {"path": path.split(".")})


def _checked(model: Any, value: Any, path: str) -> Any:
    """``value`` validated by a khai.core model; an invalid value fails the Job as ``invalid_arguments``."""
    try:
        return model.check(value, path)
    except ValueError as error:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, str(error), {"path": path.split(".")}) from error


def checked_params(module: str, name: str, params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Method ``name``'s complete params, validated against its params model (nothing is filled in)."""
    module = str(module)
    path = f"options.{METHODS}.{module}.params"
    if params is None:
        raise missing(path)
    model = _DECLARED_PARAMS.get((module, name))
    if model is None:
        raise ValidationError(ErrorCode.UNKNOWN_METHOD.value, f"No params contract for method {name!r} of module {module}")
    return dict(_checked(model, dict(params), path))


# The params models registered methods declare (``registry.register`` fills it): each method's own
# contract, reported by ``describe()`` under ``capabilities.methods``.
_DECLARED_PARAMS: dict[tuple[str, str], Any] = {}


@dataclass(frozen=True)
class MethodChoice:
    """The method a module uses in this Job and its complete params."""

    name: str
    params: Mapping[str, Any]

    def with_params(self, overrides: Mapping[str, Any]) -> "MethodChoice":
        """This choice with the keys of ``overrides`` that name its params on top (a Job's explicit mining policy)."""
        return MethodChoice(self.name, {key: overrides.get(key, value) for key, value in self.params.items()})


@dataclass(frozen=True)
class Tolerance:
    """How closely recomputed metrics must equal reported ones (float rounding)."""

    relative: float
    absolute: float

    def agree(self, recomputed: Mapping[str, float], reported: Mapping[str, float]) -> bool:
        """True when every recomputed metric equals the reported value within this tolerance."""
        return all(math.isclose(value, reported[key], rel_tol=self.relative, abs_tol=self.absolute)
                   for key, value in recomputed.items())


@dataclass(frozen=True)
class Coco:
    """COCO-style matching and AP: IoU thresholds (the first is a match when counting errors), the recall points of
    the interpolated AP and the object size bins (area upper bound in pixels, ``None``: unbounded), smallest first.
    """

    iou_thresholds: tuple[float, ...]
    recall_points: int
    area_ranges: tuple[tuple[str, float | None], ...]

    @property
    def match_iou(self) -> float:
        """The IoU of a match when counting errors and class confusions."""
        return self.iou_thresholds[0]

    def object_size(self, area: float) -> str:
        """The size bin of an area in pixels: the first bin whose upper bound exceeds it."""
        return next(name for name, limit in self.area_ranges if limit is None or area < limit)


@dataclass(frozen=True)
class Resolved:
    """One Job's decision values: its ``options`` and ``scoring`` (see the table above). Each accessor validates what
    it returns and raises ``ValidationError`` when the Job lacks it; only ``task_options`` may be absent.
    """

    options: Mapping[str, Any] = field(default_factory=dict)
    scoring: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def of(cls, job: Mapping[str, Any]) -> "Resolved":
        """The decision values of a PackJob: its ``options`` and ``scoring``."""
        return cls(job.get("options") or {}, job.get("scoring") or {})

    def _option(self, key: str) -> Any:
        """``options[key]``; a Job without it fails (``missing``)."""
        if key not in self.options:
            raise missing(f"options.{key}")
        return self.options[key]

    def _scoring(self, key: str) -> Any:
        """``scoring[key]``; a Job without it fails (``missing``)."""
        if key not in self.scoring:
            raise missing(f"scoring.{key}")
        return self.scoring[key]

    def method(self, module: str) -> MethodChoice:
        """The method ``module`` uses in this Job and its params (``options.methods.<module>``)."""
        module = str(module)
        choice = (self.options.get(METHODS) or {}).get(module)
        if not isinstance(choice, Mapping) or "name" not in choice:
            raise missing(f"options.{METHODS}.{module}")
        return MethodChoice(choice["name"], checked_params(module, choice["name"], choice.get("params")))

    def carried_method(self, module: str) -> MethodChoice:
        """The method ``module`` uses in this Job and its params as the Job carries them. A stack that reads the
        choice of a method another stack registers (a model's ``score`` reads the mining method the data stack
        selects with) has no contract to check them against here: it validates the params it reads itself.
        """
        module = str(module)
        choice = (self.options.get(METHODS) or {}).get(module)
        if not isinstance(choice, Mapping) or "name" not in choice or not isinstance(choice.get("params"), Mapping):
            raise missing(f"options.{METHODS}.{module}")
        return MethodChoice(choice["name"], dict(choice["params"]))

    def embedding_space(self) -> dict[str, Any]:
        """``{name, version}`` of a model's own embedding space."""
        return dict(_checked(EmbeddingSpace, self._option(EMBEDDING_SPACE), f"options.{EMBEDDING_SPACE}"))

    def identity_policy(self) -> str:
        """What "already used" means for pool samples across rounds."""
        policy = self._option(POOL).get(IDENTITY_POLICY)
        if not isinstance(policy, str) or not policy:
            raise missing(f"options.{POOL}.{IDENTITY_POLICY}")
        return policy

    def image_extensions(self) -> frozenset[str]:
        """The file suffixes the dataset services count as images."""
        extensions = self._option(DATASETS).get(IMAGE_EXTENSIONS)
        if not isinstance(extensions, list) or not extensions or not all(isinstance(e, str) for e in extensions):
            raise missing(f"options.{DATASETS}.{IMAGE_EXTENSIONS}")
        return frozenset(extension.lower() for extension in extensions)

    def tolerance(self) -> Tolerance:
        """How closely recomputed metrics must agree with reported ones (``scoring.tolerance``)."""
        values = _checked(ToleranceValues, self._scoring(TOLERANCE), f"scoring.{TOLERANCE}")
        return Tolerance(values["relative"], values["absolute"])

    def coco(self) -> Coco:
        """The COCO matching and AP protocol (``scoring.coco``)."""
        values = _checked(CocoValues, self._scoring(COCO), f"scoring.{COCO}")
        return Coco(tuple(values["iou_thresholds"]), values["recall_points"], tuple(values["area_ranges"].items()))

    def retrieval_block_scores(self) -> int:
        """How many search x gallery scores retrieval ranks at once (``scoring.retrieval.block_scores``)."""
        return _checked(RetrievalValues, self._scoring(RETRIEVAL), f"scoring.{RETRIEVAL}")["block_scores"]

    def task_options(self) -> Mapping[str, Any] | None:
        """The plan's task scoring options of a native Job (``None``: the binding's own)."""
        return self.scoring.get(TASK_OPTIONS)

    def native(self, task_options: Mapping[str, Any] | None) -> dict[str, Any]:
        """The decision values a native Job built from this one carries: its decision ``options`` and its ``scoring``
        with ``task_options`` (the component request's scoring options).
        """
        scoring = {key: value for key, value in self.scoring.items() if key != TASK_OPTIONS}
        if task_options is not None:
            scoring[TASK_OPTIONS] = dict(task_options)
        options = {key: self.options[key] for key in DECISION_OPTIONS if key in self.options}
        return {**({"options": options} if options else {}), **({"scoring": scoring} if scoring else {})}


NO_VALUES = Resolved()   # a pack or context outside a Job: every decision value is missing


__all__ = ["COCO", "DATASETS", "DECISION_OPTIONS", "EMBEDDING_SPACE", "METHODS", "NO_VALUES", "POOL", "TASK_OPTIONS",
           "TOLERANCE", "Coco", "MethodChoice", "Resolved", "Tolerance", "checked_params", "missing"]
