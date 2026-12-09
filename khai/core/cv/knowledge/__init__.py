# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CV knowledge facts the agents and the gears read: the shipped registry plus an optional site layer.

``load_registry(site_dir)`` reads ``registry/*.yaml`` shipped with KHAI (layer ``core``) and, when given,
every ``*.yaml`` in ``site_dir`` (layer ``site``; an entry with a shipped id replaces it). Reading only:
nothing here writes, fetches or talks to a model.
"""

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Optional

import yaml

from khai.core.cv.knowledge.schema import RegistryDocument

__all__ = [
    "plain",
    "COLLECTIONS",
    "FINDINGS_DIR",
    "Fact",
    "FactKind",
    "KnowledgeDoc",
    "Registry",
    "REGISTRY_DIR",
    "load_registry",
]

REGISTRY_DIR = Path(__file__).parent / "registry"
FINDINGS_DIR = Path(__file__).parent / "findings"  # reviewed experiment results (Markdown with front-matter)

# The knowledge base's document collections and what each holds. tao-* come from TAO (tao-skill-bank at a
# release
# tag, TAO documentation pages); khai-* are generated from this release's code, registry and findings.
COLLECTIONS = {
    "tao-models": (
        "TAO models: tasks, actions, backbones, hyperparameters with defaults and ranges, metrics, hardware"
    ),
    "tao-data": "TAO dataset and annotation formats, conversions and data skills",
    "tao-deploy": "TAO export, TensorRT engines and INT8 calibration",
    "khai-methods": (
        "KHAI gear methods (gap analysis, mining, ...) and their parameters with this site's defaults"
    ),
    "khai-astra": "Astra, the VLM KHAI calls: where it is used, its settings and limits",
    "khai-formats": (
        "KHAI dataset formats: one card per task format and one per field, with valid and invalid rows"
    ),
    "khai-workflows": "KHAI workflows (DEFT loop, composed workflows), their steps and settings",
    "khai-recipes": "KHAI model packs: presets, variants, licence, measured results and alternatives",
    "khai-findings": "Reviewed experiment results with their conditions",
    "khai-errors": "KHAI error codes and what they mean",
}


@dataclass(frozen=True)
class KnowledgeDoc:
    """One generated Markdown knowledge source: its source id, collection, file name and text (front-matter
    included). KHAI's own cards and the tao-skill-bank conversion both produce these."""

    source_id: str
    collection: str
    name: str
    markdown: str


class FactKind(str, Enum):
    """The registry's entry lists (also the ``kind`` a fact is queried by)."""

    DEPLOY_SUPPORT = "deploy_support"
    BENCHMARK = "benchmarks"
    ALTERNATIVE = "alternatives"
    HPARAM_FINDING = "hparam_findings"
    LICENCE = "licences"
    FORMAT_FIELD = "format_fields"


@dataclass(frozen=True)
class Fact:
    """One registry entry: its kind, the layer it came from and its validated fields."""

    kind: FactKind
    layer: str  # "core" (shipped) or "site"
    entry: Mapping[str, Any] = field(repr=False)

    @property
    def id(self) -> str:
        return self.entry["id"]

    @property
    def model(self) -> str:
        return self.entry["model"]

    def ref(self) -> dict[str, str]:
        """What a caller records when it used this fact."""
        return {
            "id": self.id,
            "kind": self.kind.value,
            "layer": self.layer,
            "verified_at": self.entry["verified_at"],
        }

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind.value, "layer": self.layer, **_plain(self.entry)}


class Registry:
    """The merged registry; ``digest`` identifies its exact content (what a record of its use names)."""

    def __init__(self, facts: Iterable[Fact]) -> None:
        self._facts = tuple(sorted(facts, key=lambda fact: (fact.kind.value, fact.id)))
        payload = json.dumps([fact.to_json() for fact in self._facts], sort_keys=True, separators=(",", ":"))
        self.digest = hashlib.sha256(payload.encode()).hexdigest()

    def facts(
        self,
        kind: Optional[FactKind] = None,
        *,
        model: Optional[str] = None,
        precision: Optional[str] = None,
        platform: Optional[str] = None,
        parameter: Optional[str] = None,
    ) -> tuple[Fact, ...]:
        """The facts matching every filter given (exact values)."""
        wanted = {"model": model, "precision": precision, "platform": platform, "parameter": parameter}
        return tuple(
            fact
            for fact in self._facts
            if (kind is None or fact.kind is kind)
            and all(value is None or fact.entry.get(name) == value for name, value in wanted.items())
        )

    def get(self, fact_id: str) -> Optional[Fact]:
        """The fact with this id (ids are unique across kinds once merged), or None."""
        return next((fact for fact in self._facts if fact.id == fact_id), None)

    def licence(self, model: str) -> Optional[Mapping[str, Any]]:
        """The licence entry of a model, or None when the registry has none."""
        found = self.facts(FactKind.LICENCE, model=model)
        return found[0].entry if found else None

    def stale(self, *, before: date) -> tuple[Fact, ...]:
        """Facts last verified before ``before``."""
        return tuple(fact for fact in self._facts if date.fromisoformat(fact.entry["verified_at"]) < before)


def load_registry(site_dir: Optional[Path] = None) -> Registry:
    """The shipped registry, merged with a site directory's YAML files when given; ``ValueError`` names the
    file and the first invalid field."""
    merged: dict[str, Fact] = {}
    for layer, directory in (("core", REGISTRY_DIR), ("site", site_dir)):
        if directory is None:
            continue
        if not directory.is_dir():
            raise ValueError(f"The knowledge registry directory {directory} does not exist")
        seen: set[str] = set()
        for path in sorted(directory.glob("*.yaml")):
            for fact in _read(path, layer):
                if fact.id in seen:
                    raise ValueError(
                        f"Duplicate knowledge fact id {fact.id} in the {layer} registry ({path.name})"
                    )
                seen.add(fact.id)
                replaced = merged.get(fact.id)
                if replaced is not None and replaced.kind is not fact.kind:
                    raise ValueError(
                        f"The site entry {fact.id} ({fact.kind.value}) would replace a shipped "
                        f"{replaced.kind.value} entry"
                    )
                merged[fact.id] = fact
    return Registry(_one_licence_per_model(merged.values()))


def _one_licence_per_model(facts: Iterable[Fact]) -> list[Fact]:
    """A model has one licence: a site's licence replaces the shipped one; two in one layer are an error."""
    facts = list(facts)
    by_model: dict[str, list[Fact]] = {}
    for fact in facts:
        if fact.kind is FactKind.LICENCE:
            by_model.setdefault(fact.model, []).append(fact)
    dropped = set()
    for model, licences in by_model.items():
        if len(licences) == 1:
            continue
        site = [fact for fact in licences if fact.layer == "site"]
        if len(site) != 1 or len(licences) - len(site) > 1:
            raise ValueError(f"The knowledge registry has {len(licences)} licences for {model}; keep one")
        dropped |= {fact.id for fact in licences if fact.layer != "site"}
    return [fact for fact in facts if fact.id not in dropped]


def _read(path: Path, layer: str) -> list[Fact]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(
            f"Cannot read the knowledge registry file {path.name}: {type(error).__name__}"
        ) from None
    if not isinstance(data, dict):
        raise ValueError(f"The knowledge registry file {path.name} must be a mapping")
    try:
        json.dumps(data, allow_nan=False)
    except (TypeError, ValueError):
        raise ValueError(
            f"The knowledge registry file {path.name} must be plain JSON data (quote dates)"
        ) from None
    RegistryDocument.check(data, f"knowledge registry {path.name}")
    return [
        Fact(kind=FactKind(name), layer=layer, entry=_frozen(entry))
        for name in (kind.value for kind in FactKind)
        for entry in data.get(name, ())
    ]


def _frozen(value: Any) -> Any:
    """Read-only: a fact cannot change after its registry's digest was computed."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _frozen(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_frozen(item) for item in value)
    return value


def plain(value: Any) -> Any:
    """A fact entry (or part of one) as plain, mutable JSON data."""
    return _plain(value)


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value
