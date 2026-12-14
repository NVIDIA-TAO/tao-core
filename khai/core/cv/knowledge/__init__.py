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
    "COLLECTION_FOLDERS",
    "KNOWLEDGE_DIR",
    "PLAN_BASE_STAGE",
    "PLAN_COLLECTIONS",
    "PLAN_STAGE",
    "TAO_COLLECTIONS",
    "written_docs",
    "Fact",
    "FactKind",
    "KnowledgeDoc",
    "Registry",
    "REGISTRY_DIR",
    "load_registry",
]

REGISTRY_DIR = Path(__file__).parent / "registry"
# Hand-written knowledge (Markdown with front-matter), one folder per subject: models/<model>/, deft/, gears/.
# The knowledge build reads every *.md below it; adding a model's knowledge is adding files, no code.
KNOWLEDGE_DIR = Path(__file__).parent / "docs"
# The CV agent's context when it plans (pre-retrieval) holds every card whose front-matter stage is
# `plan-base` (short: what any plan needs, such as the request defaults) and the `plan` cards closest to
# the request (a model's pack, a workflow); every other card is found with knowledge_search when needed.
PLAN_STAGE = "plan"
PLAN_BASE_STAGE = "plan-base"
# The collections holding plan-stage cards (a model's, the DEFT workflows'); the gears' cards are searched.
PLAN_COLLECTIONS = ("khai-models", "khai-deft")

# The knowledge KHAI ships, one collection per subject: the folder of KNOWLEDGE_DIR it reads and what it
# holds. Each also holds the cards KHAI generates from this release's code (khai.harness.cv.knowledge_docs).
COLLECTIONS = {
    "khai-models": "KHAI models: model packs, presets, configuration fields, licence, measured results",
    "khai-deft": "The DEFT loop and composed workflows: steps, the plan request and intent, data layout",
    "khai-gears": "The data gear and model gear: methods (gap analysis, mining, ...), Astra, parameters",
}
COLLECTION_FOLDERS = {"khai-models": "models", "khai-deft": "deft", "khai-gears": "gears"}
# Built at a site from a tao-skill-bank checkout (`khai knowledge refresh --from skillbank:PATH@TAG`); not
# shipped.
TAO_COLLECTIONS = {
    "tao-models": (
        "TAO models: tasks, actions, backbones, hyperparameters with defaults and ranges, metrics, hardware"
    ),
    "tao-data": "TAO dataset and annotation formats, conversions and data skills",
    "tao-deploy": "TAO export, TensorRT engines and INT8 calibration",
}


@dataclass(frozen=True)
class KnowledgeDoc:
    """One Markdown knowledge source: its source id, collection, file name and text (front-matter included).
    KHAI's hand-written and generated cards and the tao-skill-bank conversion all produce these."""

    source_id: str
    collection: str
    name: str
    markdown: str


def written_docs(root: Path = KNOWLEDGE_DIR) -> tuple[KnowledgeDoc, ...]:
    """The hand-written cards: every ``*.md`` under ``root``'s collection folders, source id ``khai:`` and
    its path without the suffix (``khai:models/siglip2-pas/findings/deft-light``), in path order. A file
    outside a collection folder is an error (``ValueError``): it would be shipped nowhere."""
    folders = {folder: name for name, folder in COLLECTION_FOLDERS.items()}
    docs = []
    for path in sorted(root.rglob("*.md")):
        relative = path.relative_to(root)
        collection = folders.get(relative.parts[0]) if len(relative.parts) > 1 else None
        if collection is None:
            raise ValueError(f"{relative}: not in a knowledge folder ({', '.join(sorted(folders))})")
        docs.append(
            KnowledgeDoc(
                f"khai:{relative.with_suffix('').as_posix()}",
                collection,
                relative.as_posix(),
                path.read_text(encoding="utf-8"),
            )
        )
    return tuple(docs)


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
