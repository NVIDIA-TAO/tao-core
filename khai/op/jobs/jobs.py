# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One Job inside the operation container: its artifact store, its context, its model binding and its component.

The runner sends a component's request with the Job (``PackJob.options``: ``component``, ``request``) and the decision
values the component's work uses (``options.methods`` ..., ``scoring``: ``resolved``); every artifact it
references is staged by sha256 in ``--inputs``. ``JobArtifacts`` reads them there and writes every new object
under ``<outputs>/objects/<sha256>`` (files the output manifest lists, for the host to read back), so the
component code runs unchanged: ``component(job)`` re-creates it, ``JobContext`` is what it may use.
"""
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO

from khai.core.cv.schema import CacheRef
from khai.core.cv.validation import PENDING_PREFIX, READ_CHUNK_BYTES, canonical_json, json_schema
from khai.core.cv.vocab import ArtifactSchema, ErrorCode, Operation
from khai.core.errors import ValidationError
from khai.op import plugins
from khai.op.jobs.binding import PackBinding
from khai.op.jobs.operations import ModelOperation  # noqa: F401  (re-export edge)
from khai.op.jobs.packs import PackModelSpec
from khai.op.loader import discover, pack_config
from khai.op.resolved import NO_VALUES, Resolved

OBJECTS_DIR = "objects"                        # <outputs>/objects/<sha256>: the objects a Job writes
CONTAINERS = frozenset({ArtifactSchema.DATASET, ArtifactSchema.RESULT, ArtifactSchema.REQUEST, ArtifactSchema.DELIVERY})
CACHE_REF = json_schema(CacheRef)
SHA256_PATTERN = CACHE_REF["properties"]["sha256"]["pattern"]
REFERENCE_FIELDS = frozenset(CACHE_REF["required"])


def is_reference(value: Any) -> bool:
    """Whether ``value`` is a reference ``{uri, sha256, schema}``."""
    return isinstance(value, dict) and set(value) == REFERENCE_FIELDS


class JobArtifacts:
    """A Job's content-addressed objects: the staged inputs (``inputs/<sha256>``, read only) and the objects it writes
    (``outputs/objects/<sha256>``, never rewritten). An object is verified against its digest on its first read in the
    Job; later reads of it reuse that check. A reference's URI is only a hint.
    """

    def __init__(self, inputs: str | Path, outputs: str | Path) -> None:
        self.inputs, self.root = Path(inputs).resolve(), Path(outputs).resolve() / OBJECTS_DIR
        self.schemas = {}                      # sha256 -> schema of every object this Job wrote
        self.verified = {}                     # sha256 -> its file, once its bytes matched the digest

    def put_file(self, path: str | Path, schema: str) -> dict[str, str]:
        """Write the file at ``path`` as an object of ``schema``; its reference."""
        with Path(path).open("rb") as stream:
            return self.put_stream(stream, schema)

    def put_json(self, value: Any, schema: str = ArtifactSchema.JSON) -> dict[str, str]:
        """Write ``value`` as canonical JSON (an object of ``schema``); its reference."""
        return self.put_stream(BytesIO(canonical_json(value).encode()), schema)

    def put_stream(self, stream: BinaryIO, schema: str) -> dict[str, str]:
        """Write ``stream``'s bytes under their digest (atomically; an existing object is kept); its reference."""
        self.root.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=self.root, prefix=PENDING_PREFIX)
        checksum = hashlib.sha256()
        try:
            with os.fdopen(fd, "wb") as output:
                for chunk in iter(lambda: stream.read(READ_CHUNK_BYTES), b""):
                    checksum.update(chunk)
                    output.write(chunk)
            sha = checksum.hexdigest()
            if not (self.root / sha).is_file():
                os.replace(temporary, self.root / sha)
            self.schemas[sha] = schema
            return {"uri": (self.root / sha).as_uri(), "sha256": sha, "schema": str(schema)}
        finally:
            Path(temporary).unlink(missing_ok=True)

    def path(self, reference: Mapping[str, str]) -> Path:
        """The verified local file of a reference: staged in the inputs, or written by this Job. Raises ValueError for
        a malformed reference or a digest mismatch, FileNotFoundError when the object is in neither place.
        """
        if not is_reference(reference) or not re.fullmatch(SHA256_PATTERN, reference["sha256"]):
            raise ValueError("Expected an artifact reference")
        sha = reference["sha256"]
        if sha in self.verified:
            return self.verified[sha]
        path = next((p for p in (self.inputs / sha, self.root / sha) if p.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"Artifact {sha} is not staged for this Job")
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Artifact digest mismatch: {path}")
        self.verified[sha] = path
        return path

    def read_json(self, reference: Mapping[str, str]) -> Any:
        """The JSON value of a reference's verified file."""
        return json.loads(self.path(reference).read_text())

    def references(self, value: Any) -> Iterator[dict[str, str]]:
        """Every reference in ``value`` and, through container artifacts, the references nested inside them."""
        if is_reference(value):
            yield value
            if value["schema"] in CONTAINERS:
                yield from self.references(self.read_json(value))
        elif isinstance(value, dict):
            for child in value.values():
                yield from self.references(child)
        elif isinstance(value, list):
            for child in value:
                yield from self.references(child)

    def verify_tree(self, value: Any) -> None:
        """Verify every reference in ``value``, and the references nested inside container artifacts."""
        for reference in self.references(value):
            self.path(reference)


@dataclass(frozen=True)
class JobContext:
    """What a component may use besides its request inside a Job: the Job's artifacts, a private workspace and the
    Job's decision values (``resolved``; outside a Job every value is missing).
    """

    artifacts: JobArtifacts
    workspace: Path
    resolved: Resolved = NO_VALUES


def pack_directory(job: Mapping[str, Any]) -> Path:
    """The pack a Job names: a pack directory this worker can read, or the image's built-in pack of that name (or of
    the model); ``ValidationError`` (``model_not_in_image``) when the image has none.
    """
    named = Path(job["pack"]) if job["pack"] else None
    if named is not None and named.is_dir():
        return named.resolve()
    packs = discover()
    model = job["pack"] or job["model"]
    if model not in packs:
        raise ValidationError(ErrorCode.MODEL_NOT_IN_IMAGE.value, f"Model {model} is not installed in this image")
    return packs[model]


def bind(job: Mapping[str, Any]) -> PackBinding:
    """The Job's model binding: the pack, its configuration (manifest defaults beneath the host's) and the host
    binding's identity (``options.binding_digest``); raises ValueError when the pack is another model's.
    """
    pack = pack_directory(job)
    spec = PackModelSpec(pack)
    if spec.id != job["model"]:
        raise ValueError(f"Job model {job['model']} differs from pack {spec.id}")
    return PackBinding(spec.id, pack, pack_config(spec.manifest, job["config"]),
                       (job.get("options") or {}).get("binding_digest", ""), spec)


def component(job: Mapping[str, Any]) -> Any:
    """The component a Job runs (``options.component``): the one the active stacks' providers offer for the Job —
    a model operation (``mine`` with a bound pack: ``MineOp``), the task's analyzer, the neighbour selector, the
    pool checker or a method component. ``ValidationError`` (``unknown_id``) when no provider offers it.
    """
    options, operation = job["options"], Operation(job["operation"])
    candidates = [candidate for provider in plugins.registries().components for candidate in provider(job)]
    found = next((c for c in candidates if c.descriptor.id == options["component"]), None)
    if found is None:
        raise ValidationError(ErrorCode.UNKNOWN_ID.value, f"Operation {operation.value} has no component {options['component']}")
    return found


def invoke(job: Mapping[str, Any], context: JobContext) -> dict[str, Any]:
    """Run the Job's component on its request (``options.request``), with the Job's context when it takes one."""
    found, request = component(job), job["options"]["request"]
    if hasattr(found, "invoke_with_context"):
        return found.invoke_with_context(request, context)
    return found.invoke(request)


__all__ = ["CONTAINERS", "JobArtifacts", "JobContext", "OBJECTS_DIR", "bind", "component", "invoke",
           "is_reference", "pack_directory"]
