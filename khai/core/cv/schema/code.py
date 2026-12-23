# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent-written code: the bundle every gear can run, how it is approved and the sandbox it runs in.

A code bundle (``khai.code-bundle.v1``, kind ``khai/code-bundle@1``) holds Python source files, the
entry class it runs, the kinds it reads and gives, its purpose and its lineage (the bundle it edits,
its author, why). Its identity is the digest of its canonical JSON (``bundle_digest``): editing makes
a new bundle that names the old one as its ``parent``. It never runs in a separate workbench image:
it is staged as a Job input (``inputs/<sha256>``, read only) of the image whose environment it needs
and applied in memory for that Job only (``khai.op.code``).

What a bundle may change decides who approves it (``approval_level``), enforced by the CV service:

- ``automatic``: read-only analysis and charts run within a budget, as evidence only;
- ``user``: a converter, a pack-slot override or a fix changes what a plan uses: the user approves a
  preview first, and it reaches a plan as a revision or a follow-up input;
- ``merge_request``: entering the foundation (``promoted``) only through a reviewed merge request.

A bundle's status in the plan store moves ``draft`` -> ``validated`` -> ``approved`` -> ``promoted``.
The sandbox (``SandboxPolicy``) is enforced by the worker, not by instructions: no network, no
credentials, read-only inputs, writes only to ``outputs/``, time and memory limits, never the sealed
benchmark. A run's ``CodeResources`` may lower those limits or ask for one GPU the plan holds —
never above the policy.
"""

import ast
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import Field, field_validator, model_validator

from khai.core.cv.document import Document
from khai.core.cv.schema.common import Text
from khai.core.cv.validation import canonical_json, digest
from khai.core.cv.vocab import Name
from khai.core.errors import ValidationError

CODE_BUNDLE_SCHEMA = "khai.code-bundle.v1"
CODE_FILES_SCHEMA = "khai.code-files.v1"  # the workspace manifest a ``run_code`` Job records
MAX_BUNDLE_FILES = 64
MAX_BUNDLE_BYTES = 1 << 20  # the sources of one bundle, at most
MAX_CODE_FILES = 128  # the output files a run's workspace manifest publishes, at most
MAX_CODE_FILE_BYTES = 1 << 30  # their bytes, at most
MAX_CODE_VARIANTS = 16  # a warm batch's variants, at most
MAX_CODE_VARIANT_BYTES = 32 * 1024  # their settings, canonical JSON, at most
MAX_INTERACTIVE_TURNS = 16  # a warm session's turns, at most (each charges the plan's quota)
MAX_INTERACTIVE_IDLE_S = 300  # how long a worker waits for the next turn's command, at most
MAX_SESSION_REPLY_BYTES = 32 * 1024  # one ``turn-<n>.json`` reply, canonical JSON, at most
SESSION_MESSAGE_VERSION = 1  # the ``schema_version`` of every session mailbox message
SESSION_CLOSED_FILE = "closed.json"  # the Job root's marker of how a session ended
SESSION_STARTED_FILE = "session-started.json"  # the worker's claim: this Job owns the session
SESSION_CLOSED_REASONS = ("idle", "limit", "closed", "failed", "cancelled")
_SESSION_ID_RE = re.compile(r"[a-f0-9]{32}")  # a service-issued session id (uuid4 hex)
# The error code of a failure the bundle's own code raised (``op/code.py`` types it): the only
# failure a bounded experiment study recovers as evidence — a generic ``op_failed`` also covers
# manifest and storage ends and is never a candidate's.
CODE_CANDIDATE_FAILED = "code_candidate_failed"
# Modules a bundle may not import (defense in depth: the worker's sandbox already has no network and
# no credentials): process control, raw sockets and the host's interpreter internals.
FORBIDDEN_IMPORTS = frozenset(
    {"socket", "subprocess", "ctypes", "multiprocessing", "urllib", "http", "requests"}
)


class BundlePurpose(Name):
    """What a bundle is for: the five cases agent-written code serves."""

    ANALYSIS = "analysis"  # statistics or a hypothesis test over a run's evidence: evidence only
    CHART = "chart"  # a figure of a run's metric series
    CONVERTER = "converter"  # an unsupported dataset format into a prepared one (a new dataset)
    OVERRIDE = "override"  # a pack slot's class replaced for one Job (``overrides``)
    FIX = "fix"  # a failed Job's code bug, patched on a forked pack


class BundleStatus(Name):
    """Where a bundle is in its life, as the plan store records it."""

    DRAFT = "draft"
    VALIDATED = "validated"
    APPROVED = "approved"
    PROMOTED = "promoted"


class ApprovalLevel(Name):
    """Who lets a bundle run where (``approval_level``)."""

    AUTOMATIC = "automatic"
    USER = "user"
    MERGE_REQUEST = "merge_request"


_LEVELS = {
    BundlePurpose.ANALYSIS: ApprovalLevel.AUTOMATIC,
    BundlePurpose.CHART: ApprovalLevel.AUTOMATIC,
    BundlePurpose.CONVERTER: ApprovalLevel.USER,
    BundlePurpose.OVERRIDE: ApprovalLevel.USER,
    BundlePurpose.FIX: ApprovalLevel.USER,
}


def approval_level(purpose: str) -> ApprovalLevel:
    """Who approves a bundle of ``purpose`` before a plan uses it (promotion is always a merge request)."""
    return _LEVELS[BundlePurpose(purpose)]


class Lineage(Document):
    """Where a bundle comes from: the bundle it edits (its digest; None for a first one), who wrote it
    and why."""

    parent: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    author: Text
    reason: Text


class CodeBundle(Document):
    """A bundle of Python sources (``files``: canonical relative ``.py`` path -> source), the class it
    runs (``entry``: ``<module>:<Class>``, the module one of its files), the kinds it reads and gives,
    its purpose and lineage."""

    schema_: Literal["khai.code-bundle.v1"] = Field(CODE_BUNDLE_SCHEMA, alias="schema")
    files: dict[str, str]
    entry: Text = Field(pattern=r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$")
    purpose: BundlePurpose
    reads: list[Text] = []
    gives: list[Text] = []
    lineage: Lineage

    @field_validator("files")
    @classmethod
    def _sources(cls, files: dict[str, str]) -> dict[str, str]:
        """At most ``MAX_BUNDLE_FILES`` canonical relative ``.py`` paths, ``MAX_BUNDLE_BYTES`` of source,
        each file valid Python importing nothing of ``FORBIDDEN_IMPORTS``."""
        if not files or len(files) > MAX_BUNDLE_FILES:
            raise ValueError(f"a bundle holds 1 to {MAX_BUNDLE_FILES} files")
        if sum(len(source.encode()) for source in files.values()) > MAX_BUNDLE_BYTES:
            raise ValueError(f"a bundle's sources are at most {MAX_BUNDLE_BYTES} bytes")
        for path, source in files.items():
            relative = PurePosixPath(path)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or str(relative) != path
                or relative.suffix != ".py"
            ):
                raise ValueError(f"{path!r} is not a canonical relative .py path")
            try:
                tree = ast.parse(source, filename=path)
            except SyntaxError as error:
                raise ValueError(f"{path} is not valid Python: {error.msg} (line {error.lineno})") from None
            for node in ast.walk(tree):
                names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else (
                    [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
                bad = sorted({name.split(".")[0] for name in names} & FORBIDDEN_IMPORTS)
                if bad:
                    raise ValueError(f"{path} imports {bad[0]}, which a bundle may not use")
        return files

    @model_validator(mode="after")
    def _entry_in_files(self):
        """The entry's module is one of the bundle's files."""
        module = self.entry.partition(":")[0]
        if (
            module_path(module) not in self.files
            and f"{module.replace('.', '/')}/__init__.py" not in self.files
        ):
            raise ValueError(f"the entry module {module} is none of the bundle's files")
        return self

    @property
    def level(self) -> ApprovalLevel:
        """Who approves this bundle before a plan uses it."""
        return approval_level(self.purpose)


def module_path(module: str) -> str:
    """The file a bundle module is in (``a.b`` -> ``a/b.py``)."""
    return module.replace(".", "/") + ".py"


def bundle_digest(bundle: Mapping[str, Any]) -> str:
    """A bundle's identity: the SHA-256 of its canonical JSON (the bytes it is staged as)."""
    return digest(dict(bundle))


def source_digest(files: Mapping[str, str]) -> str:
    """A bundle's sources' identity: the SHA-256 of their canonical JSON. Two bundles sharing every
    source but a different lineage share it (its ``sha256`` still differs)."""
    return digest(dict(files))


class CodeResources(Document):
    """What a ``run_code`` Job asks for (the ``code-run`` action's ``resources``, the ``run_code``
    step's option of the same JSON shape): ``gpu`` 0 (CPU), 1 or ``auto`` (1 iff ``requires_cuda``),
    whether the code needs CUDA, and optional ``time_s``/``memory_mb`` under the sandbox policy's
    (``code.sandbox``): above it is refused, never clamped. ``requires_cuda`` and ``gpu`` 0 are
    contradictory. Omitted, a Job keeps the policy default."""

    gpu: Literal[0, 1, "auto"] = "auto"
    requires_cuda: bool = False
    time_s: int | None = Field(None, ge=1)
    memory_mb: int | None = Field(None, ge=64)

    @field_validator("gpu", mode="before")
    @classmethod
    def _gpu_is_not_a_bool(cls, gpu: Any) -> Any:
        """``true``/``false`` and ``1.0`` are not GPU counts (a ``Literal`` still matches ``True``
        for 1 and ``1.0`` for 1)."""
        if isinstance(gpu, bool) or isinstance(gpu, float):
            raise ValueError("gpu is the integer 0, the integer 1 or 'auto'")
        return gpu

    @model_validator(mode="after")
    def _cuda_needs_a_gpu(self) -> "CodeResources":
        if self.requires_cuda and self.gpu == 0:
            raise ValueError("requires_cuda asks a GPU: gpu may not be 0")
        return self

    def resolved_gpu(self) -> int:
        """The GPU count the request resolves to: ``auto`` gives 1 iff ``requires_cuda``."""
        return self.gpu if isinstance(self.gpu, int) else int(self.requires_cuda)


def check_code_resources(
    parsed: CodeResources, policy: Mapping[str, Any], allocated: Sequence[str]
) -> None:
    """Refuse ``parsed`` above the sandbox ``policy`` (``code_gpu_denied`` for a GPU over its
    ``gpus``, ``code_resources_above_policy`` for ``memory_mb``/``time_s`` over it) or the devices
    the plan allocates (``gpu_devices`` — a plan pinning none allocates none to code, never
    substituted by ``all`` or host device 0). The service checks before its stage starts, the site
    again while it builds the worker spec; refused, never clamped."""
    want = parsed.resolved_gpu()
    if want > int(policy["gpus"]):
        raise ValidationError(
            "code_gpu_denied",
            f"A code bundle may ask at most {policy['gpus']} GPU(s) on this site",
            {"gpus": policy["gpus"]},
        )
    allocated = tuple(allocated or ())
    if want > len(allocated):
        raise ValidationError(
            "code_gpu_denied",
            "The plan allocates no GPU a code bundle may run on",
            {"gpu_devices": list(allocated) or None},
        )
    for name in ("memory_mb", "time_s"):
        asked = getattr(parsed, name)
        if asked is not None and asked > policy[name]:
            raise ValidationError(
                "code_resources_above_policy",
                f"A code bundle's {name} is at most the policy's {policy[name]}",
                {name: asked, "policy": policy[name]},
            )


def _artifact_paths(value: Any, name: str) -> Iterator[str]:
    """The dotted paths of every artifact reference ``{uri, sha256, schema}`` inside ``value``."""
    if isinstance(value, Mapping):
        if {"uri", "sha256", "schema"} <= set(value):
            yield name
            return
        for key, child in sorted(value.items()):
            yield from _artifact_paths(child, f"{name}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _artifact_paths(child, f"{name}.{index}")


def check_variants(variants: Any) -> list[dict[str, Any]]:
    """The warm-batch settings a ``run_code`` request takes (``variants``): a nonempty list of JSON
    objects — at most ``MAX_CODE_VARIANTS`` of them, ``MAX_CODE_VARIANT_BYTES`` of canonical JSON
    together — embedding no artifact reference (a variant names settings, never a file; files come
    through ``input``). ``ValueError`` for any other shape; the service refuses before the stage,
    the worker again in the Job."""
    if not isinstance(variants, list) or not variants or len(variants) > MAX_CODE_VARIANTS:
        raise ValueError(f"variants is a nonempty list of at most {MAX_CODE_VARIANTS} objects")
    for index, variant in enumerate(variants):
        if not isinstance(variant, dict):
            raise ValueError(f"variant {index} is not a JSON object")
    if len(canonical_json(variants).encode()) > MAX_CODE_VARIANT_BYTES:
        raise ValueError(f"variants are at most {MAX_CODE_VARIANT_BYTES} bytes together")
    for path in _artifact_paths(variants, "variants"):
        raise ValueError(f"variants embed an artifact reference at {path}")
    return list(variants)


def check_interactive(value: Any) -> dict[str, int]:
    """The ``interactive`` bounds a ``run_code`` request opens a warm session with: exactly
    ``{max_turns, idle_s}`` — ``max_turns`` 1..``MAX_INTERACTIVE_TURNS`` (each turn charges the
    plan's ``code.automatic_runs`` once, up front), ``idle_s`` 1..``MAX_INTERACTIVE_IDLE_S`` (how
    long the worker waits for the next command before closing ``idle``). A boolean is no integer.
    ``ValueError`` for any other shape."""
    if not isinstance(value, Mapping) or set(value) != {"max_turns", "idle_s"}:
        raise ValueError("interactive is exactly {max_turns, idle_s}")
    checked = {}
    for name, bound in (("max_turns", MAX_INTERACTIVE_TURNS), ("idle_s", MAX_INTERACTIVE_IDLE_S)):
        field = value[name]
        if not isinstance(field, int) or isinstance(field, bool) or not 1 <= field <= bound:
            raise ValueError(f"interactive.{name} is an integer 1..{bound}")
        checked[name] = field
    return checked


def check_session(value: Any) -> dict[str, Any]:
    """The session a worker receives in a ``run_code`` request's ``interactive``: the bounds plus
    the service-issued ``session_id`` (32 lowercase hex — the worker never trusts another shape).
    ``ValueError`` for any other shape."""
    if not isinstance(value, Mapping) or set(value) != {"max_turns", "idle_s", "session_id"}:
        raise ValueError("a session is exactly {max_turns, idle_s, session_id}")
    bounds = check_interactive({name: value[name] for name in ("max_turns", "idle_s")})
    session_id = value["session_id"]
    if not session_id_shape(session_id):
        raise ValueError("a session_id is 32 lowercase hex characters")
    return {**bounds, "session_id": session_id}


def session_id_shape(value: Any) -> bool:
    """``value`` is shaped like a session id (32 lowercase hex) — the guard a path segment gets."""
    return isinstance(value, str) and _SESSION_ID_RE.fullmatch(value) is not None


def session_turn_file(turn: int) -> str:
    """The reply file the worker writes for ``turn`` in the Job root (the session's mailbox)."""
    return f"turn-{turn}.json"


def session_next_file(turn: int) -> str:
    """The command file the host writes for ``turn`` in the Job root (the session's mailbox)."""
    return f"next-{turn}.json"


def check_session_command(value: Any, session_id: str) -> dict[str, Any]:
    """A ``next-<n>.json`` command: ``{schema_version, session_id, turn, settings}`` or
    ``{schema_version, session_id, turn, close: true}`` — exactly one of them, ``turn`` a strict
    integer 2 or more (turn 1 is the request's own variant, never a command). ``request_digest``
    is the host's idempotency marker: opaque to the worker, tolerated. ``ValueError`` for anything
    else — a malformed command fails the session, it is never skipped."""
    if not isinstance(value, Mapping):
        raise ValueError("a session command is an object")
    unknown = set(value) - {
        "schema_version", "session_id", "turn", "settings", "close", "request_digest",
    }
    if unknown:
        raise ValueError(f"a session command carries no {sorted(unknown)}")
    version = value.get("schema_version")
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version != SESSION_MESSAGE_VERSION
        or value.get("session_id") != session_id
    ):
        raise ValueError("a session command names its session and version")
    turn = value.get("turn")
    if not isinstance(turn, int) or isinstance(turn, bool) or turn < 2:
        raise ValueError("a session command's turn is an integer 2 or more")
    if "close" in value and value["close"] is not True:
        raise ValueError("a session command's close is true or absent")
    if ("settings" in value) == bool(value.get("close")):
        raise ValueError("a session command carries settings or close, not both")
    command = {"schema_version": SESSION_MESSAGE_VERSION, "session_id": session_id, "turn": turn}
    if "request_digest" in value:
        request_digest = value["request_digest"]
        if not isinstance(request_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", request_digest):
            raise ValueError("request_digest is 64 lowercase hex")
        command["request_digest"] = request_digest
    if "settings" in value:
        check_variants([value["settings"]])
        command["settings"] = value["settings"]
    else:
        command["close"] = True
    return command


def session_reply(value: Any, session_id: str) -> dict[str, Any] | None:
    """The ``turn-<n>.json`` a worker wrote, checked — ``None`` for anything malformed or another
    session's (a Job's files are untrusted data on the host)."""
    if (
        not isinstance(value, Mapping)
        or set(value) != {"schema_version", "session_id", "turn", "summary", "execution_key"}
        or value.get("schema_version") != SESSION_MESSAGE_VERSION
        or value.get("session_id") != session_id
    ):
        return None
    turn, key = value["turn"], value["execution_key"]
    if not isinstance(turn, int) or isinstance(turn, bool) or turn < 1:
        return None
    if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key):
        return None
    try:
        canonical_json(value["summary"])
    except (TypeError, ValueError):
        return None
    return {"turn": turn, "summary": value["summary"], "execution_key": key}


def session_closed(value: Any, session_id: str) -> dict[str, Any] | None:
    """The ``closed.json`` a worker wrote, checked — ``None`` when malformed or another session's."""
    if (
        not isinstance(value, Mapping)
        or set(value) - {"schema_version", "session_id", "turn", "reason"}
        or value.get("schema_version") != SESSION_MESSAGE_VERSION
        or value.get("session_id") != session_id
    ):
        return None
    turn, reason = value.get("turn"), value.get("reason")
    if not isinstance(turn, int) or isinstance(turn, bool) or turn < 0:
        return None
    if reason not in SESSION_CLOSED_REASONS:
        return None
    return {"turn": turn, "reason": reason}


def execution_identity(
    bundle: CodeBundle,
    inputs: Mapping[str, Mapping[str, Any]],
    image: str | None,
    resources: Any,
    variants: Any,
) -> dict[str, Any]:
    """What a ``run_code`` Job ran — provenance, not a cache key (``JobClient``'s idempotent replay
    stays the only replay): the verified bundle's ``source_digest``, entry, purpose and declared
    reads/gives, its inputs by name, digest and schema (never a URI), the image digest the host set
    (when known), its resources and its variants. Lineage and run ids are out: two bundles sharing
    every source but different lineage share a key."""
    return {
        "source_sha256": source_digest(bundle.files),
        "entry": bundle.entry,
        "purpose": str(bundle.purpose),
        "reads": list(bundle.reads),
        "gives": list(bundle.gives),
        "inputs": [
            {"name": name, "sha256": ref["sha256"], "schema": ref["schema"]}
            for name, ref in sorted(inputs.items())
        ],
        "image": image,
        "resources": resources,
        "variants": variants,
    }


def execution_key(identity: Mapping[str, Any]) -> str:
    """The canonical digest of an ``execution_identity`` — the run's execution identity."""
    return digest(dict(identity))


class SandboxPolicy(Document):
    """What a bundle's Job may use, enforced by the worker (its container) and khai-op: no network,
    no credentials, inputs read only, writes only to ``outputs/``, at most ``time_s`` seconds and
    ``memory_mb`` MB, ``gpus`` (0: none), and never the sealed benchmark."""

    network: Literal[False] = False
    credentials: Literal[False] = False
    benchmark: Literal[False] = False
    time_s: int = Field(1800, ge=1)
    memory_mb: int = Field(16384, ge=64)
    gpus: int = Field(0, ge=0)


class OverrideSpec(Document):
    """One pack slot replaced for one Job (a model config's ``overrides.<slot>``): the approved bundle
    and the class in it, which must subclass the slot's base. ``bundle`` is the bundle's digest, or
    the artifact reference a stored plan carries for it (the host expands the digest when it checks
    the reference); ``.bundle`` is always the digest."""

    bundle: Union[Annotated[Text, Field(pattern=r"^[0-9a-f]{64}$")], dict] = Field(union_mode="left_to_right")
    class_: Text = Field(alias="class", pattern=r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$")

    @model_validator(mode="before")
    @classmethod
    def _digest(cls, data: Any) -> Any:
        """A reference ``{uri, sha256, schema}`` stands for its digest."""
        if isinstance(data, Mapping) and isinstance(data.get("bundle"), Mapping):
            data = {**data, "bundle": data["bundle"].get("sha256")}
        return data


def bundle_references(value: Any) -> set[str]:
    """Every bundle digest ``value`` (a request, a step's options) names: an ``overrides`` entry's
    ``bundle`` or a ``run_code`` step's ``bundle``."""
    found: set[str] = set()
    if isinstance(value, Mapping):
        bundle = value.get("bundle")
        if isinstance(bundle, str) and len(bundle) == 64:
            found.add(bundle)
        elif isinstance(bundle, Mapping) and isinstance(bundle.get("sha256"), str):
            found.add(bundle["sha256"])
        for child in value.values():
            found |= bundle_references(child)
    elif isinstance(value, list):
        for child in value:
            found |= bundle_references(child)
    return found


__all__ = [
    "CODE_BUNDLE_SCHEMA",
    "CODE_CANDIDATE_FAILED",
    "CODE_FILES_SCHEMA",
    "FORBIDDEN_IMPORTS",
    "MAX_INTERACTIVE_IDLE_S",
    "MAX_INTERACTIVE_TURNS",
    "MAX_SESSION_REPLY_BYTES",
    "ApprovalLevel",
    "BundlePurpose",
    "BundleStatus",
    "CodeBundle",
    "CodeResources",
    "Lineage",
    "OverrideSpec",
    "SandboxPolicy",
    "approval_level",
    "bundle_digest",
    "bundle_references",
    "check_code_resources",
    "check_interactive",
    "check_session",
    "check_session_command",
    "check_variants",
    "execution_identity",
    "execution_key",
    "module_path",
    "SESSION_CLOSED_FILE",
    "SESSION_MESSAGE_VERSION",
    "SESSION_STARTED_FILE",
    "session_closed",
    "session_id_shape",
    "session_next_file",
    "session_reply",
    "session_turn_file",
    "source_digest",
]
