# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent-written code bundles (``khai.core.cv.schema.code``): proposed, approved, run, promoted.

The approval levels are enforced here, never left to an agent's instructions:

- ``propose`` checks a bundle (``CodeBundle``: valid sources, an entry among its files, no forbidden
  import), keeps it by its digest under the service's workspace and records it ``validated``;
- ``approve`` records the user's approval of a bundle whose level is ``user`` (a converter, an
  override, a fix) after the preview it returns was shown; an ``automatic`` bundle needs none;
- ``edit`` writes a child bundle of exact contextual edits (``{path, old, new}`` in order, one
  unambiguous match each) through ``propose`` — the parent's approval is never inherited;
- ``diff`` answers a bounded unified diff of two bundles' sources, ``read`` a bounded line window
  of one file;
- ``run`` runs a bundle on an idle task plan as a follow-up stage (the gearless ``run_code`` step,
  the bundle staged as its ``code`` input, its ``resources`` option the run's ``CodeResources``):
  an ``automatic`` bundle at most ``code.automatic_runs`` times per plan on its own, any other
  only once approved;
- ``read_source`` submits the engine's ``read_source`` step on an idle task plan — a module's
  source inside a named image, read-only, within the plan's ``code.automatic_runs`` budget — and
  answers a repeat of the same (image, module) read from the plan's own stages;
- ``promote`` records the merge request that brings an approved bundle into a gear's foundation
  (the service merges nothing: promotion is by review);
- ``check_references`` refuses a request that names a bundle (an ``overrides`` entry, a ``run_code``
  input) the owner has not approved;
- ``check_decision`` refuses a plan supervisor's decision or proposal naming a bundle at all: a
  bundle changes what a plan uses only through a revision the user approved.

Results that used a bundle are marked in their stage's step (``run_code``) and, for an override,
in the checkpoint the pack wrote (``applied_overrides``).
"""

import hashlib
import json
import re
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, urlparse

from khai.core.cv.kinds import CODE_BUNDLE
from khai.core.cv.schema.code import (
    CODE_FILES_SCHEMA,
    SESSION_MESSAGE_VERSION,
    ApprovalLevel,
    BundleStatus,
    CodeBundle,
    CodeResources,
    bundle_digest,
    bundle_references,
    check_code_resources,
    check_interactive,
    check_session_command,
    check_variants,
    source_digest,
)
from khai.core.cv.validation import atomic_json, canonical_json, digest
from khai.core.cv.vocab import ArtifactSchema
from khai.core.cv.workflows.engine import READ_SOURCE_STEP, RUN_CODE_STEP
from khai.core.errors import ConflictError, NotFoundError, ValidationError
from khai.harness.cv import code_sessions
from khai.harness.cv.loop.records import LoopStatus, Stage, StageStatus, StepStatus
from khai.harness.cv.loop.service.code_source import apply_edits, diff_files, slice_lines
from khai.harness.cv.loop.service.follow_up import FollowUps
from khai.harness.cv.loop.service.state import (
    READ_SOURCE_WORKFLOW,
    RUN_CODE_WORKFLOW,
    ServiceState,
    is_study_stage,
)
from khai.harness.cv.loop.store import StoredBundle
from khai.harness.cv.runner.cache import is_reference

CODE_DIR = "code"  # <workspace>/code/<sha256>.json: the bundles, as staged
CODE_WORKSPACE_SLOT = "code_workspace"  # the slot a ``run_code`` step's files manifest gives
_MODULE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*")
_MAX_COMPARE_STAGES = 8  # a ``code-compare`` looks at this many stage positions, at most
_MAX_SUMMARY_BYTES = 4096  # a ``code-compare`` summary preview, canonical UTF8, at most
MAX_INVENTORY = 32  # the files a study scope's workspace inventory names, at most


def _safe_file_name(name: Any) -> bool:
    """``name`` is a safe canonical relative file name — never absolute, no ``..``/``.``
    segment, no separators that collapse, no control characters or ``:``, at most 256
    bytes — the only names a workspace inventory may show."""
    if (
        not isinstance(name, str)
        or not name
        or len(name) > 256
        or "\\" in name
        or ":" in name
        or any(ord(char) < 0x20 or ord(char) == 0x7F for char in name)
    ):
        return False
    parts = PurePosixPath(name).parts
    return (
        not name.startswith("/")
        and ".." not in parts
        and "." not in parts
        and "/".join(parts) == name
    )


def _stage_at(stages: Iterable[Any], plan_id: str, position: int) -> Any:
    """The plan's stage at ``position``: ``from_stage_unknown`` when it has none,
    ``from_stage_ambiguous`` when attempts repeated the position (a repeat never silently
    resolves to the first of them)."""
    found = [stage for stage in stages if stage.position == position]
    if not found:
        raise NotFoundError(
            "from_stage_unknown",
            f"Plan {plan_id} has no stage at position {position}",
            {"plan_id": plan_id, "from_stage": position},
        )
    if len(found) > 1:
        raise ValidationError(
            "from_stage_ambiguous",
            f"Plan {plan_id} ran more than one stage at position {position}",
            {"plan_id": plan_id, "from_stage": position, "attempts": len(found)},
        )
    return found[0]


def _bounded_summary(summary: Any) -> tuple[Any, bool]:
    """A run's ``summary`` previewed for ``compare``: itself while its canonical UTF8 fits
    ``_MAX_SUMMARY_BYTES``, else those bytes' prefix as an excerpt and the truncated flag."""
    if summary is None:
        return None, False
    raw = canonical_json(summary).encode()
    if len(raw) <= _MAX_SUMMARY_BYTES:
        return summary, False
    # ``ignore`` drops an incomplete trailing sequence: the excerpt re-encodes to at most the cap
    return raw[:_MAX_SUMMARY_BYTES].decode("utf-8", "ignore"), True


def _write_bundle(path: Path, document: Mapping[str, Any]) -> None:
    """The bundle's canonical bytes at ``path``, once: identical bytes already there are not
    rewritten, anything else is written by the atomic JSON writer (its canonical bytes are what
    the digest names)."""
    canonical = canonical_json(document).encode()
    if not path.exists() or path.read_bytes() != canonical:
        atomic_json(path, document)


def _find(value: Any, match: Any) -> dict[str, Any] | None:
    """The first dict nested in ``value`` (depth first) for which ``match`` holds."""
    if isinstance(value, dict):
        if match(value):
            return value
        for child in value.values():
            found = _find(child, match)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find(child, match)
            if found is not None:
                return found
    return None


def _expand_overrides(value: Any, owned: Any) -> None:
    """Rewrite every ``{bundle: <digest>, class: ...}`` entry in ``value`` (a step's ``overrides``)
    so ``bundle`` is the stored bundle's artifact reference — the Job's input collector stages it
    (a plain ``bundle`` digest without ``class``, a ``run_code`` step's, is left: it stages
    through the run's ``code`` input)."""
    if isinstance(value, dict):
        bundle = value.get("bundle")
        if isinstance(bundle, str) and len(bundle) == 64 and "class" in value:
            stored = owned(bundle)
            value["bundle"] = {
                "uri": stored.uri,
                "sha256": stored.sha256,
                "schema": ArtifactSchema.CODE_BUNDLE.value,
            }
        for child in value.values():
            _expand_overrides(child, owned)
    elif isinstance(value, list):
        for child in value:
            _expand_overrides(child, owned)


class CodeBundles:
    """One owner's code bundles; ``follow_ups`` runs one on an idle task plan."""

    def __init__(self, state: ServiceState, follow_ups: FollowUps) -> None:
        self._state = state
        self._follow_ups = follow_ups

    def propose(self, bundle: Any) -> dict[str, Any]:
        """Check ``bundle`` and keep it ``validated``; its digest, level and preview."""
        try:
            parsed = CodeBundle.parse(bundle, "code bundle")
        except ValueError as error:
            raise ValidationError("invalid_code_bundle", str(error)) from None
        document = parsed.model_dump(mode="json", by_alias=True)
        sha256 = bundle_digest(document)
        parent = parsed.lineage.parent
        if parent is not None and self._owned(parent) is None:
            raise NotFoundError(
                "code_bundle_unknown", f"The parent bundle {parent} is not one of yours", {"parent": parent}
            )
        folder = self._state.workspace / CODE_DIR
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{sha256}.json"
        _write_bundle(path, document)
        stored = self._state.store.bundle(sha256)
        if stored is None:
            stored = StoredBundle(
                sha256, self._state.owner, parsed.purpose, BundleStatus.VALIDATED.value,
                parsed.lineage.author, parsed.lineage.reason, parent, path.as_uri(), self._state.clock(),
            )
            self._state.store.put_bundle(stored)
        return self._view(stored, parsed)

    def approve(self, sha256: str) -> dict[str, Any]:
        """Record the user's approval of bundle ``sha256`` (its preview was shown); ``code_bundle_unknown``
        for one that is not the owner's. Its stored bytes verify before the record moves."""
        stored = self._require(sha256)
        bundle = self._document(stored)
        if stored.status in (BundleStatus.VALIDATED.value, BundleStatus.DRAFT.value):
            stored = replace(stored, status=BundleStatus.APPROVED.value, approved_at=self._state.clock())
            self._state.store.put_bundle(stored)
        return self._view(stored, bundle)

    def promote(self, sha256: str, merge_request: str) -> dict[str, Any]:
        """Record the merge request that promotes approved bundle ``sha256`` into its gear;
        ``code_bundle_not_approved`` before the user approved it. Its stored bytes verify before
        the record moves."""
        stored = self._require(sha256)
        bundle = self._document(stored)
        if stored.status not in (BundleStatus.APPROVED.value, BundleStatus.PROMOTED.value):
            raise ConflictError(
                "code_bundle_not_approved", f"Bundle {sha256} is not approved", {"status": stored.status}
            )
        stored = replace(stored, status=BundleStatus.PROMOTED.value, promotion=merge_request)
        self._state.store.put_bundle(stored)
        return self._view(stored, bundle)

    def edit(self, sha256: str, edits: Any, reason: str) -> dict[str, Any]:
        """Edit bundle ``sha256`` by a list of exact contextual ``{path, old, new}`` edits into a
        child bundle (lineage ``parent`` ``sha256``, ``author`` ``"agent"``, ``reason``), proposed
        like any bundle: checked, kept ``validated`` — a parent's approval is never inherited, a
        ``user`` child needs the user's approval again. ``invalid_code_edit`` for a malformed,
        stale, ambiguous or no-op edit, a path traversal, an empty ``old`` naming a file that
        exists, a deletion whose ``old`` is not the whole file, or an ``invalid_code_bundle``
        result."""
        parent = self._document(self._require(sha256))
        try:
            files = apply_edits(parent.files, edits)
        except ValueError as error:
            raise ValidationError("invalid_code_edit", str(error)) from None
        child = {
            "schema": "khai.code-bundle.v1",
            "files": files,
            "entry": parent.entry,
            "purpose": parent.purpose,
            "reads": list(parent.reads),
            "gives": list(parent.gives),
            "lineage": {"parent": sha256, "author": "agent", "reason": reason},
        }
        return self.propose(child)

    def diff(self, sha256: str, other: str) -> dict[str, Any]:
        """The bounded unified diff of bundle ``sha256``'s sources onto ``other``'s: the changed
        paths, each one's ``change`` and ``diff`` text (``truncated`` when the bounds cut it), and
        each side's ``source_sha256`` and ``digest`` — both named bundles the owner's
        (``code_bundle_unknown`` otherwise)."""
        first = self._document(self._require(sha256))
        second = self._document(self._require(other))
        answer = {
            "sha256": sha256,
            "other": other,
            "source_sha256": source_digest(first.files),
            "other_source_sha256": source_digest(second.files),
            **diff_files(first.files, second.files),
        }
        return {**answer, "digest": digest(answer)}

    def check_resources(self, resources: Any, plan_id: str | None = None) -> dict[str, Any] | None:
        """A run's ``resources`` as the step option's value: ``CodeResources`` parsed and checked
        against the sandbox policy and the plan's allocated devices before the stage starts
        (``check_code_resources`` — ``invalid_arguments`` for a malformed or contradictory one,
        ``code_gpu_denied`` for a GPU above ``code.sandbox.gpus`` or none the plan allocates,
        ``code_resources_above_policy`` for ``memory_mb``/``time_s`` above the policy — refused,
        never clamped); ``None`` for none asked (the policy default holds)."""
        if resources is None:
            return None
        try:
            parsed = CodeResources.parse(resources, "code resources")
        except ValueError as error:
            raise ValidationError("invalid_arguments", str(error)) from None
        attempts = self._state.store.attempts(plan_id) if plan_id is not None else ()
        allocated = (attempts[-1].gears.get("gpu_devices") if attempts else None) or ()
        check_code_resources(parsed, self._state.context.defaults["code"]["sandbox"], allocated)
        return parsed.model_dump(mode="json", exclude_defaults=True)

    @staticmethod
    def _check_variants(variants: Any) -> list[dict[str, Any]] | None:
        """A run's ``variants`` as the step option's value: ``check_variants`` (a nonempty list of
        JSON objects, bounded count and bytes, no embedded artifact reference — ``invalid_arguments``
        otherwise); ``None`` for none (the Job calls ``run`` once)."""
        if variants is None:
            return None
        try:
            return check_variants(variants)
        except ValueError as error:
            raise ValidationError("invalid_arguments", str(error)) from None

    def _check_interactive(
        self, interactive: Any, variants: list | None
    ) -> dict[str, Any] | None:
        """A run's ``interactive`` as the step option's value: ``check_interactive``'s bounds plus
        the service-issued ``session_id`` (uuid4 hex — the only issuer; a caller never names one).
        The session needs the site's Job folders for its mailbox (``code_session_unavailable``
        when the service keeps none) and its first turn up front: ``variants`` is then exactly one
        settings object — ``invalid_arguments`` for a malformed bounds object or a
        missing/multi-variant start. ``None`` for none (a plain or batch run)."""
        if interactive is None:
            return None
        try:
            bounds = check_interactive(interactive)
        except ValueError as error:
            raise ValidationError("invalid_arguments", str(error)) from None
        code_sessions.sessions_root(self._state.ports.job_folders)  # code_session_unavailable
        if variants is None or len(variants) != 1:
            raise ValidationError(
                "invalid_arguments",
                "an interactive run starts with exactly one variant's settings (the first turn)",
            )
        return {**bounds, "session_id": uuid.uuid4().hex}

    def session(self, plan_id: str, session_id: Any) -> dict[str, Any]:
        """The live state of the plan's ``run_code`` session ``session_id`` (read-only) — the
        worker's own words: ``state`` ``starting``/``waiting``/``running``/``closed`` (``gone``
        when its Job folder was swept — never a success), ``turn`` the last completed turn, its
        bounded ``summary`` and ``execution_key``, the close ``reason`` — and ``stage_status``,
        the stage's own word: ``closed`` is the worker's, ``stage_status`` is what confirms it."""
        self._state.owned_plan(plan_id)
        code_sessions.sessions_root(self._state.ports.job_folders)  # code_session_unavailable
        view = code_sessions.session_view(self._state.ports.job_folders, session_id)
        if (
            view is None
            or view["binding"]["plan_id"] != plan_id
            or view["binding"]["owner"] != self._state.owner
        ):
            raise NotFoundError(
                "code_session_unknown", f"No code session {session_id}",
                {"session_id": session_id},
            )
        summary, truncated = _bounded_summary(view.get("summary"))
        stage_status = self._session_stage(plan_id, session_id)
        state, reason = view["state"], view["reason"]
        if (
            stage_status in (StageStatus.FAILED.value, StageStatus.CANCELLED.value)
            and state not in ("closed", "gone")
        ):
            # the Job ended without writing closed.json — the stage's word ends the session,
            # not a session that reports "starting" forever
            state, reason = "closed", stage_status
        return {
            "plan_id": plan_id, "session_id": session_id, "state": state,
            "turn": view["turn"], "summary": summary, "summary_truncated": truncated,
            "execution_key": view["execution_key"], "reason": reason,
            "stage_status": stage_status,
        }

    def advance(
        self,
        plan_id: str,
        session_id: Any,
        turn: Any,
        settings: Any,
        close: Any,
        idempotency_key: str,
    ) -> dict[str, Any]:
        """Queue the session's ``turn`` command — the immutable ``next-<turn>.json`` in its Job
        folder — a queued acknowledgement only: the reply reaches ``code-session`` when the
        worker finishes it. ``settings`` or ``close`` (exactly one); ``turn`` the last completed
        turn + 1, 2 or more (turn 1 is the run's own variant), at most the session's
        ``max_turns``. A ``closed``/``gone`` session or a terminal plan takes no more
        (``code_session_closed``); ``code_session_conflict`` for a turn that is not next or a
        filed command that differs — a retry of the same call re-reads it fine (``request_digest``
        is the call's key). The worker may close between this check and the file: the reply and
        the stage's final result stay authoritative."""
        plan = self._state.owned_plan(plan_id)
        if plan.status not in (
            LoopStatus.QUEUED, LoopStatus.RUNNING, LoopStatus.AWAITING_DECISION, LoopStatus.IDLE,
        ):
            raise ConflictError(
                "code_session_closed",
                f"Plan {plan_id} is {plan.status.value}: a session takes no more turns",
                {"plan_id": plan_id, "status": plan.status.value},
            )
        code_sessions.sessions_root(self._state.ports.job_folders)  # code_session_unavailable
        view = code_sessions.session_view(self._state.ports.job_folders, session_id)
        if (
            view is None
            or view["binding"]["plan_id"] != plan_id
            or view["binding"]["owner"] != self._state.owner
        ):
            raise NotFoundError(
                "code_session_unknown", f"No code session {session_id}",
                {"session_id": session_id},
            )
        if view["state"] in ("closed", "gone"):
            raise ConflictError(
                "code_session_closed",
                f"Session {session_id} is {view['state']}: it takes no more turns",
                {"session_id": session_id, "state": view["state"], "reason": view["reason"]},
            )
        stage_status = self._session_stage(plan_id, session_id)
        if stage_status is not None and stage_status != StageStatus.RUNNING.value:
            raise ConflictError(  # the stage carrying the session is over: no more commands
                "code_session_closed",
                f"Session {session_id}'s stage is {stage_status}: it takes no more turns",
                {"session_id": session_id, "stage_status": stage_status},
            )
        if not isinstance(turn, int) or isinstance(turn, bool) or turn < 2:
            raise ValidationError(
                "invalid_arguments", "turn is the next turn's number, 2 or more"
            )
        expected = view["turn"] + 1
        if turn != expected or turn > view["binding"]["max_turns"]:
            raise ConflictError(
                "code_session_conflict",
                f"turn {turn} is not the session's next turn "
                f"({expected} of at most {view['binding']['max_turns']})",
                {"session_id": session_id, "turn": turn, "expected": expected},
            )
        if not isinstance(close, bool):
            raise ValidationError("invalid_arguments", "code-next's close is a boolean")
        if (settings is not None) == close:
            raise ValidationError(
                "invalid_arguments", "code-next carries settings or close, not both"
            )
        command = {
            "schema_version": SESSION_MESSAGE_VERSION, "session_id": session_id, "turn": turn,
            "request_digest": digest(idempotency_key),
            **({"settings": settings} if settings is not None else {"close": True}),
        }
        try:
            command = check_session_command(command, session_id)
        except ValueError as error:
            raise ValidationError("invalid_arguments", str(error)) from None
        code_sessions.write_command(self._state.ports.job_folders, session_id, turn, command)
        return {
            "plan_id": plan_id, "session_id": session_id, "turn": turn,
            "close": close, "queued": True,
        }

    def _session_stage(self, plan_id: str, session_id: str) -> str | None:
        """The status of the stage whose recorded run_code request names this session — its
        workflow step's ``interactive`` option carries the session id — or None before any
        stage's record does (the confirmed word on the Job, distinct from the session files'
        own account)."""
        for stage in self._state.store.stages(plan_id):
            for step in self._state.store.steps(stage):
                job = step.job if isinstance(step.job, Mapping) else {}
                if job.get("gear") != RUN_CODE_WORKFLOW:
                    continue
                workflow = job.get("workflow") or {}
                specs = (
                    spec
                    for part in ("baseline", "round", "final")
                    for spec in (workflow.get(part) or ())
                )
                if any(
                    isinstance(spec.get("interactive"), Mapping)
                    and spec["interactive"].get("session_id") == session_id
                    for spec in specs
                ):
                    return stage.status.value
        return None

    def _workspace_stage(self, plan_id: str, position: int) -> dict[str, Any]:
        self._input_stage(plan_id, position)
        return {"from_stage": position, "slot": CODE_WORKSPACE_SLOT}

    def _input_stage(self, plan_id: str, position: int) -> Stage:
        """The stage a run's ``from_stage`` asks for: an earlier stage of the
        same plan that ran a bundle to success — its ``code_workspace`` slot holds the files
        manifest the stage's Job recorded. ``from_stage_unknown`` when the plan has no stage at
        ``position``, ``from_stage_slot_missing`` when it is no succeeded ``run_code`` stage (a
        model never names a path: the input resolves to the slot's stored refs only)."""
        stage = _stage_at(self._state.store.stages(plan_id), plan_id, position)
        if stage.workflow != RUN_CODE_WORKFLOW or stage.status is not StageStatus.SUCCEEDED:
            raise ValidationError(
                "from_stage_slot_missing",
                f"Stage {position} ({stage.workflow}, {stage.status.value}) is no finished run_code stage",
                {"from_stage": position, "stage": stage.workflow, "status": stage.status.value},
            )
        if is_study_stage(self._state.store, plan_id, position):
            raise ValidationError(
                "study_evidence_only",
                f"Stage {position} is a study's trial: its workspace is evidence,"
                " never a stage's input",
                {"from_stage": position},
            )
        return stage

    def input_workspace(self, plan_id: str, position: int) -> tuple[dict, dict]:
        """Read the verified reference and manifest once, enforcing the evidence-only boundary."""
        stage = self._input_stage(plan_id, position)
        ref = self.workspace_ref(stage.outcome or {})
        if ref is None:
            raise ValidationError(
                "from_stage_slot_missing",
                f"Stage {position} ({stage.workflow}) recorded no workspace files manifest",
                {"from_stage": position, "stage": stage.workflow},
            )
        return ref, self._workspace_manifest(ref)

    def workspace_pin(self, plan_id: str, position: int) -> dict[str, Any]:
        """The workspace a study pins on the plan's ``run_code`` stage at ``position``
        (``_workspace_stage``'s checks — ``from_stage_unknown``/``from_stage_ambiguous``/
        ``from_stage_slot_missing``, the last also when the stage recorded no files manifest or
        it cannot be read): the manifest's verified ``{from_stage, slot, uri, sha256}``."""
        ref, _ = self.input_workspace(plan_id, position)
        return {
            "from_stage": position,
            "slot": CODE_WORKSPACE_SLOT,
            "uri": ref["uri"],
            "sha256": ref["sha256"],
        }

    def workspace_inventory(self, plan_id: str, position: int) -> dict[str, Any]:
        """The bounded inventory of the workspace a study pins on the plan's ``run_code`` stage
        at ``position`` — the same verified files manifest ``workspace_pin`` reads: each file's
        safe relative ``name`` and ``sha256`` (at most ``MAX_INVENTORY`` of them — never a URI
        or the file's data), the manifest's full ``artifact_count`` and its ``sha256`` (the
        digest that stays the workspace's authoritative identity)."""
        ref, manifest = self.input_workspace(plan_id, position)
        files = manifest.get("files") or {}
        return {
            "sha256": ref["sha256"],
            "artifact_count": len(files),
            "artifacts": [
                {"name": name, "sha256": files[name]["sha256"]}
                for name in sorted(files)
                if _safe_file_name(name)
                and isinstance(files[name], Mapping)
                and re.fullmatch(r"[0-9a-f]{64}", str(files[name].get("sha256") or ""))
            ][:MAX_INVENTORY],
        }

    def manifest(self, reference: Mapping[str, Any]) -> dict[str, Any]:
        """The verified files manifest a ``code_workspace`` reference names."""
        return self._workspace_manifest(reference)

    def _slot_stage(self, plan_id: str, slot: str) -> dict[str, Any]:
        """The ``{from_stage, slot}`` input a run's ``of`` asks for: the latest earlier stage of the
        same plan that gave ``slot`` in its recorded outcome — its stored refs resolve the input,
        never a path a model named. ``from_stage_slot_missing`` when no stage gave it."""
        for stage in sorted(
            self._state.store.stages(plan_id), key=lambda stage: stage.position, reverse=True
        ):
            if stage.status is not StageStatus.SUCCEEDED or is_study_stage(
                self._state.store, plan_id, stage.position
            ):
                continue  # a study trial's outputs stay evidence, never a run's input
            artifacts = (stage.outcome or {}).get("artifacts") or {}
            gave = (artifacts.get("slots") or {}).get(slot, artifacts.get(slot))
            if gave:
                return {"from_stage": stage.position, "slot": slot}
        raise ValidationError(
            "from_stage_slot_missing",
            f"No stage of plan {plan_id} gave slot {slot!r}",
            {"plan_id": plan_id, "slot": slot},
        )

    def read(
        self,
        sha256: str | None,
        path: str | None = None,
        start: int | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """One bundle (its sources, status and lineage), every bundle of the owner (no sources,
        ``sha256`` omitted), or a bounded line window of one of a bundle's files (``path``,
        ``start`` 1-based, ``limit`` lines). ``invalid_arguments`` when ``start``/``limit`` name no
        file, ``start`` is below 1 or past the file's end, or ``limit`` is below 1.
        ``code_bundle_file_unknown`` for a path the bundle does not hold."""
        if path is None:
            if start is not None or limit is not None:
                raise ValidationError("invalid_arguments", "start and limit slice one file: name its path")
            if sha256 is not None:
                stored = self._require(sha256)
                document = self._document(stored)
                return {**self._view(stored, document), "files": document.files}
            bundles = self._state.store.bundles(self._state.owner)
            return {"bundles": [self._view(stored, None) for stored in bundles]}
        if sha256 is None:
            raise ValidationError("invalid_arguments", "a file slice names its bundle: sha256 is required")
        if start is not None and (not isinstance(start, int) or isinstance(start, bool) or start < 1):
            raise ValidationError("invalid_arguments", "start is a line number, 1 or more")
        if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
            raise ValidationError("invalid_arguments", "limit is a line count, 1 or more")
        document = self._document(self._require(sha256))
        if path not in document.files:
            raise NotFoundError(
                "code_bundle_file_unknown",
                f"Bundle {sha256[:12]} has no file {path}",
                {"sha256": sha256, "path": path},
            )
        source = document.files[path]
        first = start if start is not None else 1
        if first > max(1, len(source.splitlines())):
            raise ValidationError("invalid_arguments", f"start {first} is past the file's end")
        return {"sha256": sha256, "path": path, "start": first,
                **slice_lines(source, first, limit)}

    def run(
        self,
        plan_id: str,
        sha256: str,
        of: str | None,
        gear: str | None,
        reason: str,
        resources: Any = None,
        variants: Any = None,
        from_stage: int | None = None,
        interactive: Any = None,
    ) -> dict[str, Any]:
        """Run bundle ``sha256`` on idle task plan ``plan_id`` (or between an optimize plan's
        stages, where its ``code_result`` reaches the next stage's decide requests as evidence)
        as a follow-up stage; the stage's start.
        ``code_bundle_not_approved`` for a ``user`` bundle not approved yet, ``code_runs_exhausted``
        once an ``automatic`` one used the plan's ``code.automatic_runs`` — a warm batch
        (``variants``: ``check_variants`` bounds, the Job runs its entry's ``run_variant`` per
        settings in one container) charges one run per variant, refused before the stage starts.
        ``resources`` (a ``schema.code.CodeResources``) is checked the same way: ``invalid_arguments``
        for a malformed or contradictory one, ``code_gpu_denied`` for a GPU above the sandbox
        policy's ``gpus`` or none the plan allocates (its ``gpu_devices``),
        ``code_resources_above_policy`` for ``memory_mb``/``time_s`` above it.
        ``from_stage`` (an earlier succeeded ``run_code`` stage's position — exclusive with ``of``)
        makes the stage's workspace files the Job's ``input``: its recorded ``code_workspace``
        manifest's verified file references, never a path a model named.
        ``interactive`` (``{max_turns, idle_s}`` — ``check_interactive``) opens a warm session on
        the same one Job instead of a batch: the first of ``variants`` (exactly one settings
        object then) runs as turn 1, ``code-next`` commands the rest while the worker waits
        ``idle_s``; the session's charge is its ``max_turns``, reserved at the start and never
        refunded."""
        self._state.owned_plan(plan_id)
        stored = self._require(sha256)
        level = self._document(stored).level
        resources = self.check_resources(resources, plan_id)
        variants = self._check_variants(variants)
        session = self._check_interactive(interactive, variants)
        slot_input = None
        if from_stage is not None:
            if of is not None:
                raise ValidationError(
                    "invalid_arguments",
                    "of and from_stage are exclusive: a run reads a slot or a stage's workspace, not both",
                )
            if (
                not isinstance(from_stage, int)
                or isinstance(from_stage, bool)
                or from_stage < 1
            ):
                raise ValidationError(
                    "invalid_arguments", "from_stage is a stage's position, 1 or more"
                )
            slot_input = self._workspace_stage(plan_id, from_stage)
            of = CODE_WORKSPACE_SLOT
        elif of is not None:
            slot_input = self._slot_stage(plan_id, of)
        charge = session["max_turns"] if session is not None else (len(variants or ()) or 1)
        if level is ApprovalLevel.AUTOMATIC:
            allowed = self._state.context.defaults["code"]["automatic_runs"]
            if self._state.store.code_runs(plan_id) + charge > allowed:
                raise ConflictError(
                    "code_runs_exhausted",
                    f"Plan {plan_id} ran {allowed} bundles on its own; ask the user for more",
                    {"plan_id": plan_id, "allowed": allowed, "charge": charge},
                )
        elif stored.status not in (BundleStatus.APPROVED.value, BundleStatus.PROMOTED.value):
            raise ConflictError(
                "code_bundle_not_approved",
                f"Bundle {sha256} changes what the plan uses: the user approves its preview first",
                {"sha256": sha256, "level": level.value, "status": stored.status},
            )
        step = {
            "step": RUN_CODE_STEP,
            **({"of": of} if of else {}),
            **({"gear": gear} if gear else {}),
            **({"resources": resources} if resources is not None else {}),
            **({"variants": variants} if variants is not None else {}),
            **({"interactive": session} if session is not None else {}),
            **({"from_stage": from_stage} if from_stage is not None else {}),
        }
        workflow = {
            "id": RUN_CODE_WORKFLOW, "version": 1, "title": "Run a code bundle",
            "description": f"Run bundle {sha256[:12]}", "settings": {},
            "baseline": [], "round": [], "rounds": 0, "final": [step],
        }
        inputs = {"code": {"kind": CODE_BUNDLE, "uri": stored.uri, "sha256": sha256}}
        if slot_input is not None:
            inputs[of] = slot_input
        change = {"workflow": workflow, "inputs": inputs}
        if session is not None:
            # the session's binding exists before its stage does: no command can precede its owner
            code_sessions.bind_session(
                self._state.ports.job_folders, session_id=session["session_id"],
                plan_id=plan_id, owner=self._state.owner, sha256=sha256,
                max_turns=session["max_turns"], idle_s=session["idle_s"],
            )
        self._follow_ups.propose(plan_id, change, reason)
        started = self._follow_ups.approve(plan_id)
        # one record per charged run, committed with the call's answer (``_once``'s transaction):
        # a variant batch spends its variants of the quota at once
        for _ in range(charge):
            self._state.store.add_code_run(plan_id, sha256, self._state.clock())
        return {
            **started, "bundle": sha256, "level": level.value,
            **(
                {"session_id": session["session_id"], "max_turns": session["max_turns"]}
                if session is not None else {}
            ),
        }

    def compare(self, plan_id: str, positions: Any) -> dict[str, Any]:
        """The execution evidence of the plan's ``run_code`` stages at ``positions`` (a list of 1
        to ``_MAX_COMPARE_STAGES`` stage positions — read-only, for comparing revisions before a
        choice): each stage's status, Job id, bundle, its workspace manifest's ``source_sha256``
        and ``execution_key``, the image digest it recorded, a bounded ``summary`` preview, its
        ``workspace`` manifest reference and ``gpu_seconds`` — the fields a stored run honestly
        has, each ``None`` for a run that predates them, never a metric invented."""
        if (
            not isinstance(positions, list)
            or not 1 <= len(positions) <= _MAX_COMPARE_STAGES
            or not all(
                isinstance(position, int) and not isinstance(position, bool) and position >= 1
                for position in positions
            )
        ):
            raise ValidationError(
                "invalid_arguments",
                f"stages is a list of 1 to {_MAX_COMPARE_STAGES} stage positions",
            )
        self._state.owned_plan(plan_id)
        stages = self._state.store.stages(plan_id)
        runs = []
        for position in positions:
            stage = _stage_at(stages, plan_id, position)
            if stage.workflow != RUN_CODE_WORKFLOW:
                raise ValidationError(
                    "invalid_arguments",
                    f"Stage {position} ran {stage.workflow}: code-compare reads run_code stages",
                    {"from_stage": position, "stage": stage.workflow},
                )
            runs.append(self._run_view(stage))
        return {"plan_id": plan_id, "runs": runs}

    def _run_view(self, stage: Any) -> dict[str, Any]:
        """One stage's ``compare`` entry: its session step's status, Job id and ``gpu_seconds`` —
        and, when its recorded outcome carries the ``code_result`` evidence, the run's bundle,
        workspace manifest (verified and loaded for its summary and execution identity)."""
        steps = self._state.store.steps(stage)
        step = steps[0] if steps else None
        outcome = stage.outcome or {}
        manifest_ref = self.workspace_ref(outcome)
        manifest = self._workspace_manifest(manifest_ref) if manifest_ref is not None else None
        execution = (manifest or {}).get("execution") or {}
        summary, truncated = _bounded_summary((manifest or {}).get("summary"))
        return {
            "stage": stage.position,
            "status": (step or stage).status.value,
            "job_id": step.job_id if step is not None else None,
            "bundle": (manifest or {}).get("bundle") or self._code_input(step),
            "source_sha256": execution.get("source_sha256"),
            "execution_key": execution.get("execution_key"),
            "image_digest": execution.get("image"),
            "summary": summary,
            "summary_truncated": truncated,
            "workspace": manifest_ref,
            "gpu_seconds": step.gpu_seconds if step is not None else 0.0,
            "error": step.error[:512] if step is not None and step.error else None,
        }

    @staticmethod
    def _code_input(step: Any) -> str | None:
        """The bundle digest a run_code session step staged as its ``code`` input, or None."""
        if step is None:
            return None
        code = ((step.job or {}).get("inputs") or {}).get("code") or {}
        return code.get("sha256")

    @staticmethod
    def workspace_ref(outcome: Mapping[str, Any]) -> dict[str, Any] | None:
        """The files manifest a stage's outcome names under its ``code_workspace`` slot: the ref
        whose schema is ``khai.code-files.v1``, or None (a run's own ``code_result`` slot and its
        summary are never trusted for one)."""
        slots = (outcome.get("artifacts") or {}).get("slots") or {}
        gave = slots.get(CODE_WORKSPACE_SLOT) or []
        refs = gave if isinstance(gave, list) else [gave]
        return next(
            (r for r in refs if isinstance(r, Mapping) and r.get("schema") == CODE_FILES_SCHEMA),
            None,
        )

    @staticmethod
    def _workspace_manifest(reference: Mapping[str, Any]) -> dict[str, Any]:
        """The files manifest a ``code_workspace`` ref names: a local-file artifact reference
        (a plain ``file://`` path URI — no netloc, query or fragment — and a sha256) whose bytes
        are read and checked against its digest, then its ``schema`` and ``files`` —
        ``code_workspace_unreadable`` when any of it fails (a corrupt workspace fails the read
        visibly)."""
        unreadable = ConflictError(
            "code_workspace_unreadable",
            "The run's workspace manifest is unreadable or does not digest to its reference",
            {"sha256": reference.get("sha256") if isinstance(reference, Mapping) else None},
        )
        if (
            not isinstance(reference, Mapping)
            or not is_reference(reference)
            or reference.get("schema") != CODE_FILES_SCHEMA
            or not re.fullmatch(r"[0-9a-f]{64}", str(reference.get("sha256") or ""))
        ):
            raise unreadable
        uri = urlparse(reference.get("uri", ""))
        if uri.scheme != "file" or uri.netloc or uri.query or uri.fragment:
            raise unreadable
        try:
            raw = Path(unquote(uri.path)).read_bytes()
            if hashlib.sha256(raw).hexdigest() != reference["sha256"]:
                raise unreadable
            manifest = json.loads(raw)
        except (OSError, ValueError):
            raise unreadable from None
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema") != CODE_FILES_SCHEMA
            or not isinstance(manifest.get("files"), dict)
        ):
            raise unreadable
        return manifest

    def read_source(self, plan_id: str, image: str, module: str, reason: str) -> dict[str, Any]:
        """Read ``module``'s source inside ``image`` (the engine's ``read_source`` step as a
        follow-up stage of idle task plan ``plan_id``, or between an optimize plan's stages —
        read-only, no approval, one of the plan's
        ``code.automatic_runs``). A repeat of the same (image, module) while the image's describe
        document is unchanged answers from the plan's earlier stage instead of running again.
        ``invalid_arguments`` for a name that is not a dotted module, ``code_bundle_unknown``-style
        refusal when the site describes no such image."""
        if not _MODULE_NAME.fullmatch(module):
            raise ValidationError("invalid_arguments", f"module {module!r} is not a dotted module name")
        self._state.owned_plan(plan_id)
        offers = self._state.context.planning_offers()
        document = (offers.documents if offers is not None else {}).get(image)
        if document is None:
            raise NotFoundError(
                "undescribed_image",
                f"The site describes no image {image!r} to read {module} in",
                {"image": image},
            )
        image_digest = digest(document)
        cached = self._cached_source(plan_id, image_digest, module)
        if cached is not None:
            return {**cached, "cached": True}
        allowed = self._state.context.defaults["code"]["automatic_runs"]
        runs = self._state.store.code_runs(plan_id) + sum(
            stage.workflow == READ_SOURCE_WORKFLOW for stage in self._state.store.stages(plan_id)
        )
        if runs >= allowed:
            raise ConflictError(
                "code_runs_exhausted",
                f"Plan {plan_id} ran {allowed} code reads on its own; ask the user for more",
                {"plan_id": plan_id, "allowed": allowed},
            )
        step = {
            "step": READ_SOURCE_STEP,
            "module": module,
            "image": image,
            "image_digest": image_digest,
        }
        workflow = {
            "id": READ_SOURCE_WORKFLOW, "version": 1, "title": "Read module source",
            "description": f"Read {module} in {image}", "settings": {},
            "baseline": [], "round": [], "rounds": 0, "final": [step],
        }
        self._follow_ups.propose(plan_id, {"workflow": workflow}, reason)
        started = self._follow_ups.approve(plan_id)
        return {**started, "image": image, "image_digest": image_digest, "module": module}

    def _cached_source(self, plan_id: str, image_digest: str, module: str) -> dict[str, Any] | None:
        """The result of the plan's finished ``read_source`` stage of ``module`` under the same
        describe ``image_digest``, or None (the read runs again)."""
        for stage in self._state.store.stages(plan_id):
            if stage.workflow != READ_SOURCE_WORKFLOW or stage.status is not StageStatus.SUCCEEDED:
                continue
            for step in self._state.store.steps(stage):
                if step.status is not StepStatus.SUCCEEDED:
                    continue
                request = _find(step.job, lambda value: set(value) >= {"module", "image_digest"})
                if request and request["module"] == module and request["image_digest"] == image_digest:
                    return dict(step.result) if step.result is not None else {}
        return None

    def check_references(self, value: Any) -> None:
        """Refuse ``value`` (a task, a change) naming a bundle the owner has not approved
        (``code_bundle_unknown`` / ``code_bundle_not_approved``), and rewrite an ``overrides``
        entry's ``bundle`` digest to the stored bundle's artifact reference so the Job a plan
        builds stages the bundle file (``inputs/<sha256>``)."""
        for sha256 in sorted(bundle_references(value)):
            stored = self._require(sha256)
            if stored.status not in (BundleStatus.APPROVED.value, BundleStatus.PROMOTED.value):
                raise ConflictError(
                    "code_bundle_not_approved",
                    f"Bundle {sha256} is not approved: a plan uses it only after the user"
                    " approved its preview",
                    {"sha256": sha256, "status": stored.status},
                )
        _expand_overrides(value, self._require)

    def check_decision(self, value: Any, code: str) -> None:
        """Refuse ``value`` (a plan supervisor's decision or proposal) naming a bundle at all
        (``code``, the command's invalid-argument code): a bundle changes what a plan uses only
        through a revision the user approved — a task, a change or a follow-up — never through a
        decision the supervisor writes on its own, approved bundle or not."""
        found = sorted(bundle_references(value))
        if found:
            raise ValidationError(
                code,
                f"A plan supervisor's decision names no code bundle: the user adds one through"
                f" an approved task, change or follow-up ({found[0][:12]}…)",
                {"sha256": found},
            )

    def _owned(self, sha256: str) -> StoredBundle | None:
        stored = self._state.store.bundle(sha256)
        return stored if stored is not None and stored.owner == self._state.owner else None

    def _require(self, sha256: str) -> StoredBundle:
        stored = self._owned(sha256)
        if stored is None:
            raise NotFoundError("code_bundle_unknown", f"No bundle {sha256} of yours", {"sha256": sha256})
        return stored

    def verified_bundle(self, sha256: str) -> CodeBundle:
        """Read only an owned bundle whose stored bytes still match its digest."""
        return self._document(self._require(sha256))

    def _document(self, stored: StoredBundle) -> CodeBundle:
        """The bundle's document, its raw bytes checked against the digest its record and file name
        claim BEFORE parsing: a missing file, whitespace drift or bytes that are not JSON are all
        ``code_bundle_corrupt``, not a bundle."""
        path = self._state.workspace / CODE_DIR / f"{stored.sha256}.json"
        corrupt = ConflictError(
            "code_bundle_corrupt",
            f"Bundle {stored.sha256[:12]}'s stored bytes do not digest to it; propose it again",
            {"sha256": stored.sha256},
        )
        try:
            raw = path.read_bytes()
        except OSError:
            raise corrupt from None
        if hashlib.sha256(raw).hexdigest() != stored.sha256:
            raise corrupt
        try:
            document = json.loads(raw)
        except ValueError:
            raise corrupt from None
        return CodeBundle.parse(document, "code bundle")

    def _view(self, stored: StoredBundle, bundle: CodeBundle | None) -> dict[str, Any]:
        """What the actions show of a bundle: digest, purpose, level, status, lineage and, with its
        document, the preview a user approves (entry, kinds, files and their sizes)."""
        view = {
            "sha256": stored.sha256, "purpose": stored.purpose, "status": stored.status,
            "lineage": {"parent": stored.parent, "author": stored.author, "reason": stored.reason},
            **({"promotion": stored.promotion} if stored.promotion else {}),
        }
        if bundle is not None:
            view |= {
                "level": bundle.level.value,
                "source_sha256": source_digest(bundle.files),
                "preview": {
                    "entry": bundle.entry, "reads": list(bundle.reads), "gives": list(bundle.gives),
                    "files": {
                        path: len(source.splitlines()) for path, source in sorted(bundle.files.items())
                    },
                },
            }
        return view


__all__ = ["CODE_DIR", "CodeBundles"]
