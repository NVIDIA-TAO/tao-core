# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operator-only comparison of frozen classification predictions, never an agent action."""

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from khai.core.cv.schema.code import check_variants, execution_identity, execution_key
from khai.core.cv.validation import digest
from khai.core.errors import ConflictError, NotFoundError, ValidationError
from khai.harness.cv.errors import RunCancelled
from khai.harness.cv.loop.records import StageStatus
from khai.harness.cv.loop.service.code import CodeBundles
from khai.harness.cv.loop.service.state import ServiceState, WriteCall
from khai.harness.cv.loop.store import StoredStudy
from khai.harness.cv.site.replay import RegisteredReplay

_SHA = re.compile("[0-9a-f]{64}")
_LIMIT = 8 * 1024 * 1024
_BLIND = "khai.blind-top1.v1"


def owned_study(state: ServiceState, study_id: str) -> StoredStudy:
    """A study and its plan must both belong to this host session's owner."""
    study = state.store.study(study_id)
    if study is None or study.owner != state.owner:
        raise NotFoundError("unknown_study", "No such study")
    state.owned_plan(study.plan_id)
    return study


def successful_trial(study: StoredStudy, stage: int) -> dict:
    """Only a unique completed trial is eligible for selection or worker binding."""
    trials = [t for t in study.payload["trials"] if t["stage"] == stage]
    _require(type(stage) is int and stage > 0 and study.state in ("completed", "exhausted")
             and len(trials) == 1 and trials[0]["status"] == "succeeded")
    return trials[0]


def _variants(trial: dict, turn: int | None) -> list[dict] | None:
    """A replay runs exactly one observed turn, never the preceding session prefix."""
    if not trial.get("session_id"):
        _require(turn is None)
        return None
    replies = [r for r in trial["turns"] if "replied_at" in r and "settings" in r]
    _require(
        type(turn) is int and 1 <= turn <= len(replies)
        and [r["turn"] for r in replies] == list(range(1, len(replies) + 1))
        and replies[-1].get("execution_key") == trial["execution_key"]
    )
    return check_variants([replies[turn - 1]["settings"]])


def _require(valid: bool) -> None:
    if not valid:
        raise ConflictError("evaluation_mismatch", "Candidate or evaluation evidence does not match")


def _vector(values: Any, count: int, classes: int) -> None:
    if not (
        isinstance(values, (tuple, list)) and len(values) == count
        and all(type(v) is int and 0 <= v < classes for v in values)
    ):
        raise ValidationError("invalid_evaluation", "Expected one integer class per query")


@dataclass(frozen=True)
class EvaluationSet:
    """Trusted host configuration. Use the same key for the same queries across all plans.

    Both vectors follow the query order in the exact approved input workspace. The public
    artifact reader accepts only a digest and a byte limit, never a worker-supplied URI.
    ``labels`` is a private, read-only provider, not a worker or model callback.
    """

    dataset_key: str
    workspace_sha256: str
    classes: int
    baseline: tuple[int, ...] = field(repr=False)
    labels_sha256: str = field(repr=False)
    labels: Callable[[], tuple[int, ...]] = field(repr=False)
    read_artifact: Callable[[str, int], bytes] = field(repr=False)

    def __post_init__(self) -> None:
        if not (
            isinstance(self.dataset_key, str)
            and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", self.dataset_key)
            and all(isinstance(v, str) and _SHA.fullmatch(v)
                    for v in (self.workspace_sha256, self.labels_sha256))
            and type(self.classes) is int and self.classes >= 2
            and isinstance(self.baseline, tuple) and 0 < len(self.baseline) <= 1_000_000
        ):
            raise ValidationError("invalid_evaluation", "Invalid host evaluation configuration")
        _vector(self.baseline, len(self.baseline), self.classes)


@dataclass(frozen=True)
class ReplaySet(EvaluationSet):
    """Blind classification job. workspace_sha256 identifies the development workspace.

    A trusted adapter resolves only the two named digests, runs one fresh sandbox, publishes
    predictions to the public artifact store and returns the terminal run_code report.
    """

    features_sha256: str
    time_s: int
    image: str | None
    run_fresh: Callable[[str, dict], dict] = field(repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        _require(
            isinstance(self.features_sha256, str) and bool(_SHA.fullmatch(self.features_sha256))
            and type(self.time_s) is int and self.time_s > 0
            and (self.image is None or (
                isinstance(self.image, str) and bool(re.fullmatch("sha256:[0-9a-f]{64}", self.image))
            ))
        )


class StudyEvaluator:
    """Preview, lock after explicit approval, then score only that immutable selection."""

    def __init__(
        self, state: ServiceState, code: CodeBundles, dataset: EvaluationSet, once: Callable
    ) -> None:
        self._state, self._code, self._data, self._once = state, code, dataset, once

    def status(self, study_id: str) -> dict | None:
        """Recover the owner's committed selection and result after a host restart."""
        owned_study(self._state, study_id)
        lock = self._state.store.evaluation(study_id)
        if lock is not None:
            _require(lock["preview"]["dataset_key"] == self._data.dataset_key)
            if lock["preview"].get("schema") == _BLIND:
                lock["replay"] = self._state.store.replay(lock["digest"])
        return lock

    def _evidence(self, study: StoredStudy, stage: int) -> tuple[dict, dict, str]:
        """Resolve trial evidence by attempt and position, not a caller-provided file path."""
        scope = study.payload["scope"]
        data = self._data
        _require(
            scope["workspace_sha256"] == data.workspace_sha256
            and study.payload["digest"] == digest({"study_id": study.study_id, "scope": scope})
        )
        trial = successful_trial(study, stage)
        _require(
            trial["attempt"] == scope["attempt"]
            and trial["workspace_sha256"] == data.workspace_sha256
        )
        stages = [s for s in self._state.store.stages(study.plan_id)
                  if s.position == stage and s.attempt == trial["attempt"]]
        _require(len(stages) == 1 and stages[0].status is StageStatus.SUCCEEDED)
        ref = self._code.workspace_ref(stages[0].outcome or {})
        if ref is None:
            raise ConflictError("evaluation_mismatch", "Missing trial workspace")
        manifest = self._code.manifest(ref)
        execution = manifest.get("execution")
        _require(
            isinstance(execution, Mapping) and manifest.get("bundle") == trial["sha256"]
            and all(isinstance(trial.get(k), str) and _SHA.fullmatch(trial[k])
                    and execution.get(k) == trial[k] for k in ("source_sha256", "execution_key"))
            and manifest.get("session_id") == trial.get("session_id")
            and bool(scope.get("session")) == bool(trial.get("session_id"))
        )
        return trial, manifest, ref["sha256"]

    def _selection(self, study_id: str, stage: int, turn: int | None) -> tuple[dict, dict]:
        study = owned_study(self._state, study_id)
        data = self._data
        trial, manifest, output_sha = self._evidence(study, stage)
        pin, original = self._code.input_workspace(study.plan_id, study.payload["scope"]["from_stage"])
        _require(pin["sha256"] == data.workspace_sha256)
        variants = _variants(trial, turn)
        preview = {
            "schema": "khai.study-top1.v1", "plan_id": study.plan_id, "study_id": study_id,
            "scope_digest": study.payload["digest"], "stage": stage, "turn": turn,
            "attempt": trial["attempt"], "bundle": trial["sha256"],
            "source_sha256": trial["source_sha256"], "execution_key": trial["execution_key"],
            "output_workspace_sha256": output_sha,
            "dataset_key": data.dataset_key, "workspace_sha256": data.workspace_sha256,
            "baseline_sha256": digest(list(data.baseline)), "classes": data.classes,
            "count": len(data.baseline),
        }
        if not isinstance(data, ReplaySet):
            name = "predictions.json" if turn is None else f"variant-{turn - 1}/predictions.json"
            file = manifest["files"].get(name)
            _require(isinstance(file, dict) and file.get("schema") == "dataset-file")
            preview["predictions_sha256"] = file.get("sha256")
            return preview, {}

        if isinstance(data.run_fresh, RegisteredReplay):
            worker = data.run_fresh
            _require(worker.plan_id == study.plan_id and worker.revision == trial["revision"]
                     and worker.image == data.image and data.image is not None)
            preview["registered_revision"] = worker.revision
        bundle = self._code.verified_bundle(trial["sha256"])
        _require(str(bundle.purpose) == "analysis")
        inputs = {"features.json": {"schema": "dataset-file", "sha256": data.features_sha256}}
        _require(all(isinstance(f, Mapping) and f.get("sha256")
                     and f["sha256"] != data.features_sha256 for f in original["files"].values()))
        resources = self._code.check_resources({"gpu": 0, "time_s": data.time_s}, study.plan_id)
        identity = execution_identity(bundle, inputs, data.image, resources, variants)
        _require(identity["source_sha256"] == trial["source_sha256"])
        preview.update({
            "schema": _BLIND, "features_sha256": data.features_sha256,
            "resources": resources, "image": data.image, "variants": variants,
            "replay_execution_key": execution_key(identity),
        })
        return preview, {
            "schema_version": 1, "resources": resources, "input": inputs,
            "bundle": {"schema": "khai.code-bundle.v1", "sha256": trial["sha256"]},
            **({"variants": variants} if variants is not None else {}),
        }

    def _predictions(self, sha: str) -> list[int]:
        data = self._data
        _require(isinstance(sha, str) and bool(_SHA.fullmatch(sha)))
        try:
            raw = data.read_artifact(sha, _LIMIT + 1)
            _require(type(raw) is bytes and len(raw) <= _LIMIT
                     and hashlib.sha256(raw).hexdigest() == sha)
            predictions = json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError, OSError, KeyError):
            raise ValidationError("invalid_evaluation", "Cannot read prediction vector") from None
        _vector(predictions, len(data.baseline), data.classes)
        return predictions

    def preview(self, study_id: str, stage: int, turn: int | None = None) -> dict:
        """Describe one candidate without opening labels. Session turns are one-based."""
        preview, _ = self._selection(study_id, stage, turn)
        if not isinstance(self._data, ReplaySet):
            self._predictions(preview["predictions_sha256"])
        return {"preview": preview, "digest": digest({
            "preview": preview, "labels_sha256": self._data.labels_sha256,
        })}

    def lock(
        self, key: str, study_id: str, stage: int, approved_digest: str, turn: int | None = None
    ) -> dict:
        """Commit the exact approved selection in a separate transaction before any scoring."""
        call = WriteCall(key, "lock_evaluation", {
            "study_id": study_id, "stage": stage, "turn": turn, "digest": approved_digest,
            "dataset_key": self._data.dataset_key,
        })
        cached = call.cached(self._state.store, self._state.owner)
        if cached is not None:
            return cached
        selection = self.preview(study_id, stage, turn)
        _require(selection["digest"] == approved_digest)

        def commit() -> dict:
            self._state.store.lock_evaluation(
                self._data.dataset_key, study_id, approved_digest,
                selection["preview"], self._state.clock(),
            )
            return selection

        return self._once(call, commit)

    def _locked(self, study_id: str, locked_digest: str) -> dict:
        owned_study(self._state, study_id)
        lock = self._state.store.evaluation(study_id)
        if lock is None or lock["digest"] != locked_digest:
            raise ConflictError("evaluation_not_locked", "No matching approved selection")
        preview = lock["preview"]
        _require(self._data.dataset_key == preview["dataset_key"] and locked_digest == digest({
            "preview": preview, "labels_sha256": self._data.labels_sha256,
        }))
        return lock

    def _approved_request(self, study_id: str, locked_digest: str) -> tuple[dict, dict]:
        preview = self._locked(study_id, locked_digest)["preview"]
        current, request = self._selection(study_id, preview["stage"], preview["turn"])
        _require(current == preview and current["schema"] == _BLIND)
        expected = {
            "execution_key": current["replay_execution_key"],
            "bundle": current["bundle"], "source_sha256": current["source_sha256"],
            "turn": current["turn"],
        }
        return expected, request

    def replay(self, key: str, study_id: str, locked_digest: str) -> dict:
        """Submit once outside the lock. An uncertain submission never launches a second job."""
        data = self._data
        store = self._state.store
        if not isinstance(data, ReplaySet) or store.in_transaction:
            raise ConflictError("replay_unavailable", "Replay needs a separate host transaction")
        call = WriteCall(key, "blind_replay", {"study_id": study_id, "digest": locked_digest})
        if call.cached(store, self._state.owner) is not None:
            return store.replay(locked_digest)
        expected, request = self._approved_request(study_id, locked_digest)
        claimed = False

        def claim() -> dict:
            nonlocal claimed
            store.claim_replay(locked_digest, key, self._state.clock())
            claimed = True
            return expected

        self._once(call, claim)
        if not claimed:  # another host committed the same request during verification
            return store.replay(locked_digest)
        try:
            report = data.run_fresh(locked_digest, request)
        except RunCancelled:
            raise ConflictError("replay_cancelled", "The worker replay was cancelled") from None
        except ValidationError:
            raise ConflictError("replay_refused", "The replay configuration was refused") from None
        except Exception:
            raise ConflictError("replay_uncertain", "No confirmed replay result") from None
        receipt = self._receipt(data, report, expected)
        with store.transaction():
            store.record_replay(locked_digest, key, receipt, self._state.clock())
        return store.replay(locked_digest)

    def recover_replay(self, key: str, study_id: str, locked_digest: str) -> dict:
        """Reconcile a collected registered Job without ever submitting or reattaching."""
        data, store = self._data, self._state.store
        if not isinstance(data, ReplaySet) or not isinstance(data.run_fresh, RegisteredReplay):
            raise ConflictError("replay_unavailable", "Recovery requires a registered execution site")
        if store.in_transaction:
            raise ConflictError("evaluation_busy", "Recover outside the calling transaction")
        call = WriteCall(key, "recover_replay", {"study_id": study_id, "digest": locked_digest})
        cached = call.cached(store, self._state.owner)
        if cached is not None:
            return cached
        expected, request = self._approved_request(study_id, locked_digest)
        replay = store.replay(locked_digest)
        if replay is None:
            raise ConflictError("replay_unavailable", "No durable claim to recover")
        if replay["receipt"] is not None:
            return self._once(call, lambda: replay)
        report = data.run_fresh.recover(locked_digest, request)
        receipt = self._receipt(data, report, expected)

        def commit() -> dict:
            current = store.replay(locked_digest)
            if current["receipt"] is not None:
                _require(current["receipt"] == receipt)
                return current
            store.record_replay(locked_digest, replay["request_id"], receipt, self._state.clock())
            return store.replay(locked_digest)

        return self._once(call, commit)

    def _receipt(self, data: ReplaySet, report: dict, expected: dict) -> dict:
        """Trust neither the worker's summary nor its artifact paths."""
        execution = report.get("execution") if isinstance(report, dict) else None
        _require(
            isinstance(execution, dict) and report.get("bundle") == expected["bundle"]
            and report.get("purpose") == "analysis" and "session_id" not in report
            and execution.get("image") == data.image
            and all(execution.get(k) == expected[k] for k in ("execution_key", "source_sha256"))
        )
        name = "predictions.json" if expected["turn"] is None else "variant-0/predictions.json"
        files = report.get("files")
        _require(isinstance(files, dict) and isinstance(files.get(name), dict)
                 and files[name].get("schema") == "dataset-file")
        sha = files[name].get("sha256")
        self._predictions(sha)
        receipt = {"execution_key": expected["execution_key"], "predictions_sha256": sha}
        if isinstance(data.run_fresh, RegisteredReplay):
            receipt["worker_job"] = report["worker_job"]
        return receipt

    def _compare(self, preview: dict, locked_digest: str) -> dict:
        data = self._data
        if isinstance(data, ReplaySet):
            replay = self._state.store.replay(locked_digest)
            receipt = replay and replay["receipt"]
            _require(bool(receipt) and receipt["execution_key"] == preview["replay_execution_key"])
            predictions = self._predictions(receipt["predictions_sha256"])
        else:
            predictions = self._predictions(preview["predictions_sha256"])
        try:
            truth = tuple(data.labels())
        except Exception:
            # A private provider's diagnostics can include labels or private paths.
            raise ConflictError("evaluation_unavailable", "Reference unavailable") from None
        _vector(truth, len(data.baseline), data.classes)
        _require(digest(list(truth)) == data.labels_sha256)
        correct = sum(a == b for a, b in zip(predictions, truth, strict=True))
        baseline = sum(a == b for a, b in zip(data.baseline, truth, strict=True))
        return {
            "digest": locked_digest, "metric": "top1", "count": len(truth),
            "correct": correct, "baseline_correct": baseline, "delta_correct": correct - baseline,
        }

    def score(self, key: str, study_id: str, locked_digest: str) -> dict:
        """Return aggregate evidence only. Never update a plan KPI, trial or promotion."""
        call = WriteCall(key, "score_evaluation", {
            "study_id": study_id, "digest": locked_digest, "dataset_key": self._data.dataset_key,
        })
        store = self._state.store
        self._locked(study_id, locked_digest)
        with store.scoring(locked_digest):
            cached = call.cached(store, self._state.owner)
            if cached is not None:
                return cached
            lock = self._locked(study_id, locked_digest)
            preview = lock["preview"]
            if lock["result"] is not None:
                return self._once(call, lambda: lock["result"])
            current, _ = self._selection(study_id, preview["stage"], preview["turn"])
            _require(current == preview)
            result = self._compare(preview, locked_digest)

            def commit() -> dict:
                store.finish_evaluation(study_id, locked_digest, result, self._state.clock())
                return result

            return self._once(call, commit)
