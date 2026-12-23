# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A frozen candidate is compared once, outside the agent and the operation process."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import Mock

import pytest
from test_experiment_study import _decision, _run, _second_service, _stop, _study, _study_plan

from khai.core.cv.validation import digest
from khai.core.errors import KhaiError
from khai.harness.cv.loop.service import CvService
from khai.harness.cv.loop.service.evaluation import EvaluationSet, ReplaySet


def _fixture(tmp_path, raw="[1,0,2,0]"):
    harness, plan = _study_plan(tmp_path)
    _study(harness, plan)
    source = (
        "class Work:\n"
        "    def run(self, inputs, outputs):\n"
        f"        (outputs/'predictions.json').write_text({raw!r})\n"
        "        return {'correct': 4, 'top1': 1.0}\n"
    )
    _run(harness, plan, _decision(harness, plan)["step"], source)
    harness.run_stage(plan)
    study = harness.service.study_status(plan)["study"]
    cache = harness.site.providers.artifacts

    def read(sha, limit):
        with cache.path(cache.held(sha, "dataset-file")).open("rb") as stream:
            return stream.read(limit)

    data = EvaluationSet(
        "test-v1", study["scope"]["workspace_sha256"], 3, (0, 0, 0, 0),
        digest([1, 0, 2, 1]), Mock(return_value=(1, 0, 2, 1)), read,
    )
    return harness, plan, study["study_id"], data


def test_only_locked_predictions_are_scored_once_across_services(tmp_path):
    harness, plan, sid, data = _fixture(tmp_path)
    evaluator = harness.service.study_evaluator(data)
    with pytest.raises(KhaiError):
        evaluator.preview(sid, 3)
    _stop(harness, plan, _decision(harness, plan)["step"])
    before = harness.service.study_status(plan)
    approval = evaluator.preview(sid, 3)
    pin = approval["digest"]
    with pytest.raises(KhaiError):
        evaluator.score("early", sid, pin)
    with pytest.raises(KhaiError):
        evaluator.lock("bad", sid, 3, "a" * 64)
    assert evaluator.lock("lock", sid, 3, pin) == approval
    assert evaluator.lock("lock", sid, 3, pin) == approval
    with pytest.raises(KhaiError):
        evaluator.lock("relock", sid, 3, pin)
    data.labels.assert_not_called()
    peer = _second_service(harness, tmp_path).study_evaluator(data)
    assert peer.status(sid)["digest"] == pin and peer.status(sid)["result"] is None
    other = CvService(harness.service._ports, tmp_path / "work", owner="other")
    with pytest.raises(KhaiError) as err:
        other.study_evaluator(data).status(sid)
    assert err.value.code == "unknown_study"
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(evaluator.score, "score1", sid, pin)
        b = pool.submit(peer.score, "score2", sid, pin)
        assert a.result() == b.result() == {
            "digest": pin, "metric": "top1", "count": 4, "correct": 3,
            "baseline_correct": 1, "delta_correct": 2,
        }
    assert evaluator.score("score1", sid, pin) == a.result()
    assert peer.status(sid)["result"] == a.result()
    data.labels.assert_called_once()
    assert harness.service.study_status(plan) == before


def test_provider_io_does_not_block_other_store_writers(tmp_path):
    harness, plan, sid, data = _fixture(tmp_path)
    _stop(harness, plan, _decision(harness, plan)["step"])
    peer = _second_service(harness, tmp_path)
    peer._state.store._connection.execute("PRAGMA busy_timeout = 50")
    reads = []

    def read(sha, limit):
        with peer._state.store.transaction():
            reads.append("artifact")
        return data.read_artifact(sha, limit)

    def labels():
        with peer._state.store.transaction():
            reads.append("labels")
        return data.labels()

    ev = harness.service.study_evaluator(replace(data, read_artifact=read, labels=labels))
    pin = ev.preview(sid, 3)["digest"]
    ev.lock("lock", sid, 3, pin)
    with pytest.raises(KhaiError) as err:
        ev.score("lock", sid, pin)
    assert err.value.code == "idempotency_key_reused"
    assert reads == ["artifact", "artifact"]
    assert ev.score("score", sid, pin)["correct"] == 3
    assert reads == ["artifact", "artifact", "artifact", "labels"]


@pytest.mark.parametrize("raw", ["[1,0,true,0]", "[1,0,2]", "[1,0,2,3]", '{"correct":4}', "{"])
def test_bad_prediction_files_never_open_labels(tmp_path, raw):
    harness, plan, sid, data = _fixture(tmp_path, raw)
    _stop(harness, plan, _decision(harness, plan)["step"])
    with pytest.raises(KhaiError) as err:
        harness.service.study_evaluator(data).preview(sid, 3)
    assert err.value.code == "invalid_evaluation"
    data.labels.assert_not_called()


def test_drift_and_private_failure_cannot_release_the_lock(tmp_path):
    harness, plan, sid, data = _fixture(tmp_path)
    _stop(harness, plan, _decision(harness, plan)["step"])
    service = harness.service
    evaluator = service.study_evaluator(data)
    for stage, turn in [(2, None), (3, 1), (True, None)]:
        with pytest.raises(KhaiError):
            evaluator.preview(sid, stage, turn)
    pin = evaluator.preview(sid, 3)["digest"]
    evaluator.lock("lock", sid, 3, pin)
    for i, change in enumerate([
        {"read_artifact": lambda *_: b"[0,0,0,0]"},
        {"workspace_sha256": "a" * 64},
        {"baseline": (1, 1, 1, 1)},
        {"labels_sha256": "b" * 64},
    ]):
        with pytest.raises(KhaiError):
            service.study_evaluator(replace(data, **change)).score(f"bad{i}", sid, pin)
    data.labels.assert_not_called()
    data.labels.side_effect = RuntimeError("private labels")
    with pytest.raises(KhaiError) as err:
        evaluator.score("score", sid, pin)
    assert "private" not in str(err.value)
    with pytest.raises(KhaiError) as err:
        evaluator.lock("retry", sid, 3, pin)
    assert err.value.code == "evaluation_locked"
    data.labels.side_effect = None
    data.labels.return_value = (0, 0, 0, 0)
    with pytest.raises(KhaiError):
        evaluator.score("score", sid, pin)
    assert evaluator.status(sid)["result"] is None
    data.labels.return_value = (1, 0, 2, 1)
    assert evaluator.score("score", sid, pin)["correct"] == 3


def _blind(tmp_path):
    harness, plan, sid, data = _fixture(tmp_path)
    _stop(harness, plan, _decision(harness, plan)["step"])
    # Three fresh rows rather than the four development predictions.
    raw = b"[0,1,0]"
    sha = hashlib.sha256(raw).hexdigest()
    worker = Mock()
    dataset = ReplaySet(
        "blind", data.workspace_sha256, 3, (1, 1, 0), digest([1, 1, 2]),
        Mock(return_value=(1, 1, 2)), Mock(return_value=raw),
        "b" * 64, 10, None, worker,
    )
    evaluator = harness.service.study_evaluator(dataset)
    selection = evaluator.preview(sid, 3)
    preview = selection["preview"]
    worker.return_value = {
        "bundle": preview["bundle"], "purpose": "analysis",
        "execution": {"execution_key": preview["replay_execution_key"],
                      "source_sha256": preview["source_sha256"]},
        "files": {"predictions.json": {"schema": "dataset-file", "sha256": sha}},
        "summary": {"correct": 3},
    }
    return harness, dataset, evaluator, sid, selection["digest"]


def test_blind_replay_commits_before_dispatch_and_scores_only_new_predictions(tmp_path):
    harness, data, ev, sid, pin = _blind(tmp_path)
    other = _second_service(harness, tmp_path).study_evaluator(data)
    with pytest.raises(KhaiError):
        ev.replay("early", sid, pin)
    ev.lock("approve", sid, 3, pin)
    with pytest.raises(KhaiError):
        ev.score("before", sid, pin)
    with harness.service._state.store.transaction(), pytest.raises(KhaiError):
        ev.replay("nested", sid, pin)
    changed = replace(data, features_sha256="c" * 64)
    with pytest.raises(KhaiError):
        harness.service.study_evaluator(changed).replay("drift", sid, pin)
    data.run_fresh.assert_not_called()

    def run(token, request):
        assert token == pin and other.status(sid)["replay"]["receipt"] is None
        assert set(request) == {"schema_version", "input", "bundle", "resources"}
        assert request["resources"] == {"gpu": 0, "time_s": 10}
        assert request["input"] == {
            "features.json": {"schema": "dataset-file", "sha256": data.features_sha256},
        }
        assert other.replay("execute", sid, pin)["receipt"] is None
        with pytest.raises(KhaiError):
            other.replay("second", sid, pin)
        return data.run_fresh.return_value

    data.run_fresh.side_effect = run
    completed = ev.replay("execute", sid, pin)
    assert other.replay("execute", sid, pin) == completed
    data.run_fresh.assert_called_once()
    data.labels.assert_not_called()
    assert other.score("score", sid, pin) == {
        "digest": pin, "metric": "top1", "count": 3, "correct": 1,
        "baseline_correct": 2, "delta_correct": -1,
    }
    data.labels.assert_called_once()


@pytest.mark.parametrize("fault", ["uncertain", "identity", "bytes", "missing"])
def test_unconfirmed_replay_never_resubmits_or_scores(tmp_path, fault):
    harness, data, ev, sid, pin = _blind(tmp_path)
    ev.lock("approve", sid, 3, pin)
    if fault == "uncertain":
        data.run_fresh.side_effect = TimeoutError("worker diagnostic")
    elif fault == "identity":
        data.run_fresh.return_value["execution"]["execution_key"] = "c" * 64
    elif fault == "bytes":
        data.read_artifact.return_value = b"[1,1,2]"
    else:
        data.run_fresh.return_value["files"] = {}
    with pytest.raises(KhaiError) as err:
        ev.replay("execute", sid, pin)
    assert "worker diagnostic" not in str(err.value)
    peer = _second_service(harness, tmp_path).study_evaluator(data)
    assert peer.replay("execute", sid, pin)["receipt"] is None
    with pytest.raises(KhaiError):
        peer.replay("retry", sid, pin)
    with pytest.raises(KhaiError):
        peer.score("score", sid, pin)
    data.run_fresh.assert_called_once()
    data.labels.assert_not_called()
