# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``khai-op evaluate --outputs``: an engine run's outputs scored as a checkpoint's predictions are, and judged against
a reference by the metric the caller chooses."""
import json
from unittest import mock

import numpy as np
import pytest

from khai.core.cv.schema.tasks import TaskProfile
from khai.op import cli, plugins, tasks

STEREO = "depth.stereo.v1"
TARGET = np.full((4, 5), 20.0)
SCENES = ("a", "b")


@pytest.fixture(autouse=True)
def no_stacks():
    """No stack is active: scoring outputs needs none."""
    with mock.patch.object(plugins, "_installed", return_value=()):
        plugins.reset()
        yield
        plugins.reset()


@pytest.fixture
def scene(tmp_path):
    """A dataset of two samples, and the options that name it."""
    images = tmp_path / "images"
    images.mkdir()
    rows = []
    for name in SCENES:
        np.save(images / f"{name}.npy", TARGET)
        rows.append({"sample_id": name, "file_name": f"{name}_l.png", "right_file_name": f"{name}_r.png",
                     "target": {"path": f"{name}.npy"}})
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return ["--task", STEREO, "--data", str(tmp_path / "rows.jsonl"), "--images", str(images)]


def engine_run(folder, errors, name="disparity", ids=SCENES):
    """A ``run_engine`` folder whose disparities are off by ``errors[i]`` (one value, or one per pixel)."""
    samples = []
    for key, error in reversed(list(zip(ids, errors))):     # the order of the rows is not the run's
        file = f"outputs/{key}/{name}.npy"
        (folder / file).parent.mkdir(parents=True)
        np.save(folder / file, (TARGET + error)[None, None].astype(np.float32))
        samples.append({"id": key, "outputs": [{"name": name, "dtype": "float32", "shape": [1, 1, 4, 5],
                                                "file": {"path": file, "schema": "model-output-tensor"}}]})
    hardware = {"platform": "jetson", "arch": "aarch64", "gpu": "GPU", "compute_capability": "11.0", "driver": "1",
                "cuda": "13.0", "memory_mb": 1, "mig": False, "tensorrt": "10.16"}
    (folder / "outputs.json").write_text(json.dumps({
        "schema": "khai.engine-outputs.v1", "model": "m", "graph": "model", "engine": "0" * 64, "hardware": hardware,
        "samples": samples, "producer": {"package": "p", "version": "1", "libraries": {}}}))
    return folder


def pixels_off(count, error):
    """An error map with ``count`` of the 20 pixels off by ``error``."""
    off = np.zeros(TARGET.size)
    off[:count] = error
    return off.reshape(TARGET.shape)


def evaluate(tmp_path, scene, run, *extra, name="eval"):
    """The report of one evaluation."""
    output = tmp_path / name
    assert cli.main(["evaluate", "--outputs", str(run), *scene, "--output", str(output), *map(str, extra)]) == 0
    return json.loads((output / "evaluate.json").read_text())


def refused(capsys, tmp_path, scene, run, *extra):
    """The reason an evaluation was refused (exit code 2)."""
    with pytest.raises(SystemExit) as stopped:
        evaluate(tmp_path, scene, run, *extra)
    assert stopped.value.code == 2
    return capsys.readouterr().err


def test_outputs_are_scored_as_the_task_scores_predictions(tmp_path, scene):
    errors = (pixels_off(5, 2.5), pixels_off(2, 1.5))
    report = evaluate(tmp_path, scene, engine_run(tmp_path / "run", errors))
    expected = {"epe": 15.5 / 40, "d1": 0, "bad_1px": 7 / 40, "bad_2px": 5 / 40, "bad_3px": 0}
    assert report["metrics"] == pytest.approx(expected)
    assert (report["task"], report["samples"], report["model"]) == (STEREO, 2, "m")
    assert "holds" not in report
    measured = json.loads((tmp_path / "eval" / report["measurements"]).read_text())
    assert [entry["sample_id"] for entry in measured] == list(SCENES)


@pytest.mark.parametrize("gates, holds", [
    ([], {"bad_2px": False}),                                          # the task's gate: 0.002
    (["--gate", "bad_2px"], {"bad_2px": False}),
    (["--gate", "bad_2px=0.06"], {"bad_2px": True}),
    (["--gate", "bad_3px=0"], {"bad_3px": True}),
    (["--gate", "bad_2px=0.06", "--gate", "epe=0.01"], {"bad_2px": True, "epe": False}),
])
def test_the_caller_chooses_the_gate(tmp_path, scene, gates, holds):
    reference = engine_run(tmp_path / "reference", (0, 0))
    engine = engine_run(tmp_path / "run", (0, pixels_off(2, 2.5)))
    report = evaluate(tmp_path, scene, engine, "--reference", reference, *gates)
    assert {gate["metric"]: gate["holds"] for gate in report["gates"]} == holds
    assert report["holds"] is all(holds.values())
    assert report["gates"][0]["worst_sample"]["sample_id"] == "b"


def test_a_better_engine_holds_and_is_negatively_worse(tmp_path, scene):
    reference = engine_run(tmp_path / "reference", (pixels_off(4, 5), 0))
    (gate,) = evaluate(tmp_path, scene, engine_run(tmp_path / "run", (0, 0)), "--reference", reference)["gates"]
    assert (gate["holds"], gate["worse"]) == (True, pytest.approx(-0.1))


def test_a_metric_to_maximize_is_worse_when_lower(tmp_path, scene):
    options = ["--task", "depth.metric.v1", *scene[2:]]
    reference = engine_run(tmp_path / "reference", (0, 0), "depth")
    run = engine_run(tmp_path / "run", (0, pixels_off(10, 20)), "depth")
    (gate,) = evaluate(tmp_path, options, run, "--reference", reference, "--gate", "delta1=0.1")["gates"]
    assert (gate["holds"], gate["worse"]) == (False, pytest.approx(0.25))


def test_the_reference_may_be_an_evaluation(tmp_path, scene):
    engine = engine_run(tmp_path / "run", (0, pixels_off(2, 2.5)))
    evaluate(tmp_path, scene, engine, name="first")
    report = evaluate(tmp_path, scene, engine, "--reference", tmp_path / "first")
    assert (report["gates"][0]["worse"], report["holds"]) == (0, True)


def test_a_reference_that_does_not_compare_is_refused(tmp_path, scene, capsys):
    engine = engine_run(tmp_path / "run", (0, 0))
    evaluate(tmp_path, scene, engine, name="first")
    path = tmp_path / "first" / "measurements.json"
    measured = json.loads(path.read_text())
    path.write_text(json.dumps([{**entry, "valid_pixels": 7} for entry in measured]))
    assert "other pixels" in refused(capsys, tmp_path, scene, engine, "--reference", path)
    path.write_text(json.dumps([{k: v for k, v in entry.items() if k != "bad_2px_count"} for entry in measured]))
    assert "evaluate again" in refused(capsys, tmp_path, scene, engine, "--reference", tmp_path / "first")
    path.write_text(json.dumps(measured[:1]))
    assert "other samples" in refused(capsys, tmp_path, scene, engine, "--reference", tmp_path / "first")
    assert "neither" in refused(capsys, tmp_path, scene, engine, "--reference", tmp_path / "images")


@pytest.mark.parametrize("extra, reason", [
    (["--gate", "miou=0.1"], "bad_2px"),
    (["--gate", "epe"], "epe=MAX_WORSE"),
    (["--gate", "epe=-1"], "from 0"),
    (["--gate", "epe=nan"], "from 0"),
    (["--gate", "epe=1", "--gate", "epe=2"], "twice"),
    (["--option", "nothing=1"], "options"),
])
def test_wrong_arguments_are_refused(tmp_path, scene, capsys, extra, reason):
    engine = engine_run(tmp_path / "run", (0, 0))
    assert reason in refused(capsys, tmp_path, scene, engine, "--reference", engine, *extra)


def test_a_gate_needs_a_reference_and_a_task_without_a_gate_needs_one_named(tmp_path, scene, capsys):
    engine = engine_run(tmp_path / "run", (0, 0), "depth")
    assert "--reference" in refused(capsys, tmp_path, scene, engine, "--gate", "epe=1")
    options = ["--task", "depth.metric.v1", *scene[2:]]
    assert "no default gate" in refused(capsys, tmp_path, options, engine, "--reference", engine)


def test_outputs_that_are_not_the_dataset_or_the_prediction_are_refused(tmp_path, scene, capsys):
    assert "other samples" in refused(capsys, tmp_path, scene, engine_run(tmp_path / "ids", (0, 0), ids=("a", "c")))
    assert "disparity" in refused(capsys, tmp_path, scene, engine_run(tmp_path / "name", (0, 0), "logits"))


def test_every_default_gate_is_on_a_metric_of_its_task():
    profile = tasks.get(STEREO).profile
    assert (profile.gate.metric, profile.gate.max_worse) == ("bad_2px", 0.002)
    with pytest.raises(ValueError, match="not a metric"):
        TaskProfile.parse({**profile.model_dump(mode="json"), "gate": {"metric": "miou", "max_worse": 0}})
