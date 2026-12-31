# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The step ``model-gear/evaluate`` as a worker runs it: KHAI fills in the command of the card and hands the
files over, the program of the step runs with the real ``khai-op``, and KHAI reads what it wrote."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import numpy as np
import pytest

from khai.core.cv.vocab import ArtifactSchema
from khai.harness.cv.formats import MEASUREMENTS, json_formats
from khai.harness.cv.objects import ObjectStore
from khai.harness.skills import SKILLS_ROOT
from khai.harness.workflow.files import INPUTS, OUTPUTS, StepFiles
from khai.harness.workflow.objects import bare
from khai.harness.workflow.services import Services
from khai.harness.workflow.skills import SkillFolders
from khai.harness.workflow.steps.command import CommandTask
from khai.harness.workflow.steps.exchange import Exchange

STEP = "model-gear/evaluate"
TARGET = np.full((4, 5), 20.0, np.float32)
SCENES = ("a", "b")
KHAI_OP = "import sys; from khai.op.cli import main; sys.exit(main(sys.argv[1:]))"


class Bench:
    """One site with the ground truth of two scenes, and a folder for the container of the step."""

    def __init__(self, root: Path) -> None:
        self.root, self.store, skills = root, ObjectStore(root / "objects"), SkillFolders(SKILLS_ROOT)
        self.task = CommandTask(Exchange(self.store, json_formats()), skills, lambda plan_id: Services())
        body = skills.cards()[STEP].body
        skill = {"fingerprint": skills.fingerprint(STEP)}
        self.step = SimpleNamespace(uses=STEP, skill=skill, **{key: body[key] for key in ("task", "outputs")})
        self.step.requirements = {"network": "none"}
        (root / "eval" / "images").mkdir(parents=True)
        rows = []
        for name in SCENES:
            np.save(root / "eval" / "images" / f"{name}.npy", TARGET)
            rows.append({"sample_id": name, "file_name": f"{name}.png", "target": {"path": f"{name}.npy"}})
        (root / "eval" / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (root / "bin").mkdir()
        (root / "bin" / "khai-op").write_text(f"#!{sys.executable}\n{KHAI_OP}\n")
        (root / "bin" / "khai-op").chmod(0o755)

    def engine_outputs(self, error):
        """What ``run_engine`` hands on for an engine whose disparities are all off by ``error``."""
        samples = []
        for name in SCENES:
            np.save(self.root / "disparity.npy", (TARGET + error)[None, None])
            tensor = self.store.put_file(self.root / "disparity.npy", ArtifactSchema.OUTPUT_TENSOR)
            output = {"name": "disparity", "dtype": "float32", "shape": [1, 1, 4, 5], "file": tensor}
            samples.append({"id": name, "outputs": [output]})
        hardware = {"platform": "jetson", "arch": "aarch64", "gpu": "GPU", "compute_capability": "11.0"}
        hardware |= {"driver": "1", "cuda": "13.0", "memory_mb": 1, "mig": False, "tensorrt": "10.16"}
        listed = {"schema": "khai.engine-outputs.v1", "model": "m", "graph": "model", "engine": "0" * 64}
        listed |= {"producer": {"package": "p", "version": "1", "libraries": {}}}
        listed |= {"hardware": hardware, "samples": samples}
        return self.store.put_json(listed, ArtifactSchema.ENGINE_OUTPUTS)

    def run(self, name, outputs, reference, **settings):
        """The step's outputs, or None when it failed, and what it said."""
        call = SimpleNamespace(step=self.step, plan_id="plan", scope={})
        call.inputs = {"outputs": outputs, "data": str(self.root / "eval"), "reference": reference}
        call.settings = {"task": "depth.stereo.v1", "gates": {}, "options": {}, **settings}
        files = StepFiles(name, PurePosixPath(self.root / "jobs"))
        program = self.task.program(call, files, None)

        folder = Path(files.folder)
        (folder / OUTPUTS).mkdir(parents=True)
        for inside, file in files.inputs.items():
            (folder / INPUTS / inside).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, folder / INPUTS / inside)
        shutil.move(self.store.root, self.root / "hidden")  # a worker does not see the files of the gateway
        for document, value in files.documents.items():
            (folder / document).write_text(json.dumps(value))
        env = {**os.environ, "PATH": f"{self.root / 'bin'}:{os.environ['PATH']}"}
        argv = [sys.executable if one == "python3" else one for one in program.argv]
        done = subprocess.run(argv, env=env, capture_output=True, text=True, check=False)
        shutil.move(self.root / "hidden", self.store.root)
        given = self.task.outputs(call, folder / OUTPUTS) if done.returncode == 0 else None
        return given, done.returncode, done.stderr


@pytest.fixture
def bench(tmp_path):
    return Bench(tmp_path)


@pytest.fixture
def reference(bench):
    """The measurements of the original model, off by 0.5 everywhere, as an evaluation writes them."""
    none = {"bad_1px_count": 0, "bad_2px_count": 0, "bad_3px_count": 0, "d1_count": 0, "invalid_count": 0}
    size = {"valid_pixels": TARGET.size, "epe_sum": 0.5 * TARGET.size, "median_disparity": 20.0}
    rows = [{"sample_id": name, **none, **size} for name in SCENES]
    (bench.root / "measurements.json").write_text(json.dumps(rows))
    file = bench.root / "measurements.json"
    return {**bench.store.put_file(file, MEASUREMENTS), "name": file.name}


def test_an_engine_is_scored_and_compared_with_the_original_model(bench, reference):
    outputs = bench.engine_outputs(0.6)

    given, code, said = bench.run("near", outputs, reference, gates={"epe": 0.2, "bad_2px": 0})
    assert code == 0, said
    report = given["report"]
    assert given["holds"] is True
    assert report["samples"] == 2 and report["metrics"]["epe"] == pytest.approx(0.6)
    assert report["reference"]["metrics"]["epe"] == pytest.approx(0.5)
    assert [gate["metric"] for gate in report["gates"]] == ["epe", "bad_2px"]
    assert json.loads(bench.store.path(bare(given["measurements"])).read_text())[0]["sample_id"] == "a"

    # a gate that does not hold is an answer and no failure, and one step can be the reference of the next
    given, code, said = bench.run("far", outputs, reference, gates={"epe": 0.05})
    assert (code, given["holds"]) == (0, False), said
    given, code, said = bench.run("same", outputs, given["measurements"], gates={"epe": 0})
    assert (code, given["holds"]) == (0, True), said


def test_without_gates_the_gate_of_the_task_counts(bench, reference):
    given, code, said = bench.run("own", bench.engine_outputs(2.5), reference)

    assert code == 0, said
    assert [gate["metric"] for gate in given["report"]["gates"]] == ["bad_2px"]
    assert given["holds"] is False


def test_a_wrong_setting_fails_the_step_and_says_why(bench, reference):
    given, code, said = bench.run("wrong", bench.engine_outputs(0.5), reference, gates={"speed": 1})

    assert (given, code) == (None, 2)
    assert "--gate speed=1: depth.stereo.v1 has the metrics epe" in said
    assert not (bench.root / "jobs" / "wrong" / OUTPUTS / "holds.json").exists()


def test_the_outputs_of_an_engine_are_kept_as_long_as_their_list(bench):
    listed = bench.engine_outputs(0.5)
    tensors = {one["outputs"][0]["file"]["sha256"] for one in bench.store.read_json(listed)["samples"]}

    assert bench.store.named(listed) == {listed["sha256"], *tensors}
