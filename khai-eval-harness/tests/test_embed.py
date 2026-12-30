# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""tools/embed.sh with a stand-in for docker: which command it runs, and that a stopped run leaves no container."""

import json
import os
import signal
import subprocess
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "tools" / "embed.sh"
DOCKER = """#!/usr/bin/env python3
import json, os, sys, time
with open(os.environ["DOCKER_LOG"], "a") as log:
    log.write(json.dumps(sys.argv[1:]) + "\\n")
if sys.argv[1] == "run":
    time.sleep(float(os.environ.get("DOCKER_SECONDS", "0")))
    sys.exit(int(os.environ.get("DOCKER_EXIT", "0")))
"""


@pytest.fixture
def start(tmp_path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "docker").write_text(DOCKER)
    (tmp_path / "bin" / "docker").chmod(0o755)
    (tmp_path / "snapshot").mkdir()
    (tmp_path / "snapshot" / "config.json").write_text("{}")
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "DOCKER_LOG": str(tmp_path / "log"),
           "EVAL_GEAR_IMAGE": "khai-pytorch:test", "EVAL_SNAPSHOT": str(tmp_path / "snapshot"), "EVAL_GPU": "3"}
    paths = [str(tmp_path / name) for name in ("model.pth", "annotations.jsonl", "images", "predictions")]

    def run(**changes):
        return subprocess.Popen([str(SCRIPT), *paths], env={**env, **changes}, stderr=subprocess.PIPE, text=True)

    return run


def calls(tmp_path):
    return [json.loads(line) for line in (tmp_path / "log").read_text().splitlines()]


def test_it_runs_inference_offline_on_the_chosen_gpu(start, tmp_path):
    assert start().wait(20) == 0
    command = calls(tmp_path)[0]
    text = " ".join(command)
    for part in ("--network none", "--pull=never", "--gpus device=3", "khai-pytorch:test inference --model siglip2-pas",
                 "--checkpoint /eval/checkpoint/model.pth", "--config /eval/results/predictions.config.json",
                 "--output /eval/results/predictions", f"{tmp_path / 'images'}:/eval/images:ro"):
        assert part in text
    assert json.loads((tmp_path / "predictions.config.json").read_text()) == {"model": {"snapshot": "/eval/snapshot"}}


def test_a_failed_container_fails_the_script(start):
    assert start(DOCKER_EXIT="7").wait(20) == 7


def test_missing_settings_are_named(start):
    run = start(EVAL_GPU="")
    assert run.wait(20) != 0
    assert "EVAL_GPU" in run.stderr.read()


def test_a_stopped_script_kills_its_container(start, tmp_path):
    run = start(DOCKER_SECONDS="20")
    deadline = time.monotonic() + 10
    while not (tmp_path / "log").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    run.send_signal(signal.SIGTERM)
    assert run.wait(10) != 0
    started, stopped = calls(tmp_path)
    assert stopped == ["kill", started[started.index("--name") + 1]]
