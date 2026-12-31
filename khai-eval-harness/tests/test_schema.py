# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import copy

import pytest
import yaml

from khai_eval.errors import ConfigError
from khai_eval.schema import load_run, load_task

TASK = {
    "id": "pas-retrieval-01", "kind": "deft", "request": "Improve retrieval on my data.",
    "budget": {"gpu_hours": 40, "wall_hours": 24},
    "facts": [{"name": "gpu_budget", "match": "budget|GPU", "answer": "40 GPU-hours"}],
    "answer_key": {"must_ask": ["gpu_budget"]},
    "kpi": {"metric": "retrieval_map", "target": 0.45},
    "hidden_test": {"annotations": "${EVAL_HIDDEN}/annotations.jsonl", "images": "${EVAL_HIDDEN}/images"},
}
RUN = {"khai": {"label": "v0.1", "checkout": "/khai", "command": ["khai"], "worker": ["w"]}, "trials": 2}


@pytest.fixture
def load(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_HIDDEN", "/hidden")

    def change(loader, base, **changes):
        document = copy.deepcopy(base)
        for path, value in changes.items():
            *parents, last = path.split("__")
            place = document
            for name in parents:
                place = place.setdefault(name, {})
            if value is None:
                place.pop(last)
            else:
                place[last] = value
        file = tmp_path / "file.yaml"
        file.write_text(yaml.safe_dump(document))
        return loader(file)

    return change


def test_a_task_is_read_with_its_variables(load):
    task = load(load_task, TASK)
    assert task.hidden_test.annotations == "/hidden/annotations.jsonl"
    assert (task.budget.gpu_hours, task.anchors.start, task.noise_floor) == (40.0, None, None)


@pytest.mark.parametrize("changes, message", [
    ({"noise_flor": 0.01}, "noise_flor: unknown field"),
    ({"budget__gpu_hours": "40"}, "budget.gpu_hours: must be a number"),
    ({"budget__gpu_hours": True}, "budget.gpu_hours: must be a number"),
    ({"budget__wall_hours": 0}, "more than 0"),
    ({"budget__wall_hours": None}, "budget.wall_hours: missing"),
    ({"kind": "other"}, "kind"),
    ({"kpi": None}, "kpi: a deft task needs it"),
    ({"hidden_test__images": "${EVAL_NOT_SET}"}, "EVAL_NOT_SET is not set"),
    ({"anchors": {"start": 0.5, "reference": 0.4}}, "reference must be above start"),
    ({"answer_key__must_ask": ["nothing"]}, "no fact is named"),
    ({"facts": [{"name": "a", "match": "(", "answer": "b"}], "answer_key": {}}, "facts.a.match: not a valid regex"),
    ({"kind": "negative"}, "answer_key.refusal"),
    ({"id": "../up"}, "id"),
])
def test_a_wrong_task_names_the_field(load, changes, message):
    with pytest.raises(ConfigError, match=message):
        load(load_task, TASK, **changes)


def test_a_run_gets_the_defaults(load):
    run = load(load_run, RUN)
    assert [variant.name for variant in run.variants] == ["full"]
    assert (run.trials, run.khai.adapter, run.limits.infra_retries) == (2, "v01", 1)


@pytest.mark.parametrize("changes, message", [
    ({"variants": [{"name": "no-skills", "disable": ["skills"]}]}, "no switch to turn off skills"),
    ({"variants": [{"name": "a"}, {"name": "a"}]}, "unique names"),
    ({"khai__env": {"KHAI_LLM_API_KEY": "x"}}, "credentials belong in khai.env_file"),
    ({"variants": [{"name": "a", "env": {"MY_TOKEN": "x"}}]}, "credentials belong"),
    ({"trials": 0}, "at least 1"),
    ({"trials": 1.5}, "whole number"),
    ({"khai__command": []}, "must not be empty"),
    ({"khai__worker": []}, "must not be empty"),
    ({"khai__stores": {"data": "relative"}}, "khai.stores.data"),
    ({"khai__stores": {"other": "/a"}}, "khai.stores.other"),
    ({"limits": {"poll_seconds": 0}}, "limits.poll_seconds"),
])
def test_a_wrong_run_names_the_field(load, changes, message):
    with pytest.raises(ConfigError, match=message):
        load(load_run, RUN, **changes)


def test_an_unreadable_file_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="cannot be read"):
        load_task(tmp_path / "missing.yaml")
    (tmp_path / "bad.yaml").write_text("a: [")
    with pytest.raises(ConfigError, match="cannot be read"):
        load_task(tmp_path / "bad.yaml")
