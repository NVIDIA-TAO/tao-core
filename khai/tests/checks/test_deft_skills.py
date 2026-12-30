# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DEFT skills in ``khai/skills/``: ``data-gear`` and its op skills. KHAI's workflow engine runs their
step cards and ready files (``test_gear_skills`` checks what the skills say about those), and other agent
harnesses run the DEFT loop with ``data-gear/scripts/deft.py``. Checks that KHAI's skill loader accepts
them, that ``deft.py`` reads the images from the front matter as KHAI does, that every file a skill names
exists, that deft.py runs as a script, and that its in-image code (``in_image.py``) still builds Jobs and
host decisions with the current KHAI contracts."""
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from khai.harness.skills import load_skills
from khai.harness.workflow.skills import SkillFolders

KHAI = Path(__file__).resolve().parents[2]
SKILLS = KHAI / "skills"
SCRIPTS = SKILLS / "data-gear" / "scripts"
OPERATIONS = SCRIPTS / "operations.json"
# The DEFT skill set. The folder's other skills, deft-loop among them, are KHAI's agents' own.
DEFT = ("data-gear", "data-gear/data", "data-gear/evaluate", "data-gear/analyze", "data-gear/route",
        "data-gear/review", "data-gear/mine", "data-gear/generate", "data-gear/groups",
        "data-gear/train", "data-gear/keep-best")
# The ops each op skill documents; its "**Container:**" line must name their image.
SKILL_OPERATIONS = {
    "data-gear/data": ("probe", "snapshot", "check_disjoint"),
    "data-gear/evaluate": ("evaluate",),
    "data-gear/analyze": ("analyze",),
    "data-gear/mine": ("mine",),
    "data-gear/generate": ("generate",),
    "data-gear/train": ("train",),
}
NAMED_FILE = re.compile(r"`((?:\.\./|examples/|references/|scripts/)[\w./-]+\.(?:md|json|py))`")


def _script(name):
    """``jobs.py`` or ``in_image.py`` of the deft skill as a module: neither imports from its folder."""
    spec = importlib.util.spec_from_file_location(f"deft_skill_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_khai_s_skill_loader_accepts_every_deft_skill():
    """The gateway loads every folder in khai/skills/ at start-up and does not start if one is invalid:
    front matter whose name is not the folder's (lowercase letters, digits and hyphens, at most 64) or
    whose description is not 1 to 1,024 characters, empty instructions, or a file that is not UTF-8
    text of at most 32 KiB. These are the Agent Skills rules, plus the size limit."""
    assert set(DEFT) <= set(load_skills(SKILLS).skills)


@pytest.fixture(name="skill_images")
def _skill_images(monkeypatch):
    monkeypatch.syspath_prepend(SCRIPTS)  # as when Python runs deft.py, which imports jobs.py
    yield _script("deft").skill_images
    sys.modules.pop("jobs", None)


def test_deft_py_reads_the_images_from_the_front_matter_as_khai_does(skill_images):
    file = SKILLS / "data-gear" / "SKILL.md"
    images = skill_images(file)
    assert images == yaml.safe_load(file.read_text().split("---\n")[1])["images"]
    assert images == SkillFolders(SKILLS).masters()["data-gear"].images
    operations = json.loads(OPERATIONS.read_text())
    assert {operations["default_image"], *operations["operation_images"].values()} == set(images)


@pytest.mark.parametrize("front", ["name: deft\n", "images:\nname: deft\n"])
def test_deft_py_ends_when_the_front_matter_names_no_image(tmp_path, skill_images, front):
    file = tmp_path / "SKILL.md"
    file.write_text(f"---\n{front}---\n\nimages:\n  pytorch: in the text\n")
    with pytest.raises(SystemExit, match="names no images"):
        skill_images(file)


def test_an_operation_runs_in_the_image_of_its_step_card():
    """The skills say it twice: ``operations.json`` for an agent that runs them by hand, cards for KHAI."""
    pins = json.loads(OPERATIONS.read_text())
    images = {}
    for name in DEFT:
        for path in (SKILLS / name).glob("skill.yaml"):
            card = yaml.safe_load(path.read_text())
            for step in card.get("steps", {name: card}).values():
                if "job" in step["task"]:
                    images[step["task"]["job"]["operation"]] = step["task"]["image"]
    assert {"train", "evaluate", "analyze", "mine", "snapshot"} <= set(images)
    for operation, image in images.items():
        assert pins["operation_images"].get(operation, pins["default_image"]) == image, operation


def test_each_op_skill_names_the_container_its_ops_run_in():
    pins = json.loads(OPERATIONS.read_text())
    for skill, operations in SKILL_OPERATIONS.items():
        text = (SKILLS / skill / "SKILL.md").read_text()
        stated = re.search(r"\*\*Container:\*\* (\w+)", text).group(1)
        for operation in operations:
            image = pins["operation_images"].get(operation, pins["default_image"])
            assert image == stated, (skill, operation)


def test_every_file_a_skill_names_exists_and_every_example_parses():
    for folder in (SKILLS / name for name in DEFT):
        for path in folder.rglob("*.md"):
            for name in NAMED_FILE.findall(path.read_text()):
                assert (path.parent / name).is_file(), f"{path.relative_to(SKILLS)} names {name}"
        for example in folder.glob("examples/*.json"):
            json.loads(example.read_text())


def _put(cas, data, schema):
    digest = hashlib.sha256(data).hexdigest()
    (cas / digest).write_bytes(data)
    return {"uri": f"file:///khai/jobs/cas/{digest}", "sha256": digest, "schema": schema}


@pytest.fixture(name="work")
def _work(tmp_path):
    """A work folder as ``deft.py init`` leaves it, with a one-row proxy snapshot in ``cas/``."""
    in_image = _script("in_image")
    cas = tmp_path / "cas"
    cas.mkdir()
    settings = {
        "work_id": "t", "plan_id": "deft-t", "images": {}, "operation_images": {},
        "default_image": "pytorch", "data": str(tmp_path), "models": None, "user": "1000:1000",
        "gpus": "none", "shm_size": "8g", "model": "siglip2-pas",
        "config": {"model": {"snapshot": "/khai/models/hf/siglip2"},
                   "gap_options": {"vocab_dir": "/khai/data/vocab"}},
        "methods": {"gap_analysis": {"name": "astra_attribute", "params": {"verify": False}}},
        "kpi": {"objectives": [{"metric": "retrieval_map", "target": 0.7}]},
    }
    (tmp_path / "deft.json").write_text(json.dumps(settings))
    in_image.in_bind(tmp_path, SimpleNamespace())
    rows = _put(cas, b'{"sample_id": "q1", "file_name": "a.jpg", "identity": "p1"}\n', "dataset-file")
    image = _put(cas, b"not really a jpeg", "dataset-file")
    bundle = {"schema_version": 1, "role": "proxy", "format": "retrieval.identities",
              "manifest": "annotations.jsonl", "files": {"annotations.jsonl": rows, "images/a.jpg": image}}
    refs = {
        "checkpoint": _put(cas, b"weights", "model-checkpoint"),
        "rows": rows,
        "proxy": _put(cas, json.dumps(bundle).encode(), "khai.dataset.v1"),
        "predictions": _put(cas, b"[]", "model-predictions"),
        "embeddings": _put(cas, b"vectors", "model-embeddings"),
    }
    return SimpleNamespace(in_image=in_image, jobs=_script("jobs"), path=tmp_path, refs=refs)


def _prepare(work, step, spec):
    folder = work.path / "jobs" / step
    folder.mkdir(parents=True)
    (folder / "spec.json").write_text(json.dumps(spec))
    answer = work.in_image.in_prepare(work.path, SimpleNamespace(step=step))
    job = json.loads((folder / "job.json").read_text()) if (folder / "job.json").is_file() else None
    return answer, job


def test_a_probe_job_carries_the_decision_values_it_needs(work):
    spec = {"operation": "probe", "stage": "planning",
            "options": {"uri": "/khai/data/proxy", "call_id": "cmd_1"}}
    answer, job = _prepare(work, "data-proxy-probe", spec)
    assert answer == {"inputs": 0}
    assert job["stage"] == "planning" and job["payload"]["model"] == ""
    assert job["payload"]["options"]["datasets"]["image_extensions"]
    assert job["idempotency_key"] == job["payload"]["op_key"]


def test_an_evaluate_job_stages_the_bundle_and_every_file_in_it(work):
    request = {"schema_version": 1, "checkpoint": work.refs["checkpoint"], "dataset": work.refs["proxy"],
               "dataset_role": "proxy"}
    spec = {"operation": "evaluate", "component": "evaluate.siglip2-pas", "request": request}
    answer, job = _prepare(work, "baseline", spec)
    payload = job["payload"]
    binding = json.loads((work.path / "binding.json").read_text())
    assert answer == {"inputs": 4}
    assert payload["options"]["component"] == "evaluate.siglip2-pas" and payload["pack"] == "siglip2-pas"
    assert payload["checkpoint"] == work.refs["checkpoint"]["sha256"]
    assert payload["config"]["model"]["snapshot"] == "/khai/models/hf/siglip2"
    assert payload["scoring"]["retrieval"]["block_scores"] > 0
    assert payload["options"]["binding_digest"] == binding["fingerprint"]


def test_an_analyze_job_takes_the_round_history_and_the_step_s_params(work):
    context = {"dataset_role": "proxy", "protocol": "khai-retrieval-cosine-map.v2",
               "checkpoint": work.refs["checkpoint"], "dataset": work.refs["rows"],
               "predictions": work.refs["predictions"], "embeddings": work.refs["embeddings"],
               "snapshot": work.refs["proxy"]}
    request = {"schema_version": 1, "task_profile": "embedding.retrieval.v1",
               "options": {"vocab_dir": "/khai/data/vocab"}, "context": context}
    spec = {"operation": "analyze", "component": "analyze.siglip2-pas.retrieval", "request": request,
            "history": {"round": 2, "pool_used": 0.25},
            "methods": {"gap_analysis": {"name": None, "params": {"workers": 2}}}}
    _, job = _prepare(work, "round-2-gap", spec)
    payload = job["payload"]
    method = payload["options"]["methods"]["gap_analysis"]
    assert (payload["model"], payload["pack"], payload["config"]) == ("siglip2-pas", "", {})
    assert method["name"] == "astra_attribute" and method["params"]["verify"] is False
    assert method["params"]["workers"] == 2 and method["params"]["minimum_support"] == 20
    options = payload["options"]["request"]["options"]
    assert options == {"vocab_dir": "/khai/data/vocab", "round": 2, "pool_used": 0.25}


def test_an_analyze_job_of_astra_discover_takes_the_round_history_too(work):
    context = {"dataset_role": "proxy", "protocol": "khai-retrieval-cosine-map.v2",
               "checkpoint": work.refs["checkpoint"], "dataset": work.refs["rows"],
               "predictions": work.refs["predictions"], "embeddings": work.refs["embeddings"],
               "snapshot": work.refs["proxy"]}
    request = {"schema_version": 1, "task_profile": "embedding.retrieval.v1",
               "options": {"vocab_dir": "/khai/data/vocab"}, "context": context}
    spec = {"operation": "analyze", "component": "analyze.siglip2-pas.retrieval", "request": request,
            "history": {"round": 2, "pool_used": 0.25},
            "methods": {"gap_analysis": {"name": "astra_discover", "params": {"samples": 50}}}}
    _, job = _prepare(work, "round-2-types", spec)
    options = job["payload"]["options"]
    method = options["methods"]["gap_analysis"]
    assert (method["name"], method["params"]["samples"]) == ("astra_discover", 50)
    assert options["request"]["options"] == {"vocab_dir": "/khai/data/vocab", "round": 2, "pool_used": 0.25}


def _routing(component):
    decision = {"failure_id": "f1", "disposition": "propose", "reason_code": "ADVISED_GENERATE",
                "component": {"component_id": component, "version": "1.0.0", "configuration": {}},
                "selectors": {}, "query_sample_ids": ["q1"]}
    choice = {"actions": ["generate"], "share": 1.0, "reason": "test",
              "causes": [{"cause": "RC-01", "name": "bottom color=grey", "failures": 1}]}
    return {"schema_version": 1, "task_profile": "embedding.retrieval.v1", "report_digest": "0" * 64,
            "rules_digest": "0" * 64, "status": "proposed", "decisions": [decision], "choice": choice}


SDG = {"name": "zimage_t2i_v2", "params": {
    "generator": {"base_url": "http://generator.example/v1", "model": "m", "api_key_env": "KHAI_SDG_API_KEY"},
    "verifier": {"base_url": "http://verifier.example"}, "vocab_dir": "/khai/data/vocab",
    "detector": "/khai/models/peoplenet.onnx"}}


def _generate(routing, namespace, methods):
    return {"operation": "generate", "component": "generate.synthetic", "methods": methods,
            "request": {"schema_version": 1, "routing": routing, "namespace": namespace}}


def test_a_generate_job_is_packless_and_names_its_endpoints_and_key_variables(work):
    answer, job = _prepare(work, "round-2-generate",
                           _generate(_routing("generate.synthetic"), "round-2", {"synthetic": SDG}))
    payload = job["payload"]
    method = payload["options"]["methods"]["synthetic"]
    assert answer == {"inputs": 0}
    assert (payload["model"], payload["pack"], payload["checkpoint"]) == ("", "", "")
    assert method["params"]["detector"] == "/khai/models/peoplenet.onnx" and method["params"]["count"] == 100
    names, urls = work.jobs.endpoints(method)
    assert names == ["KHAI_SDG_API_KEY"] and len(urls) == 2


def test_a_generate_step_the_routing_sends_nothing_gets_khai_s_empty_result(work):
    answer, job = _prepare(work, "round-1-generate", _generate(_routing("mine.siglip2-pas"), "round-1", {}))
    empty = json.loads((work.path / "results" / "round-1-generate.json").read_text())
    assert answer["unrouted"] is True and job is None
    assert (empty["count"], empty["sample_ids"], empty["dataset"]) == (0, [], None)


def _evaluation(work, name, value, dataset=None):
    document = {"metrics": {"retrieval_map": value, "recall_at_1": value, "recall_at_5": value},
                "protocol": "khai-retrieval-cosine-map.v2",
                "provenance": {"dataset": dataset or work.refs["proxy"], "dataset_role": "proxy",
                               "binding_digest": "b", "checkpoint": work.refs["checkpoint"]}}
    (work.path / "results").mkdir(exist_ok=True)
    (work.path / "results" / f"{name}.json").write_text(json.dumps(document))


def _keep_best(work):
    step = SimpleNamespace(step="best", previous="previous", candidate="candidate")
    return work.in_image.in_keep_best(work.path, step)


@pytest.mark.parametrize(("candidate", "accepted", "met"), [(0.6, True, False), (0.5, False, False),
                                                            (0.8, True, True)])
def test_keep_best_keeps_only_a_strictly_better_candidate_and_reports_the_kpi(work, candidate, accepted, met):
    _evaluation(work, "previous", 0.5)
    _evaluation(work, "candidate", candidate)
    answer = _keep_best(work)
    assert (answer["accepted"], answer["kpi_met"]) == (accepted, met)


@pytest.mark.parametrize(("least", "met"), [(0.6, True), (0.9, False)])
def test_the_kpi_holds_in_task_guards_and_leaves_system_guards_to_the_model_gear(work, least, met):
    settings = json.loads((work.path / "deft.json").read_text())
    settings["kpi"]["guards"] = [{"metric": "recall_at_1", "min": least},  # task: the objectives'
                                 {"task": "system", "metric": "latency_ms", "max": 5.0}]
    (work.path / "deft.json").write_text(json.dumps(settings))
    work.in_image.in_bind(work.path, SimpleNamespace())
    _evaluation(work, "previous", 0.5)
    _evaluation(work, "candidate", 0.8)
    assert _keep_best(work)["kpi_met"] is met


def test_keep_best_refuses_evaluations_of_other_data(work):
    _evaluation(work, "previous", 0.5)
    _evaluation(work, "candidate", 0.9, dataset=work.refs["rows"])
    with pytest.raises(ValueError, match="matching dataset"):
        _keep_best(work)


ASTRA = {"name": "astra_attribute", "params": {"verify": False, "base_url": "https://vlm.example/v1"}}


@pytest.mark.parametrize(("operation", "methods", "gpus", "network"), [
    ("mine", {"gap_analysis": ASTRA}, True, False),  # mine carries the analysis params but calls nothing
    ("generate", {"synthetic": SDG}, False, True),  # SDG calls its services and uses no GPU
    ("analyze", {"gap_analysis": ASTRA}, False, True),  # a data_services op; astra names its VLM
])
def test_a_job_gets_gpus_if_its_op_uses_them_and_a_network_if_its_method_names_an_endpoint(
        work, monkeypatch, operation, methods, gpus, network):
    calls = []
    started = SimpleNamespace(returncode=0)
    monkeypatch.setattr(work.jobs, "docker", lambda *argv, **_: calls.append(argv) or started)
    settings = {**json.loads((work.path / "deft.json").read_text()), "gpus": "0,1",
                "images": {"pytorch": "p@sha256:1", "data_services": "d@sha256:2"},
                "operation_images": {"analyze": "data_services"}}
    (work.path / "jobs" / "step").mkdir(parents=True)
    job = {"operation": operation, "payload": {"options": {"methods": methods}}}
    (work.path / "jobs" / "step" / "job.json").write_text(json.dumps(job))
    work.jobs.start(work.path, settings, "step", True)
    argv = calls[0]
    assert ("--gpus" in argv) is gpus and ("CUDA_VISIBLE_DEVICES=0,1" in argv) is gpus
    assert ("host.docker.internal:host-gateway" in argv) is network and ("none" in argv) is not network


def test_deft_py_runs_from_any_folder_and_offers_every_step_of_the_loop(tmp_path):
    """deft.py imports jobs.py from its own folder, as Python runs a script, wherever it is run from."""
    process = subprocess.run([sys.executable, str(SCRIPTS / "deft.py"), "-h"], cwd=tmp_path,
                             capture_output=True, text=True, check=True)
    commands = set(re.search(r"\{([a-z,-]+)\}", process.stdout).group(1).split(","))
    steps = {"init", "checkpoint", "data", "check-disjoint", "evaluate", "analyze", "route", "mine",
             "generate", "train", "keep-best"}
    assert commands >= steps | {"run", "wait", "cancel", "show", "usage"}
