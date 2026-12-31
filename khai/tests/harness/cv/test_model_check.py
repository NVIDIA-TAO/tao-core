# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``check_model``: what KHAI can do with a model, before a user plans with it."""

import json
import tempfile

import pytest
from cv_gateway_support import site_config
from cv_plan_support import MODEL
from cv_request_support import image_answer, one_gpu_specs, renamed
from skill_support import with_own

from khai.core.errors import ProviderError, ValidationError
from khai.harness.cv import model_check
from khai.harness.cv.findings import ERROR, NOTE, OK
from khai.harness.cv.model_check import check_model
from khai.harness.cv.site import CvConfig
from khai.harness.skills import SKILLS_ROOT

RETRIEVAL, SEGMENTER, NAME = "our-retrieval", "our-segmenter", "ours"
IMAGE = f"registry.example/large@sha256:{'b' * 64}"
CALLS = "it calls {}, so the gateway needs that in its settings (/model)"
ANSWERS = (
    "The device that the model will run on, such as Jetson AGX Thor",
    "The type of its GPU, as the worker on it registers it",
)
OPEN = "not for this model: the gear model needs an answer to this question (string): {}"
CLASSES = "scoring/segmentation.semantic.v1/class_ids"
SEARCHED = "a search can try out {}"
# What the steps run for the model of KHAI, and what they need
OF_KHAI = [
    (OK, "data-gear/evaluate", "evaluate.{model} in {image}"),
    (OK, "data-gear/analyze", "analyze.{model}.retrieval in the image data_services"),
    (NOTE, "data-gear/analyze", CALLS.format("vision_model")),
    (OK, "data-gear/mine", "mine.{model} in {image}"),
    (OK, "data-gear/generate", "generate.synthetic in the image pytorch"),
    (NOTE, "data-gear/generate", CALLS.format("image_generator, image_checker, vision_model")),
    (OK, "data-gear/train/train", "train.{model} in {image}"),
]


def files_of(config):
    """When each file of the gateway was changed: those beside its site file and beside its databases."""
    folders = {config.site.parent, config.db.parent}
    return {
        path: path.stat().st_mtime_ns for folder in folders for path in folder.iterdir() if path.is_file()
    }


def lines(found, level=None):
    """The answer as tuples; with a ``level``, the texts of that level only."""
    if level is None:
        return [(one.level, one.about, one.text) for one in found]
    return [one.text for one in found if one.level == level]


@pytest.fixture
def described(tmp_path):
    """Writes the file with what an image says about its models: these ones, or the ``answer``."""

    def write(*specs, answer=None, **capabilities):
        file = tmp_path / "models.json"
        file.write_text(json.dumps(answer or image_answer(*specs, **capabilities)))
        return file

    return write


# ---- models that KHAI can use ------------------------------------------------------------------------------
def test_a_model_of_khai(tmp_path):
    found = lines(check_model(site_config(tmp_path), MODEL))
    settings = ("vision_lr", "text_lr", "weight_decay", "warmup_steps", "scheduler")
    assert found == [
        (
            OK,
            MODEL,
            "it reads retrieval.identities data, and its score is retrieval_map. Its training can use several"
            " GPUs",
        ),
        *(
            (level, uses, text.format(model=MODEL, image="the image pytorch"))
            for level, uses, text in OF_KHAI
        ),
        (OK, "hpo-gear", SEARCHED.format(", ".join(f"train.optim.{name}" for name in settings))),
        *((NOTE, "model-gear", OPEN.format(one)) for one in ANSWERS),
    ]


def test_a_model_that_only_a_file_describes(tmp_path, described):
    """On a site that has never heard of it, and for a task that no model of KHAI's own does."""
    file = described(renamed(SEGMENTER, like="segformer", sources={}))
    found = lines(check_model(site_config(tmp_path), SEGMENTER, file))
    write = "images: {<a name>: <its address>}, models: {our-segmenter: <that name>}"
    assert found == [
        (
            OK,
            SEGMENTER,
            "it reads semantic.class-mask data, and its score is miou. Its training can use several GPUs",
        ),
        (OK, "data-gear/evaluate", f"evaluate.{SEGMENTER} in the image of models.json"),
        (OK, "data-gear/analyze", f"analyze.{SEGMENTER}.semantic in the image data_services"),
        (OK, "data-gear/mine", f"mine.{SEGMENTER} in the image of models.json"),
        (OK, "data-gear/train/train", f"train.{SEGMENTER} in the image of models.json"),
        (
            NOTE,
            "data-gear/generate",
            f"not in the workflow: neither the request nor the model {SEGMENTER} names a synthetic method, so"
            " every round mines the data pool",
        ),
        (NOTE, "hpo-gear", "not for this model: it has no setting for a search"),
        *((NOTE, "model-gear", OPEN.format(one)) for one in ANSWERS),
        (NOTE, "a request", "has to name the file of a start model: the model brings none"),
        (
            NOTE,
            "a request",
            f"has to give {CLASSES}: The ids of the classes in the masks, in the order of the model's"
            " outputs.",
        ),
        (
            NOTE,
            "data-gear/SKILL.md",
            "the gateway does not take this model from the image of models.json yet. Write in the front"
            f" matter of {SKILLS_ROOT / 'data-gear' / 'SKILL.md'}: {write}. Then start it again",
        ),
    ]


def test_a_model_that_runs_on_one_gpu(tmp_path, described):
    [spec] = [spec for spec in one_gpu_specs() if spec.id == MODEL]
    [first, *_] = lines(check_model(site_config(tmp_path), MODEL, described(spec)))
    assert first == (
        OK,
        MODEL,
        "it reads retrieval.identities data, and its score is retrieval_map. Each step runs on one GPU",
    )


def test_what_a_model_says_itself_no_request_has_to_say(tmp_path, described):
    spec = renamed(SEGMENTER, like="segformer")
    options = {**(spec.manifest.get("defaults") or {}), "task_options": {"class_ids": [0, 1]}}
    file = described(renamed(SEGMENTER, like="segformer", defaults=options))
    found = check_model(site_config(tmp_path), SEGMENTER, file)
    assert not lines(found, ERROR)
    assert not [text for text in lines(found, NOTE) if CLASSES in text]


def test_a_model_of_a_gateway_that_runs(cv_gateway):
    """The check reads what the image has said from the gateway's database, and leaves no trace there."""
    gateway = cv_gateway(own_images={NAME: IMAGE}, own_models={RETRIEVAL: NAME})
    docker = gateway.site.docker()
    docker.images.add(IMAGE)
    docker.answers[IMAGE] = image_answer(renamed(RETRIEVAL))
    gateway.ask_images()
    config, started = CvConfig.load(gateway.site.folder), len(docker.profiles)
    before = files_of(config)
    assert config.db.with_name("plans.sqlite") in before

    found = lines(check_model(config, RETRIEVAL, root=gateway.plans.skills.root))
    assert found[1:8] == [
        (level, uses, text.format(model=RETRIEVAL, image=f"the image {NAME}"))
        for level, uses, text in OF_KHAI
    ]
    assert found[-1] == (OK, "data-gear/SKILL.md", f"the gateway takes this model from the image {NAME}")
    after = files_of(config)
    assert after.keys() == before.keys()
    changed = {path.name for path in after if after[path] != before[path]}
    assert changed <= {"plans.sqlite-shm"}  # SQLite's own list of who reads now
    assert len(docker.profiles) == started
    assert gateway.finish(gateway.start(model={"id": RETRIEVAL}))["status"] == "candidate_found"


def with_ours(folder, image=NAME):
    """KHAI's skills on a site that takes ``RETRIEVAL`` from this image."""
    return with_own(folder / "skills", images={NAME: IMAGE}, models={RETRIEVAL: image})


# ---- models that KHAI cannot use ---------------------------------------------------------------------------
def test_a_model_whose_image_nobody_has_asked(tmp_path):
    assert lines(check_model(site_config(tmp_path), RETRIEVAL, root=with_ours(tmp_path))) == [
        (
            ERROR,
            RETRIEVAL,
            f"The model {RETRIEVAL} cannot be used yet: KHAI has not asked its image {NAME} yet what it is"
            " like",
        ),
        (
            NOTE,
            RETRIEVAL,
            "somebody can ask the image by hand too: docker run --rm <image> describe > models.json. Then"
            f" check it with khai workflow check --model {RETRIEVAL} --description models.json",
        ),
    ]


def test_a_model_that_nobody_knows(tmp_path):
    found = check_model(site_config(tmp_path), "our-retreival", root=with_ours(tmp_path))
    [(level, name, text)] = lines(found)
    assert (level, name) == (ERROR, "our-retreival")
    assert text.startswith("The site has no model our-retreival. It has: ") and MODEL in text


def test_an_image_that_cannot_give_the_model(tmp_path, described):
    config = site_config(tmp_path)

    def problem(file, model=RETRIEVAL):
        [(level, name, text)] = lines(check_model(config, model, file))
        assert (level, name) == (ERROR, model)
        return text

    assert problem(described(renamed(SEGMENTER, like="segformer"))) == (
        f"the image of models.json does not have it. It has: {SEGMENTER}"
    )
    assert problem(described(answer=[1])).startswith(
        "the image of models.json does not answer as an image of KHAI does: "
    )
    unknown = renamed(RETRIEVAL).manifest | {"id": RETRIEVAL, "task_profiles": ["pose.6d.v1"]}
    told = image_answer(renamed(SEGMENTER, like="segformer"))
    told["capabilities"]["manifests"][RETRIEVAL] = unknown
    assert problem(described(answer=told)).startswith(
        "the image of models.json describes it in a way that KHAI cannot use: "
    )


def test_a_model_that_cannot_do_a_step_of_the_loop(tmp_path, described):
    able = [one for one in renamed(RETRIEVAL).manifest["operations"] if one not in ("mine", "train")]
    file = described(renamed(RETRIEVAL, operations=able))
    assert lines(check_model(site_config(tmp_path), RETRIEVAL, file)) == [
        (
            ERROR,
            RETRIEVAL,
            f"model/workflow: {RETRIEVAL} does not permit every operation deft_mining needs: it has no mine,"
            " train",
        )
    ]


def test_a_file_that_nobody_can_read(tmp_path):
    (tmp_path / "log.txt").write_text("docker: command not found")
    for name in ("log.txt", "none.json"):
        with pytest.raises(ValidationError, match=f"{name} cannot be read as what an image says") as error:
            check_model(site_config(tmp_path), RETRIEVAL, tmp_path / name)
        assert error.value.code == "invalid_description"


# ---- the check itself --------------------------------------------------------------------------------------
def test_it_says_what_the_compile_step_and_the_preparation_say(tmp_path, monkeypatch):
    root = with_own(tmp_path / "skills")
    file = root / "data-gear" / "workflow.yaml"
    file.write_text(file.read_text().replace("used: ${vars.rows}", "used_up: ${vars.rows}"))
    found = check_model(site_config(tmp_path), MODEL, root=root)
    assert any("used_up" in text for text in lines(found, ERROR))

    def fails(*_):
        raise ProviderError("model_unavailable", "The hub is down")

    monkeypatch.setattr(model_check._Files, "ensure", fails)
    [text] = lines(check_model(site_config(tmp_path), MODEL), ERROR)
    assert "The hub is down" in text


def test_a_model_that_the_site_takes_from_an_image_of_khai(tmp_path, described):
    """The file describes a newer image."""
    file, root = described(renamed(RETRIEVAL)), with_ours(tmp_path, "pytorch")
    found = check_model(site_config(tmp_path), RETRIEVAL, file, root)
    text = "the gateway takes this model from the image pytorch"
    assert lines(found)[-1] == (OK, "data-gear/SKILL.md", text)


def test_it_leaves_nothing_behind(tmp_path, monkeypatch, described):
    for folder in ("site", "temporary"):
        (tmp_path / folder).mkdir()
    file, config = described(renamed(RETRIEVAL)), site_config(tmp_path / "site")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "temporary"))
    assert not lines(check_model(config, RETRIEVAL, file), ERROR)
    assert lines(check_model(config, "none"), ERROR)
    assert list((tmp_path / "temporary").iterdir()) == []
    assert [path.name for path in (tmp_path / "site").iterdir()] == ["site.json"]
