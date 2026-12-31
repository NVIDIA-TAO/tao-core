# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What KHAI adds to the steps of a CV plan when a workflow file is compiled, and what it refuses then."""

from dataclasses import replace
from pathlib import Path

import pytest
from container_support import IMAGE
from cv_plan_support import (
    CARDS,
    DEFT_SKILLS,
    IMAGES,
    METRIC,
    MODEL,
    SERVERS,
    cv_plan,
    drop,
    inner,
    methods,
    workflow_file,
)

from khai.core.cv.container import Stage
from khai.core.cv.resolved import EMBEDDING_SPACE, SCORING, Uses, resolve
from khai.core.cv.vocab import Module
from khai.harness.cv.formats import EVALUATION, ROWS
from khai.harness.cv.jobs import method_of
from khai.harness.skills import SKILLS_ROOT
from khai.harness.workflow.compile import settings_problems
from khai.harness.workflow.skills import SkillFolders

VISION, DRAWS, CHECKS = "vision_model", "image_generator", "image_checker"
NO_TEST_SET = ("proxy", "mining_pool")


def loop():
    """The whole loop for a plan that cannot generate, and whose rounds have no review."""
    return workflow_file("data-gear", "generate", "review")


def changed(document, id, part="inputs", **lines):
    """``document`` with some lines of one step changed."""
    step = inner(document, id)
    step[part] = {**step.get(part, {}), **lines}
    return document


def compiled(document, **plan):
    """The steps of the compiled file, by the ids of the file."""
    locked = cv_plan(**plan).compile(document).document
    ids = [step["id"] for step in document["steps"] if "loop" not in step]
    ids += [step["id"] for one in document["steps"] if "loop" in one for step in one["loop"]["steps"]]
    ids += [step["id"] for step in document.get("final", [])]
    return {id: inner(locked, id) for id in ids}


def _jobs(locked):
    """The name and the image of every Job in a compiled file."""
    for step in [*locked["steps"], *locked["final"]]:
        for one in step["loop"]["steps"] if "loop" in step else [step]:
            if "job" in one["task"]:
                yield {"name": one["id"], "image": one["task"]["image"]}


def card(uses, job=None, **body):
    """The site's cards with one changed: other lines of its Job, or other fields."""
    own = CARDS[uses]
    if job is not None:
        body["task"] = {**own.body["task"], "job": {**own.body["task"]["job"], **job}}
    return {"cards": {**CARDS, uses: replace(own, body={**own.body, **body})}}


# ---- the model ---------------------------------------------------------------------------------------------
def test_only_a_job_that_runs_the_model_gets_it_with_its_settings():
    plan = cv_plan(chosen=methods(generates=True), gpus=2)
    steps = compiled(workflow_file(), chosen=methods(generates=True), gpus=2)
    jobs = {id: step["task"]["job"] for id, step in steps.items() if "job" in step["task"]}
    runs_it = {id for id, job in jobs.items() if "config" in job}
    assert runs_it == {
        "baseline", "mine", "train", "evaluate", "best-on-benchmark", "start-on-benchmark"
    }  # fmt: skip
    for id in runs_it:
        assert jobs[id]["model"] == MODEL and jobs[id]["pack"] == plan.binding.pack
        assert jobs[id]["config"] == plan.binding.config and jobs[id]["config"]["train"]["num_gpus"] == 2
        assert jobs[id]["binding"] == plan.binding.fingerprint
        assert jobs[id]["task_profiles"] == [plan.binding.profile]
    assert jobs["gap"]["model"] == MODEL and jobs["gap"]["task_profiles"] == [plan.binding.profile]
    for id in ("proxy", "pool", "benchmark", "disjoint", "generate"):
        assert not jobs[id].keys() & {"model", "pack", "config", "binding", "task_profiles"}


def test_the_steps_that_run_the_model_run_in_its_own_image():
    """A site can have the model in an image of its own. The other steps run in the image of their card."""
    own = "registry.example/ours@sha256:" + "a" * 64
    plan = cv_plan(chosen=methods(generates=True), offer={"images": {**IMAGES, "ours": own}})
    spec = replace(plan.binding.spec, image="ours")
    ours = replace(plan, binding=replace(plan.binding, spec=spec))
    images = [
        {step["name"]: step["image"] for step in _jobs(one.compile(workflow_file()).document)}
        for one in (plan, ours)
    ]
    moved = {name for name, image in images[1].items() if image != images[0][name]}
    assert moved == {
        "baseline", "rounds.mine", "rounds.train", "rounds.evaluate", "best-on-benchmark",
        "start-on-benchmark",
    }  # fmt: skip
    assert {images[1][name] for name in moved} == {own}
    assert images[1]["rounds.gap"] == IMAGES["data_services"]
    assert images[1]["rounds.generate"] == IMAGES["pytorch"]  # it draws images, and never opens the model


def test_a_step_that_the_model_cannot_do_is_refused():
    plan = cv_plan()
    spec = plan.binding.spec
    able = [one for one in spec.manifest["operations"] if one != "mine"]
    poor = replace(spec, manifest={**spec.manifest, "operations": able})
    plan = replace(plan, binding=replace(plan.binding, spec=poor))
    assert plan.problems(loop()) == [f"rounds.mine: the model {MODEL} cannot mine. Leave the step out"]


def test_a_card_that_names_no_job_of_the_worker_images_is_refused():
    plan = cv_plan(offer=card("data-gear/mine", {"component": "mine.other"}))
    assert plan.problems(loop()) == [f"rounds.mine: KHAI has no Job mine with mine.other for {MODEL}"]
    plan = cv_plan(offer=card("data-gear/data/check_disjoint", {"operation": "compare"}))
    assert f"disjoint: KHAI has no Job compare for {MODEL}" in plan.problems(loop())


# ---- the method and what else a Job decides with -----------------------------------------------------------
@pytest.mark.parametrize("name", ["knn_embedding", "hybrid_mining", "deterministic_v2"])
def test_a_job_gets_every_setting_of_the_approved_method(name):
    """The request of a mining Job carries them too: for knn_embedding only those that pick the rows."""
    chosen = methods(mining={"name": name, "params": {}})
    step = compiled(loop(), chosen=chosen)["mine"]
    defaults = cv_plan(chosen=chosen).complete_defaults["methods"]["mining"][name]
    job = step["task"]["job"]
    assert job["method"] == {"mining": "${with.method}"} and step["with"]["method"] == name
    assert set(job["settings"]["mining"]) == set(defaults)
    given = {key: value for key, value in step["with"].items() if key != "method"}
    assert given == {key: value for key, value in defaults.items() if value is not None}
    if name == "knn_embedding":
        assert job["configuration"] == ["top_k", "max_samples", "similarity_threshold"]
    else:
        assert set(job["configuration"]) == set(defaults)


def test_a_value_of_the_plan_is_the_value_of_the_step():
    chosen = methods(mining={"name": "knn_embedding", "params": {"top_k": 40}})
    assert compiled(loop(), chosen=chosen)["mine"]["with"]["top_k"] == 40
    found = cv_plan(chosen=chosen).problems(changed(loop(), "mine", "with", top_k=10))
    assert found == ["rounds.mine: top_k is 10, but the approved plan says 40. Leave the line out"]
    found = cv_plan(chosen=chosen).problems(changed(loop(), "mine", "with", top_k="${loop.round}"))
    text = "rounds.mine.top_k: the approved plan says 40, so no step can choose it. Leave the line out"
    assert found == [text]


def test_a_step_runs_no_other_method_than_the_approved_one():
    found = cv_plan().problems(changed(loop(), "mine", "with", method="hybrid_mining"))
    assert found == [
        "rounds.mine: method is hybrid_mining, but the approved plan says knn_embedding."
        " Use ${plan.methods.mining}"
    ]
    plan = cv_plan(offer=card("data-gear/mine", {"method": {"mining": "hybrid_mining"}}))
    assert plan.problems(loop()) == [
        "rounds.mine: runs the mining method hybrid_mining, but the approved plan has knn_embedding"
    ]


# One of the approved methods, which another step picks while the plan runs
PICKS = ["knn_embedding", "hybrid_mining"]
PICKED = "${steps.route.outputs.status}"


def picking(*approved, enum=PICKS, **params):
    """A plan with these mining methods, and a mining card whose setting ``pick`` says which one runs."""
    task = CARDS["data-gear/mine"].body["task"]
    rule = {"type": "string", **({"enum": enum} if enum else {})}
    job = {**task["job"], "method": {"mining": "${with.pick}"}}
    own = {"params": {"pick": rule}, "task": {**task, "job": job}}
    chosen = methods(mining=[{"name": name, "params": params.get(name, {})} for name in approved])
    return cv_plan(chosen=chosen, offer=card("data-gear/mine", **own))


def picked(value=PICKED, **lines):
    """The loop whose mining step gets its method from ``value``."""
    document = loop()
    inner(document, "mine")["with"] = {"pick": value, **lines}
    return document


def test_a_step_can_run_each_method_that_the_plan_has():
    """Which one it runs is known only in its round."""
    step = inner(picking(*PICKS).compile(picked()).document, "mine")
    job, settings = step["task"]["job"], step["task"]["job"]["settings"]["mining"]
    assert step["check_with"]["pick"]["enum"] == PICKS
    assert settings.keys() == set(PICKS) and settings["knn_embedding"] != settings["hybrid_mining"]
    for name in PICKS:
        assert method_of(job, "mining", {"pick": name}) == (name, settings[name])


def test_a_step_cannot_run_a_method_that_the_plan_does_not_have():
    """The value that stands for it is refused in the round."""
    step = inner(picking("hybrid_mining").compile(picked()).document, "mine")
    assert step["check_with"]["pick"]["enum"] == ["hybrid_mining"]
    with pytest.raises(ValueError, match="has the mining method hybrid_mining, not knn_embedding"):
        method_of(step["task"]["job"], "mining", {"pick": "knn_embedding"})


def test_a_value_that_the_user_gave_for_one_of_the_methods_is_kept():
    plan = picking(*PICKS, knn_embedding={"top_k": 40})
    assert inner(plan.compile(picked()).document, "mine")["with"]["top_k"] == 40
    assert plan.problems(picked(top_k=10)) == [
        "rounds.mine: top_k is 10, but the approved plan says 40. Leave the line out"
    ]


def test_a_file_can_say_itself_which_of_the_methods_runs():
    step = inner(picking(*PICKS).compile(picked("hybrid_mining")).document, "mine")
    assert method_of(step["task"]["job"], "mining", step["with"])[0] == "hybrid_mining"
    assert picking("knn_embedding").problems(picked("hybrid_mining")) == [
        "rounds.mine: runs the mining method hybrid_mining, but the approved plan has knn_embedding"
    ]


def test_a_card_must_say_which_values_choose_the_method():
    assert picking(*PICKS, enum=None).problems(picked()) == [
        "rounds.mine: the card data-gear/mine must list the values of pick (enum:): they say"
        " which method runs"
    ]


def test_a_job_gets_the_other_values_that_its_work_decides_with():
    """The worker images decide nothing themselves, so nothing may be missing."""
    chosen = methods("astra_attribute", mining={"name": "hybrid_mining", "params": {}})
    plan, steps = cv_plan(chosen=chosen), compiled(loop(), chosen=chosen)
    values = {id: step["task"]["job"].get("values") for id, step in steps.items() if "job" in step["task"]}
    scoring = resolve(plan.complete_defaults, Uses(values=(SCORING,)))
    assert values["evaluate"] == values["baseline"] == values["best-on-benchmark"] == scoring
    # a mining Job analyzes the proxy set itself when it gets no analysis
    mining = resolve(plan.complete_defaults, Uses((Module.GAP_ANALYSIS,), (SCORING, EMBEDDING_SPACE)))
    assert values["mine"] == mining
    assert mining["options"]["methods"]["gap_analysis"]["name"] == "astra_attribute"
    for id in ("proxy", "disjoint", "train", "gap"):
        assert values[id] is None  # its own method is in the step's settings


# ---- the servers -------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "chosen, step, servers",
    [
        (methods(), "gap", []),
        (methods("astra_attribute"), "gap", [VISION]),
        (methods("astra_discover"), "gap", [VISION]),
        (methods("astra_attribute"), "mine", []),
        (methods(generates=True), "generate", [DRAWS, CHECKS, VISION]),
        (methods(generates=True), "gap", []),
    ],
    ids=["no-checks", "checks", "types", "mining", "generation", "analysis-beside-generation"],
)
def test_a_job_reaches_only_the_servers_that_its_method_calls(chosen, step, servers):
    document = workflow_file() if "synthetic" in chosen else loop()
    wanted = compiled(document, chosen=chosen)[step]["requirements"]
    assert wanted["network"] == (servers or "none") and wanted.get("secrets", []) == servers


def test_an_analysis_whose_checks_are_off_calls_no_server():
    chosen = methods("astra_attribute")
    chosen["gap_analysis"]["params"]["verify"] = False
    wanted = compiled(loop(), chosen=chosen)["gap"]["requirements"]
    assert wanted["network"] == "none" and wanted["secrets"] == []


def test_a_generation_without_its_servers_is_refused():
    chosen = methods(generates=True)
    del chosen["synthetic"]["params"]["generator"], chosen["synthetic"]["params"]["verifier"]
    assert cv_plan(chosen=chosen).problems(workflow_file()) == [
        "rounds.generate: the method zimage_t2i_v2 needs image_generator and image_checker, but this plan has"
        " no such server. Leave the step out"
    ]


def test_a_server_that_the_card_does_not_name_is_refused():
    wanted = {**CARDS["data-gear/analyze"].body["requirements"], "network": "none"}
    plan = cv_plan(chosen=methods("astra_attribute"), offer=card("data-gear/analyze", requirements=wanted))
    assert plan.problems(loop()) == [
        "rounds.gap: its method calls the vision_model, but the card data-gear/analyze does not list it"
    ]


def test_a_site_that_lost_a_server_cannot_run_the_step():
    left = {"servers": frozenset(SERVERS) - {VISION}}
    assert cv_plan(chosen=methods("astra_attribute"), offer=left).problems(loop()) == [
        "rounds.gap: this site has no server vision_model. Leave the step out"
    ]


# ---- lines that are only for some steps --------------------------------------------------------------------
@pytest.mark.parametrize("name", ["astra_attribute", "astra_discover"])
def test_only_an_analysis_in_a_round_gets_what_the_rounds_before_found(name):
    astra = methods(name)
    options = compiled(loop(), chosen=astra)["gap"]["task"]["job"]["request"]["options"]
    assert set(options) == {"round", "pool_used", "previous_ledger"}
    assert "options" not in compiled(loop())["gap"]["task"]["job"]["request"]  # this method remembers none
    once = compiled(workflow_file("gap-only"), chosen=astra, rounds=None)["gap"]
    assert "options" not in once["task"]["job"].get("request", {})


def test_the_rows_of_each_generation_have_names_of_their_own():
    steps = compiled(workflow_file(), chosen=methods(generates=True))
    assert steps["generate"]["task"]["job"]["request"]["namespace"] == "round-${loop.round}"
    document = workflow_file("mining-only")
    reads = {"routing": "${steps.route.outputs.to_generate}"}
    document["steps"].append({"id": "more_images", "uses": "data-gear/generate", "inputs": reads})
    document["deliver"]["made"] = "${steps.more_images.outputs.rows}"
    steps = compiled(document, chosen=methods(generates=True), rounds=None)
    # nothing trains on them, so the user may put them together with those of another plan
    assert steps["more_images"]["task"]["job"]["request"]["namespace"] == "more-images-7f3a91"
    document = loop()
    document["steps"] += [
        {"id": "groups", "uses": "data-gear/groups"},
        {
            "id": "more_images",
            "uses": "data-gear/generate",
            "inputs": {"routing": "${steps.groups.outputs.to_generate}"},
        },
    ]
    more = {"values": {"image_groups": ["shoe color=grey"]}, "chosen": methods(generates=True)}
    assert compiled(document, **more)["more_images"]["task"]["job"]["request"]["namespace"] == "more-images"


def test_only_the_scores_of_the_test_set_are_jobs_of_the_last_stage():
    steps = compiled(loop())
    stages = {id: step["task"].get("job", {}).get("stage") for id, step in steps.items()}
    last = {id for id, stage in stages.items() if stage is not None}
    assert last == {"best-on-benchmark", "start-on-benchmark"}
    assert stages["best-on-benchmark"] == Stage.FINAL_BENCHMARK.value


def test_the_router_knows_whether_the_file_generates():
    plan = cv_plan(chosen=methods(generates=True))
    groups = plan.complete_defaults["methods"]["synthetic"]["zimage_t2i_v2"]["groups"]
    kinds = list(plan.binding.spec.failure_kinds)
    route = compiled(workflow_file(), chosen=methods(generates=True))["route"]["with"]
    assert route == {"kinds": kinds, "generate": True, "groups": groups, "own_groups": []} and groups
    # a plan that could generate, and a file that does not
    route = compiled(loop(), chosen=methods(generates=True))["route"]["with"]
    assert route == {"kinds": kinds, "generate": False, "groups": [], "own_groups": []}


def test_a_plan_can_be_about_some_kinds_of_failure_only():
    narrows = {"kinds": ["retrieval.low_ap"], "only_kinds": ["retrieval.low_ap"]}
    route = compiled(loop(), narrows=narrows)["route"]["with"]
    assert route == {**narrows, "generate": False, "groups": [], "own_groups": []}


# ---- a third path for the failures: a step of the site -----------------------------------------------------
THIRD_PATH = Path(__file__).resolve().parents[3] / "examples" / "third-path"
EDIT, HATS = "image-edit", "accessory=black hat"  # a step that KHAI ships with as an example


def own_path(*ids, groups=(HATS,), setting="groups"):
    """The loop with a step of the site for each of ``ids``, which reads the failures for it, and the plan."""
    document, (own,) = loop(), SkillFolders(THIRD_PATH).cards().values()
    steps = next(step["loop"]["steps"] for step in document["steps"] if "loop" in step)
    collect = next(place for place, step in enumerate(steps) if step["id"] == "collect")
    reads = {
        "routing": "${steps.route.outputs.to_own}",
        "gaps": "${steps.gap.outputs.gaps}",
        "pool": "${steps.pool.outputs.dataset}",
    }
    steps[collect:collect] = [{"id": id, "uses": EDIT, "inputs": reads} for id in ids]
    inner(document, "collect")["inputs"]["own"] = f"${{steps.{ids[0]}.outputs.rows}}"
    params = {"count": own.params["count"], setting: {**own.params["groups"], "default": list(groups)}}
    offer = {
        "cards": {**CARDS, EDIT: replace(own, body={**own.body, "params": params})},
        "fingerprint": SkillFolders(SKILLS_ROOT, THIRD_PATH).fingerprint,
        "images": {**IMAGES, "image_edit": IMAGE},
    }
    return document, {"offer": offer, "skills": DEFT_SKILLS | {EDIT}}


def test_the_router_gets_the_groups_of_the_step_that_reads_its_third_output():
    document, plan = own_path("edit")
    route = compiled(document, **plan)["route"]["with"]
    assert route["own_groups"] == [HATS] and route["generate"] is False


def test_a_step_on_the_third_path_says_which_groups_it_is_for():
    needs = "so its card image-edit needs a setting groups with the names of the groups of failures"
    line = f"rounds.edit: reads to_own of route, {needs} that it is for"
    for changes in ({"setting": "names"}, {"groups": [1]}):
        document, plan = own_path("edit", **changes)
        assert cv_plan(**plan).problems(document) == [line]


def test_only_one_step_is_on_the_third_path():
    document, plan = own_path("edit", "draw")
    found = cv_plan(**plan).problems(document)
    line = "rounds.edit and rounds.draw: only one step can read to_own of route, because each failure goes to"
    assert f"{line} one step" in found


@pytest.mark.parametrize("id", ["mine", "generate"])
def test_mining_and_generation_do_not_read_the_third_output(id):
    document = changed(workflow_file(), id, routing="${steps.route.outputs.to_own}")
    found = cv_plan(chosen=methods(generates=True)).problems(document)
    assert found == [f"rounds.{id}: reads to_own of route. Use ${{steps.route.outputs.to_{id}}}"]


@pytest.mark.parametrize("id, wrong, right", [("mine", "generate", "mine"), ("generate", "mine", "generate")])
def test_a_step_reads_the_failures_that_were_sent_to_it(id, wrong, right):
    given = f"${{steps.route.outputs.to_{wrong}}}"
    found = cv_plan(chosen=methods(generates=True)).problems(changed(workflow_file(), id, routing=given))
    assert found == [f"rounds.{id}: reads to_{wrong} of route. Use ${{steps.route.outputs.to_{right}}}"]


# ---- settings that cannot change a result ------------------------------------------------------------------
def test_a_file_may_set_what_the_model_card_calls_a_runtime_setting():
    document = changed(loop(), "train", "with", runtime={"dataset.train.num_workers": 2})
    assert compiled(document)["train"]["runtime"] == {"dataset.train.num_workers": 2}
    found = cv_plan().problems(changed(loop(), "train", "with", runtime={"train.optim.lr": 0.1}))
    assert len(found) == 1 and found[0].startswith(
        "rounds.train: train.optim.lr can change the result, so it must be in the approved plan."
        " The runtime settings are dataset.train.num_workers"
    )


def test_a_runtime_setting_has_a_value_that_the_model_takes():
    document = changed(loop(), "train", "with", runtime={"dataset.train.num_workers": "many"})
    assert cv_plan().problems(document) == [
        f"rounds.train: Invalid {MODEL} configuration: dataset.train.num_workers: 'many' is not of type"
        " 'integer'"
    ]


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"dataset.train.batch_size": 16}, None),
        ({"train.optim.vision_lr": 0.0001, "train.num_epochs": 2}, None),
        ({"dataset.train.batch_size": "many"}, "dataset.train.batch_size: 'many' is not of type 'integer'"),
        (
            {"train.optim.lr": 0.0001},
            "train.optim: Additional properties are not allowed ('lr' was unexpected)",
        ),
        ({"train.num_gpus": 4}, "train.num_gpus: a step runs on all the GPUs that it gets"),
    ],
)
def test_training_settings_are_checked_with_the_model_before_the_user_is_asked(changes, problem):
    plan = cv_plan()
    settings = {"data-gear/train/train": {"hyperparameters": changes}}
    found = settings_problems(settings, plan.approved, plan.offer, plan.kit)
    assert (problem in found[0]) if problem else found == []


def test_a_step_without_a_model_has_no_runtime_settings():
    document = changed(loop(), "pool", "with", runtime={"dataset.train.num_workers": 2})
    text = "pool: data-gear/data/snapshot has no runtime settings. Leave the line out"
    assert cv_plan().problems(document) == [text]


# ---- what a file hands on ----------------------------------------------------------------------------------
def test_a_file_that_trains_hands_on_its_best_model():
    document = loop()
    del document["deliver"]["best"]
    assert cv_plan().problems(document) == [
        "deliver: a file that trains hands on its best model. Add this line:  best: ${vars.best}"
    ]
    document = workflow_file("train-only")
    del document["deliver"]["best"]
    plan = cv_plan(roles=("proxy", "training", "benchmark"), rounds=None)
    assert plan.problems(document) == [
        "deliver: a file that trains hands on its best model."
        " Add this line:  best: ${steps.keep.outputs.best}"
    ]


def test_the_best_model_comes_with_its_score():
    document = loop()
    document["deliver"]["best"] = "${vars.best.checkpoint}"
    assert cv_plan().problems(document) == [
        "deliver.best: takes khai.evaluation, but ${vars.best.checkpoint} is model-checkpoint"
    ]


def test_a_plan_whose_new_model_needs_no_score_hands_on_the_model_itself():
    """The user asked for a training and nothing else."""
    document = workflow_file("train-only", "evaluate", "keep")
    model = "${steps.train.outputs.checkpoint}"
    inner(document, "best-on-benchmark")["inputs"]["checkpoint"] = model
    del document["deliver"]["best"]
    shape = {"roles": ("proxy", "training", "benchmark"), "rounds": None}
    plan, unscored = cv_plan(**shape), cv_plan(**shape, narrows={"scores_model": False})
    missing = "deliver: a file that trains hands on its best model"
    assert plan.problems(document) == [missing]
    assert unscored.problems(document) == [f"{missing}. Add this line:  best: {model}"]

    document["deliver"]["best"] = model
    assert plan.problems(document) == [
        f"deliver.best: takes khai.evaluation, but {model} is model-checkpoint"
    ]
    assert unscored.compile(document).document["delivers"]["best"] == "model-checkpoint"
    inner(document, "best-on-benchmark")["inputs"]["checkpoint"] = "${plan.start_checkpoint}"
    assert unscored.problems(document) == [
        f"final: must score the model that is handed on as best. Its checkpoint is {model}"
    ]


def test_a_trained_model_that_was_only_scored_is_found():
    document = workflow_file("train-only", "keep")
    del document["deliver"]["best"]
    inner(document, "best-on-benchmark")["inputs"]["checkpoint"] = "${steps.train.outputs.checkpoint}"
    plan = cv_plan(roles=("proxy", "training", "benchmark"), rounds=None)
    assert plan.problems(document) == [
        "deliver: a file that trains hands on its best model."
        " Add this line:  best: ${steps.evaluate.outputs.evaluation}"
    ]


@pytest.mark.parametrize("left", [[], ["start-on-benchmark"]])
def test_the_test_set_scores_the_model_that_is_handed_on(left):
    document = loop()
    document["final"] = [step for step in document["final"] if step["id"] in left]
    assert cv_plan().problems(document) == [
        "final: must score the model that is handed on as best. Its checkpoint is ${vars.best.checkpoint}"
    ]


def test_the_score_of_another_model_is_not_enough():
    """The file hands on the new model without a look at the old one, and scores the better one."""
    document = workflow_file("train-only")
    document["deliver"]["best"] = "${steps.evaluate.outputs.evaluation}"
    plan = cv_plan(roles=("proxy", "training", "benchmark"), rounds=None)
    assert plan.problems(document) == [
        "final: must score the model that is handed on as best."
        " Its checkpoint is ${steps.train.outputs.checkpoint}"
    ]
    inner(document, "best-on-benchmark")["inputs"]["checkpoint"] = "${steps.train.outputs.checkpoint}"
    plan.compile(document)
    # the same model by another name
    same = "${steps.evaluate.outputs.evaluation.checkpoint}"
    inner(document, "best-on-benchmark")["inputs"]["checkpoint"] = same
    plan.compile(document)


@pytest.mark.parametrize("lines", [{}, {"rows": "${steps.mine.outputs.count}"}])
def test_rows_that_nothing_trains_on_are_handed_on(lines):
    document = workflow_file("mining-only")
    del document["deliver"]["rows"]
    document["deliver"].update(lines)
    assert cv_plan(rounds=None).problems(document) == [
        "deliver: mine picks rows and nothing trains on them, so hand them on."
        " Add this line:  rows: ${steps.mine.outputs.selection}"
    ]


def test_rows_that_a_later_gear_trains_on_are_handed_on():
    document = loop()
    plan = cv_plan(narrows={"read_later": {"rows"}})
    plan.compile(document)
    del document["deliver"]["rows"]
    cv_plan().compile(document)  # they are in the model already
    missing = (
        "deliver: a later gear of the plan trains on the rows of this one, so hand them on."
        " Add this line:  rows: ${vars.rows}"
    )
    assert plan.problems(document) == [missing]
    document["deliver"]["rows"] = "${steps.baseline.outputs.evaluation}"
    assert plan.problems(document) == [missing]


def test_a_loop_that_only_mines_hands_on_the_rows_of_all_rounds():
    plan = cv_plan(roles=NO_TEST_SET)
    document = workflow_file("data-gear", "generate", "review", "benchmark")
    drop(document, "train", "evaluate", "keep")
    del document["steps"][-1]["loop"]["vars"]["best"], document["deliver"]["best"]
    changed(document, "gap", evaluation="${steps.baseline.outputs.evaluation}")
    changed(document, "mine", best="${steps.baseline.outputs.evaluation}")
    plan.compile(document)
    del document["deliver"]["rows"]
    assert plan.problems(document) == [
        "deliver: rounds.mine picks rows and nothing trains on them, so hand them on"
    ]


# ---- a search for better training settings -----------------------------------------------------------------
BATCH, EPOCHS, SCHEDULER = "dataset.train.batch_size", "train.num_epochs", "train.optim.scheduler"
PROPOSED = "${steps.propose.outputs.hyperparameters}"


def searching(**training):
    """The plan of a search. ``training``: the settings that all of its trials share."""
    params = {SCHEDULER: {"type": "string", "choices": ["cosine", "constant"]}}
    space = {"params": params, "grid_points": 3, "sample_attempts": 20}
    search = {"method": "random", "seed": 0, "default_first": True, "space": space}
    return cv_plan(
        chosen={},
        gear="hpo",
        gears={"data": {"best": EVALUATION, "rows": ROWS}},
        rounds="trials",
        values={"trials": 4, "search": search, "patience": None},
        narrows={"training": {"data-gear/train/train": training}},
    )


def test_a_trial_gets_the_settings_that_all_trials_share_and_its_own_ones():
    """The proposed ones go to the program itself, which takes only what a search may change; the others are
    part of the model's settings. The rule that proposes them knows both, so it proposes nothing twice."""
    locked = searching(**{BATCH: 16}).compile(workflow_file("hpo-gear")).document
    train, propose = inner(locked, "train"), inner(locked, "propose")
    assert train["with"]["hyperparameters"] == PROPOSED
    assert train["task"]["job"]["config"]["dataset"]["train"]["batch_size"] == 16
    assert propose["task"]["request"]["config"] == train["task"]["job"]["config"]
    assert propose["task"]["request"]["model"] == MODEL
    scored = inner(locked, "evaluate")["task"]["job"]["config"]  # any other step has the model as it is
    assert scored["dataset"]["train"]["batch_size"] != 16


def test_a_search_whose_settings_reach_no_training_is_refused():
    document = workflow_file("hpo-gear")
    del inner(document, "train")["with"]
    assert searching().problems(document) == [
        "trials.propose: no training uses its settings. Add this line under with: of the training step: "
        f" hyperparameters: {PROPOSED}"
    ]


def test_a_new_setting_is_checked_together_with_the_ones_that_all_trials_share():
    """The user has agreed to the first one before, and is asked about the other one now."""
    asked = {"data-gear/train/train": {"hyperparameters": {EPOCHS: 2}}}
    fits, not_any_more = searching(**{BATCH: 16}), searching(**{BATCH: "many"})
    assert settings_problems(asked, fits.approved, fits.offer, fits.kit) == []
    [problem] = settings_problems(asked, not_any_more.approved, not_any_more.offer, not_any_more.kit)
    assert f"{BATCH}: 'many' is not of type 'integer'" in problem


def test_a_file_that_makes_nothing_hands_on_what_it_likes():
    for name in ("score-only", "gap-only"):
        plan = cv_plan(roles=("proxy",), rounds=None)
        assert METRIC in plan.binding.spec.metrics
        assert plan.compile(workflow_file(name)).workflow.deliver
