# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Container steps on real workers: what their programs get, what comes back, and what happens when a worker,
a program or the gateway stops in the middle. Only Docker and the object storage are replaced
(``container_support``)."""

import pytest
from container_support import IMAGE, REPORT, THIS_MACHINE, Machine, all_ways, program
from workflow_support import RTX, lock, step

from khai.core.contracts.jobs import ResourceRequirements
from khai.core.workflow.names import RunState
from khai.harness.workflow.services import Service, Services

ROWS = {
    "rows": {"format": "rows.v1", "path": "rows.jsonl"},
    "count": {"type": "integer", "path": "count.json"},
}
WRITE_ROWS = """
out, count = sys.argv[1], int(sys.argv[2])
open(out + "/rows.jsonl", "w").write("".join(json.dumps({"id": n}) + "\\n" for n in range(count)))
json.dump(count, open(out + "/count.json", "w"))
"""
READ_ROWS = """
out, rows, least = sys.argv[1:]
ids = [json.loads(line)["id"] for line in open(rows)]
json.dump({"ids": ids, "least": least, "name": os.path.basename(rows)}, open(out + "/report.json", "w"))
"""


def saved_files(folder):
    """Each file below ``folder`` with its content. SQLite removes a database's ``-wal`` file once its content
    is in the database, at any moment, so that file is read before the database and may be gone."""
    for path in sorted(folder.rglob("*"), reverse=True):
        if path.is_file():
            try:
                yield path, path.read_bytes()
            except FileNotFoundError:
                assert path.name.endswith(("-wal", "-shm")), path


@all_ways
def test_a_program_gets_its_inputs_and_its_outputs_are_saved(bench, storage):
    site = bench(Machine("w1", RTX, shared=not storage), storage=storage)
    make = program(
        "make", WRITE_ROWS, "${step.outputs}", "${with.count}", settings={"count": 3}, outputs=ROWS
    )
    read = program(
        "read",
        READ_ROWS,
        "${step.outputs}",
        "${inputs.rows}",
        "at least ${inputs.count}",
        needs=["make"],
        inputs={"rows": "${steps.make.outputs.rows}", "count": "${steps.make.outputs.count}"},
        outputs=REPORT,
    )
    run = site.run(lock(make, read, deliver={"report": "${steps.read.outputs.report}"}))
    assert run.state is RunState.ENDED, [site.error("make"), site.error("read")]
    assert run.delivered["report"] == {"ids": [0, 1, 2], "least": "at least 3", "name": "rows.jsonl"}
    rows = site.outputs("make")["rows"]
    assert site.objects.path({name: rows[name] for name in ("uri", "sha256", "schema")}).read_text() == (
        '{"id": 0}\n{"id": 1}\n{"id": 2}\n'
    )
    assert site.docker().open_containers() == []


# ---- what a program gets -----------------------------------------------------------------------------------
@all_ways
def test_a_container_has_only_what_its_card_asks_for(bench, storage):
    site = bench(
        Machine("w1", RTX, RTX, shared=not storage),
        storage=storage,
        site={"user": "1000:1000", "shm": "8g"},
    )
    show = """
names = ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES")
json.dump({name: os.environ.get(name) for name in names}, open(sys.argv[1] + "/report.json", "w"))
"""
    asked = {"gpu": 1, "gpu_devices": [1], "shm": "16g", "memory": "64g", "cpus": 2.5}
    train = program("train", show, "${step.outputs}", gpu=1, requirements=asked)
    check = program("check", show, "${step.outputs}")
    site.run(
        lock(train, check, deliver={name: f"${{steps.{name}.outputs.report}}" for name in ("train", "check")})
    )
    # a program with GPUs counts them from 0, and one without sees none
    assert site.store.run("run-1").delivered == {
        "train": {"CUDA_VISIBLE_DEVICES": "0", "NVIDIA_VISIBLE_DEVICES": None},
        "check": {"CUDA_VISIBLE_DEVICES": None, "NVIDIA_VISIBLE_DEVICES": "void"},
    }
    (with_gpu,), (without,) = (
        [profile for profile in site.docker().profiles.values() if bool(profile.resources.gpu_devices) is gpu]
        for gpu in (True, False)
    )
    assert with_gpu.resources == ResourceRequirements(
        cpu_millis=2500, memory_bytes=64 << 30, gpu_devices=("1",)
    )
    assert without.resources == ResourceRequirements()
    few_rights = {
        "init": True,
        "cap_drop": ("ALL",),
        "cap_add": ("CHOWN", "DAC_OVERRIDE", "FOWNER", "FSETID", "KILL", "SETGID", "SETUID"),
        "security_opt": ("no-new-privileges:true",),
        "pids_limit": 16384,
        "user": "1000:1000",
        "network_mode": "none",
    }
    assert with_gpu.docker_options == {**few_rights, "shm_size": "16g"}
    assert without.docker_options == {**few_rights, "shm_size": "8g"}
    for profile in (with_gpu, without):
        writable = [mount.target for mount in profile.mounts if not mount.read_only]
        (own,) = writable
        assert own.startswith("/khai/jobs/run-1.")
        others = {mount.target for mount in profile.mounts} - {own, f"{own}/inputs"}
        assert others == (set() if storage else {"/khai/models"})


@pytest.mark.parametrize(
    "of_the_site, given", [("8g", "16g"), ("32768M", "32768M"), ("34359738368", "34359738368")]
)
def test_shared_memory_is_what_the_card_asks_for_or_more_when_the_site_gives_more(bench, of_the_site, given):
    site = bench(site={"shm": of_the_site})
    write = 'json.dump({}, open(sys.argv[1] + "/report.json", "w"))'
    site.run(lock(program("train", write, "${step.outputs}", requirements={"shm": "16g"})))
    (container,) = site.docker().profiles.values()
    assert container.docker_options["shm_size"] == given


@all_ways
def test_a_folder_of_the_user_is_read_where_it_is(bench, storage):
    site = bench(Machine("w1", RTX, shared=not storage), storage=storage)
    images, scene = site.data / "images", site.data / "sets" / "proxy"
    images.mkdir()
    scene.mkdir(parents=True)
    (images / "a.png").write_bytes(b"a")
    (images / "secret.png").write_bytes(b"another set's image")
    (scene / "rows.jsonl").write_text('{"image": "a.png"}\n')
    (scene / "a.png").symlink_to("../../images/a.png")  # sets often share their images this way
    count = program(
        "count",
        """
out, folder = sys.argv[1:]
report = {"files": sorted(os.listdir(folder)), "image": open(folder + "/a.png").read()}
json.dump(report, open(out + "/report.json", "w"))
""",
        "${step.outputs}",
        "${inputs.data}",
        inputs={"data": str(scene)},
        folders=["data"],
        outputs=REPORT,
    )
    run = site.run(lock(count, deliver={"report": "${steps.count.outputs.report}"}))
    assert run.state is RunState.ENDED, site.error("count")
    assert run.delivered["report"] == {"files": ["a.png", "rows.jsonl"], "image": "a"}
    argument = site.docker().started()[-1][-1]
    assert argument == "/khai/data/sets/proxy"


def test_a_folder_outside_the_sites_folders_is_refused(bench, tmp_path):
    site = bench()
    count = program("count", "", "${inputs.data}", inputs={"data": "/etc"}, folders=["data"], outputs=REPORT)
    run = site.run(lock(count, deliver={"report": "${steps.count.outputs.report}"}))
    assert run.state is RunState.ATTENTION
    assert site.error("count")["cause"] == "bad_request"
    assert "/etc is outside the folders that this site's steps may read" in site.error("count")["message"]
    assert site.docker().profiles == {}


@all_ways
def test_a_skill_brings_its_own_scripts(bench, storage):
    site = bench(Machine("w1", RTX, shared=not storage), storage=storage)
    scripts = site.skills / "label-check" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "helper.py").write_text("LEAST = 0.25\n")
    (scripts / "check.py").write_text(
        "import json, sys\nfrom helper import LEAST\n"
        "json.dump(LEAST, open(sys.argv[1] + '/report.json', 'w'))\n"
    )
    skill = {"version": "1.0.0", "fingerprint": site.steps.tasks["command"].skills.fingerprint("label-check")}
    check = step(
        "check",
        uses="label-check",
        skill=skill,
        task={"image": IMAGE, "command": ["python", "${skill.dir}/scripts/check.py", "${step.outputs}"]},
        outputs=REPORT,
    )
    document = lock(check, deliver={"report": "${steps.check.outputs.report}"})
    assert site.run(document).delivered["report"] == 0.25

    (scripts / "helper.py").write_text("LEAST = 0.5\n")
    document["steps"][0]["with"] = {"again": True}
    run = site.run(document, run_id="run-2", number=2)
    assert run.state is RunState.ATTENTION
    error = site.store.tries("run-2")[0].error
    assert error["cause"] == "bad_request" and "label-check are not the ones" in error["message"]


@all_ways
def test_a_program_finds_the_files_that_its_inputs_name(bench, storage):
    site = bench(Machine("w1", RTX, shared=not storage), storage=storage)
    site.objects.CONTAINERS = frozenset({"set.v1"})
    image = site.objects.put_json("an image", "image")
    dataset = {**site.objects.put_json({"files": {"a.png": image}}, "set.v1"), "role": "proxy"}
    model = site.objects.put_json("a model", "model")
    look = program(
        "look",
        """
out, files, dataset, best = sys.argv[1:]
names = json.load(open(dataset))["files"]
best = json.load(open(best))
model = here(best["model"]["uri"].removeprefix("file://"))
json.dump(
    {
        "image": json.load(open(files + "/" + names["a.png"]["sha256"])),
        "model": json.load(open(model)),
        "score": best["score"],
        "fields": sorted(best["model"]),
    },
    open(out + "/report.json", "w"),
)
""",
        "${step.outputs}",
        "${step.inputs}",
        "${inputs.dataset}",
        "${inputs.best}",
        inputs={"dataset": dataset, "best": {"model": {**model, "name": "model.pth"}, "score": 0.5}},
        outputs=REPORT,
    )
    run = site.run(lock(look, deliver={"report": "${steps.look.outputs.report}"}))
    assert run.state is RunState.ENDED, site.error("look")
    assert run.delivered["report"] == {
        "image": "an image",
        "model": "a model",
        "score": 0.5,
        "fields": ["schema", "sha256", "uri"],
    }


def test_an_empty_argument_is_left_out_but_text_around_it_is_a_mistake(bench):
    site = bench()
    show = "json.dump(sys.argv[2:], open(sys.argv[1] + '/report.json', 'w'))"
    given = {"inputs": {"rows": None, "all": True}, "settings": {"top": 5, "ratio": 0.25}}
    good = program(
        "good", show, "${step.outputs}", "${inputs.rows}", "${inputs.all}", "--top=${with.top}",
        "${with.ratio}", outputs=REPORT, **given,
    )  # fmt: skip
    run = site.run(lock(good, deliver={"report": "${steps.good.outputs.report}"}))
    assert run.delivered["report"] == ["true", "--top=5", "0.25"]
    bad = program("bad", show, "${step.outputs}", "--rows=${inputs.rows}", outputs=REPORT, **given)
    site.run(lock(bad, deliver={"report": "${steps.bad.outputs.report}"}), run_id="run-2", number=2)
    error = site.store.tries("run-2")[0].error
    assert error["cause"] == "bad_request"
    assert error["message"] == "${inputs.rows} is empty, but --rows=${inputs.rows} needs it"


def test_the_compile_step_can_leave_numbers_of_the_plan_in_a_command(bench):
    """``${plan.epochs}`` is filled in before the run, so the command holds the number itself."""
    site = bench()
    show = """
found = [*sys.argv[2:], os.environ["EPOCHS"], os.environ["FAST"], os.environ.get("NONE")]
json.dump(found, open(sys.argv[1] + "/report.json", "w"))
"""
    env = {"EPOCHS": 5, "FAST": True, "NONE": None}
    train = program("train", show, "${step.outputs}", 5, 0.25, False, None, "all", env=env, outputs=REPORT)
    run = site.run(lock(train, deliver={"report": "${steps.train.outputs.report}"}))
    assert run.state is RunState.ENDED, site.error("train")
    assert run.delivered["report"] == ["5", "0.25", "false", "all", "5", "true", None]


def test_a_program_learns_where_its_servers_are_and_gets_only_its_own_key(bench, monkeypatch):
    monkeypatch.setenv("VISION_KEY", "the-vision-key")
    monkeypatch.setenv("PAINT_KEY", "the-paint-key")
    services = Services(
        {
            "vision_model": Service("http://localhost:8000/v1", "a-vlm", "VISION_KEY"),
            "image_generator": Service("https://paint.example/v1", key="PAINT_KEY"),
        },
        THIS_MACHINE,
    )
    site = bench(services=services, keys=("VISION_KEY", "PAINT_KEY"))
    ask = program(
        "ask",
        """
key = os.environ[os.environ["VISION_MODEL_KEY_ENV"]]
report = {name: os.environ[name] for name in os.environ if name.startswith(("VISION_MODEL", "IMAGE_GEN"))}
report |= {"key": key[::-1], "other key": "PAINT_KEY" in os.environ, "mode": os.environ["MODE"]}
json.dump(report, open(sys.argv[1] + "/report.json", "w"))
print("the key is", key)
""",
        "${step.outputs}",
        env={"MODE": "round ${with.mode}"},
        settings={"mode": 3},
        requirements={"network": ["vision_model", "image_generator"], "secrets": ["vision_model"]},
        outputs=REPORT,
    )
    run = site.run(lock(ask, deliver={"report": "${steps.ask.outputs.report}"}))
    assert run.state is RunState.ENDED, site.error("ask")
    assert run.delivered["report"] == {
        "VISION_MODEL_URL": "http://host.docker.internal:8000/v1",
        "VISION_MODEL_MODEL": "a-vlm",
        "VISION_MODEL_KEY_ENV": "VISION_KEY",
        "IMAGE_GENERATOR_URL": "https://paint.example/v1",
        "key": "the-vision-key"[::-1],
        "other key": False,
        "mode": "round 3",
    }
    (profile,) = site.docker().profiles.values()
    assert "network_mode" not in profile.docker_options
    assert (site.step_folder("ask") / "log.txt").read_text() == "the key is [masked]\n"
    assert [path for path, content in saved_files(site.folder) if b"the-vision-key" in content] == []


def test_a_server_that_the_site_or_the_worker_does_not_reach_stops_the_step(bench):
    services = Services({"vision_model": Service("http://localhost:8000/v1")}, THIS_MACHINE)
    site = bench(Machine("w1", RTX, here=False), services=services)
    for number, (name, cause, words) in enumerate(
        [
            (
                "vision_model",
                "worker_not_ready",
                "a server on the gateway's own machine, which the worker w1",
            ),
            ("image_checker", "bad_request", "This site has no server named image_checker"),
        ],
        1,
    ):
        ask = program(
            "ask", "", requirements={"network": [name]}, settings={"number": number}, outputs=REPORT
        )
        site.run(lock(ask), run_id=f"run-{number}", number=number)
        error = site.store.tries(f"run-{number}")[0].error
        assert error["cause"] == cause and words in error["message"]


# ---- what a program gives ----------------------------------------------------------------------------------
@all_ways
def test_a_json_output_names_the_files_that_belong_to_it(bench, storage):
    formats = {"selection": lambda value: None}
    site = bench(Machine("w1", RTX, shared=not storage), storage=storage, formats=formats)
    pool = site.objects.put_json(["a", "b"], "pool.v1")
    pick = program(
        "pick",
        """
out, pool = sys.argv[1:]
given = json.load(open(pool))
os.makedirs(out + "/files")
open(out + "/files/rows.jsonl", "w").write("{}")
rows = {"path": "files/rows.jsonl", "schema": "rows.v1"}
json.dump({"pool": given["pool"], "rows": [rows], "count": 1}, open(out + "/selection.json", "w"))
""",
        "${step.outputs}",
        "${inputs.pool}",
        inputs={"pool": {"pool": pool}},
        outputs={"selection": {"format": "selection", "path": "selection.json"}},
    )
    run = site.run(lock(pick, deliver={"selection": "${steps.pick.outputs.selection}"}))
    assert run.state is RunState.ENDED, site.error("pick")
    selection = run.delivered["selection"]
    assert selection["pool"] == pool and selection["count"] == 1
    assert selection["rows"][0]["schema"] == "rows.v1"
    assert site.objects.path(selection["rows"][0]).read_text() == "{}"


@pytest.mark.parametrize(
    "code, words",
    [
        ("pass", "it did not write report.json (its output report)"),
        ("open(sys.argv[1] + '/report.json', 'w').write('{')", "The output report is wrong: report.json:"),
        ("json.dump(float('nan'), open(sys.argv[1] + '/report.json', 'w'))", "not finite"),
        ("os.symlink('/etc/hostname', sys.argv[1] + '/report.json')", "report.json leads out of the outputs"),
        (
            "json.dump({'path': '../../x', 'schema': 's'}, open(sys.argv[1] + '/report.json', 'w'))",
            "../../x leads out of the outputs folder",
        ),
        (
            "json.dump({'path': 'x', 'schema': 's'}, open(sys.argv[1] + '/report.json', 'w'))",
            "it names the file x, which was not written",
        ),
        (
            "json.dump({'uri': '', 'sha256': 'ab', 'schema': 's'}, open(sys.argv[1] + '/report.json', 'w'))",
            "it names the file ab, which KHAI does not have",
        ),
    ],
)
def test_a_wrong_output_says_what_is_wrong(bench, code, words):
    site = bench()
    run = site.run(lock(program("write", code, "${step.outputs}", outputs=REPORT)))
    assert run.state is RunState.ATTENTION
    error = site.error("write")
    assert error["cause"] == "bad_output" and words in error["message"], error
    assert site.docker().open_containers() == []


def test_a_value_that_is_not_of_its_format_is_refused(bench):
    def check(value):
        if "count" not in value:
            raise ValueError("a selection has a count")

    site = bench(formats={"selection": check})
    write = program(
        "write",
        "json.dump({}, open(sys.argv[1] + '/s.json', 'w'))",
        "${step.outputs}",
        outputs={"selection": {"format": "selection", "path": "s.json"}},
    )
    site.run(lock(write))
    assert site.error("write")["message"] == "The output selection is wrong: s.json: a selection has a count"
