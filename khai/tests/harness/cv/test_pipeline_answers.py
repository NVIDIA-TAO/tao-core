# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The answers of a user to the questions of a pipeline (``khai.harness.cv.pipelines.answers``)."""

import hashlib
import os
from pathlib import Path

import pytest
from pipeline_support import MASTER, WORDS, ask

from khai.harness.cv.pipelines.answers import as_stored, read_answers
from khai.harness.cv.pipelines.kit import plan_values

NO_STORE = "the steps see nothing else"


@pytest.fixture
def read(signs):
    """Reads the answers of a request: ``data`` are changes of those about the data, ``more`` other ones."""

    def make(data=None, **more):
        given = ask({**signs.signs, **(data or {})}, values=more)["values"]
        return answers_of(signs, given)

    return make


def answers_of(signs, given):
    """The answers in ``given`` to the questions of the pipeline."""
    pipeline = signs.pipeline
    return read_answers(pipeline.asks, given, signs.context.stores, name=pipeline.name)


def test_the_answers_are_completed_with_the_defaults_of_the_card(read, signs):
    answers = read()
    assert answers.issues == ()
    assert answers.values == {**{f"data.{name}": path for name, path in signs.signs.items()}, "epochs": 2}
    assert answers.filled == ("values.epochs = 2 (the default of sign-reader)",)


def test_the_answers_come_in_the_order_of_the_card(read, signs):
    """So the user reads them in the proposal and in the report as the developer has ordered the questions."""
    model = signs.models / "reader.signs"
    model.write_text('{"seen": 4}')
    answers = read({"check_list": signs.signs["truth"]}, epochs=7, start_model=str(model))
    assert [*answers.values] == [*signs.pipeline.asks]
    assert [*answers.files] == ["start_model", "data.train_list", "data.check_list", "data.truth"]


def test_a_value_of_the_user_is_never_replaced(read):
    answers = read(epochs=7)
    assert (answers.values["epochs"], answers.filled, answers.issues) == (7, (), ())


def test_a_file_is_pinned_by_what_is_in_it(read, signs):
    path = Path(signs.signs["truth"])
    files = read().files
    assert set(files) == {"data.train_list", "data.check_list", "data.truth"}  # not the folder
    assert files["data.truth"] == {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size,
    }
    # a program can tell from the name what a file is
    stored = as_stored(signs.pipeline.asks, files)["data.truth"]
    assert stored == {
        "uri": path.as_uri(),
        "sha256": files["data.truth"]["sha256"],
        "schema": "file",
        "name": "truth.jsonl",
    }


def test_a_file_url_names_the_same_file(read, signs):
    path = Path(signs.signs["truth"])
    files = read({"truth": path.as_uri()}).files
    assert files["data.truth"]["path"] == str(path)


def test_an_open_question_needs_no_answer(read, signs):
    model = signs.models / "reader.signs"
    model.write_text('{"seen": 4}')
    assert "start_model" not in read().values
    assert "start_model" not in read(start_model=None).values
    answers = read(start_model=str(model))
    assert (answers.issues, answers.files["start_model"]["path"]) == ((), str(model))


def test_the_steps_read_the_answers_in_the_groups_of_the_card(read, signs):
    model = signs.models / "reader.signs"
    model.write_text('{"seen": 4}')
    asks = signs.pipeline.asks
    answers = read({"signs": Path(signs.signs["signs"]).as_uri()}, start_model=str(model))
    files = as_stored(asks, answers.files)
    assert files["start_model"]["schema"] == "signs.model"
    values = plan_values(asks, answers.values, files)
    assert values["data"]["signs"] == signs.signs["signs"]  # its path, also when the user gave a URL
    assert values["data"]["truth"] == files["data.truth"]
    assert (values["start_model"], values["epochs"]) == (files["start_model"], 2)
    without = read()
    assert plan_values(asks, without.values, as_stored(asks, without.files))["start_model"] is None


def test_every_wrong_answer_is_told_at_once(read, signs):
    answers = read({"signs": None, "truth": "truth.jsonl"}, epochs=11, colour="red")
    assert answers.issues == (
        "values/colour: there is no such question. sign-reader asks for start_model, data.signs,"
        " data.train_list, data.check_list, data.truth and epochs",
        "values/data/signs: sign-reader needs the full path of a folder",
        "values/epochs: must be at most 10, not 11",
        "values/data/truth: must be the full path of a file on the gateway's machine, not truth.jsonl",
    )


def test_a_question_without_an_answer_says_what_it_is_for(signs):
    signs.rewrite(master=MASTER.replace("default: 2, ", "").replace("required: false, ", ""))
    answers = answers_of(signs, {"data": signs.signs})
    assert answers.issues == (
        "values/start_model: sign-reader needs the full path of a file (signs.model): the reader to go on"
        " from",
        "values/epochs: sign-reader needs an answer to this question (integer): how often the reader sees"
        " each sign",
    )


@pytest.mark.parametrize("given", ["/data/signs", ["/data/signs"], 3])
def test_a_group_of_questions_takes_a_mapping(signs, given):
    answers = answers_of(signs, {"data": given})
    [issue] = answers.issues
    assert issue.startswith(
        "values/data: must be a mapping with signs, train_list, check_list and truth in it, not "
    )


def test_an_unknown_name_in_a_group_is_told_with_its_group(read):
    [issue] = read({"labels": "/data/labels"}).issues
    assert issue.startswith("values/data/labels: there is no such question. sign-reader asks for ")


# ---- files and folders -------------------------------------------------------------------------------------
@pytest.mark.parametrize("value", ["signs", "", 5, ["/data"], {"path": "/data"}, "s3://bucket/signs"])
def test_a_folder_is_named_by_its_full_path(read, value):
    [issue] = read({"signs": value}).issues
    assert issue.startswith(
        "values/data/signs: must be the full path of a folder on the gateway's machine, not "
    )


def test_a_folder_has_to_be_there(read, signs):
    assert read({"signs": str(signs.data / "nowhere")}).issues == (
        f"values/data/signs: {signs.data}/nowhere does not exist on the gateway's machine",
    )
    assert read({"signs": signs.signs["truth"]}).issues == (
        f"values/data/signs: {signs.signs['truth']} is not a folder",
    )


def test_a_file_has_to_be_there_with_something_in_it(read, signs):
    empty = signs.data / "empty.jsonl"
    empty.write_text("")
    for path in (empty, signs.data / "nowhere.jsonl", signs.data / "signs"):
        assert read({"truth": str(path)}).issues == (
            f"values/data/truth: {path} is no file with something in it that the gateway can read",
        )


def test_the_steps_see_only_the_stores_of_the_site(read, signs):
    outside = signs.folder / "private"
    outside.mkdir()
    (outside / "worker-token").write_text("a key of the gateway")
    (outside / "more").mkdir()
    (outside / "more" / "sign.txt").write_text("stop")
    answers = read({"truth": str(outside / "worker-token"), "signs": str(outside / "more")})
    assert not {"data.truth", "data.signs"} & set(answers.files)
    folder, file = answers.issues
    assert folder.startswith(
        f"values/data/signs: {outside}/more is outside the site's data store {signs.data}"
    )
    assert file.startswith(f"values/data/truth: {outside}/worker-token is outside the site's data store")
    assert NO_STORE in folder and NO_STORE in file
    assert "mv " in folder  # how the files get into the store


def test_a_link_does_not_lead_out_of_the_stores(read, signs):
    outside = signs.folder / "worker-token"
    outside.write_text("a key of the gateway")
    link = signs.data / "truth-2.jsonl"
    link.symlink_to(outside)
    [issue] = read({"truth": str(link)}).issues
    assert issue.startswith(f"values/data/truth: {link} is outside the site's data store")


def test_a_link_inside_the_stores_is_followed(read, signs):
    link = signs.data / "truth-2.jsonl"
    link.symlink_to("truth.jsonl")
    assert read({"truth": str(link)}).issues == ()


def test_a_folder_cannot_have_links_that_the_containers_do_not_see(read, signs):
    folder = Path(signs.signs["signs"])
    os.symlink(folder / f"{WORDS[0]}.txt", folder / "again.txt")
    [issue] = read().issues
    assert issue.startswith(f"values/data/signs: {folder} links by absolute path (")
    assert "make these links relative ones" in issue
    for number in range(3):
        os.symlink(folder / f"{WORDS[0]}.txt", folder / f"more-{number}.txt")
    [issue] = read().issues
    assert issue.count(".txt") == 3  # a few examples are enough


def test_a_model_can_come_from_the_store_of_the_models(read, signs):
    model = signs.models / "sub" / "reader.signs"
    model.parent.mkdir()
    model.write_text('{"seen": 4}')
    assert read(start_model=str(model)).issues == ()
