# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The files in the delivery folder of a plan (``khai.harness.cv.report.files``)."""

import pytest

from khai.harness.cv.objects import ObjectStore
from khai.harness.cv.report import files
from khai.harness.cv.report.files import DeliveryFiles


@pytest.fixture
def store(tmp_path):
    return ObjectStore(tmp_path / "objects")


@pytest.fixture
def delivery(tmp_path, store):
    return DeliveryFiles(tmp_path / "delivery", store)


def test_a_stored_file_is_copied_under_its_new_name(delivery, store, tmp_path):
    (tmp_path / "made.bin").write_bytes(b"weights")
    held = {**store.put_file(tmp_path / "made.bin", "model-checkpoint"), "name": "made.bin"}
    assert delivery.put(held, "results/best.model") == "results/best.model"
    assert (delivery.folder / "results/best.model").read_bytes() == b"weights"


def test_a_copy_that_is_not_the_same_file_is_not_delivered(delivery, store, tmp_path, monkeypatch):
    (tmp_path / "made.bin").write_bytes(b"weights")
    held = store.put_file(tmp_path / "made.bin", "model-checkpoint")
    monkeypatch.setattr(files, "file_sha256", lambda path: "0" * 64)
    with pytest.raises(OSError, match="is not the same file"):
        delivery.put(held, "best.model")
    assert list(delivery.folder.iterdir()) == []


@pytest.mark.parametrize(
    ("text", "found"),
    [(None, {}), ("{", {}), ("[1]", {}), ("null", {}), ('{"a": 1}', {"a": 1})],
)
def test_what_an_earlier_end_has_written(delivery, text, found):
    if text is not None:
        delivery.save("report.json", text)
    assert delivery.before("report.json") == found


def test_only_files_of_the_folder_are_removed(delivery, tmp_path):
    """The names come from a file that anybody can have changed."""
    elsewhere = tmp_path / "mine.txt"
    elsewhere.write_text("mine")
    for name in ("old.txt", "results/older.txt", "results/kept.txt"):
        delivery.save(name, name)
    (delivery.folder / "link.txt").symlink_to(elsewhere)
    delivery.remove(["old.txt", "results/older.txt", "gone.txt", "results", "../mine.txt", "link.txt"])
    delivery.remove([str(elsewhere)])
    assert elsewhere.read_text() == "mine"
    assert sorted(path.name for path in delivery.folder.rglob("*")) == ["kept.txt", "link.txt", "results"]
