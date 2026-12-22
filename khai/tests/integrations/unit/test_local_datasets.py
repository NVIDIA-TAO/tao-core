# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publication is private until the entire dataset can be installed without replacing a target."""

import os
import sys
import threading

import pytest

from khai.core.errors import ConflictError, KhaiError, ProviderError, ValidationError
from khai.integrations.storage.local_datasets import DirectoryRef, directory, publish_dataset

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="needs Linux renameat2 and O_PATH")


@pytest.fixture
def folders(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    target.mkdir()
    (source / "name/train").mkdir(parents=True)
    (source / "name/train/rows").write_text("one\ntwo\n")
    with directory(target) as fd:
        return source, target, DirectoryRef.of(target, fd)


def test_a_completed_copy_is_independent_and_never_replaces_an_existing_directory(folders):
    source, target, ref = folders
    cancelled = threading.Event()
    (target / "name").mkdir()
    with pytest.raises(ConflictError):
        publish_dataset(source, ref, "name", cancelled)
    assert not list((target / "name").iterdir())
    (target / "name").rename(target / "empty")
    result = publish_dataset(source, ref, "name", cancelled)
    assert result == target / "name"
    (source / "name/train/rows").write_text("edited")
    assert (result / "train/rows").read_text() == "one\ntwo\n"


@pytest.mark.parametrize("failure", ["symlink", "hardlink", "fifo", "size", "entries", "cancel"])
def test_unsafe_inputs_cancellation_and_bounds_leave_no_partial_directory(folders, failure):
    source, target, ref = folders
    extra = source / "name/train/bad"
    cancelled = threading.Event()
    limits = {}
    if failure == "symlink":
        extra.symlink_to(target)
    elif failure == "hardlink":
        os.link(source / "name/train/rows", extra)
    elif failure == "fifo":
        os.mkfifo(extra)
    elif failure == "size":
        limits["max_bytes"] = 1
    elif failure == "entries":
        limits["max_entries"] = 1
    else:
        cancelled.set()
    with pytest.raises(KhaiError) as caught:
        publish_dataset(source, ref, "name", cancelled, **limits)
    assert caught.value.code in {"invalid_storage_path", "storage_limit_exceeded", "storage_cancelled"}
    assert not list(target.iterdir())


def test_a_replaced_store_and_a_redirected_staging_folder_are_rejected(folders):
    source, target, ref = folders
    (source / "name").rename(source / "old")
    (source / "name").symlink_to(source / "old")
    with pytest.raises(ProviderError):
        publish_dataset(source, ref, "name", threading.Event())
    target.rename(source / "previous")
    target.mkdir()
    with pytest.raises(ValidationError, match="changed"):
        publish_dataset(source, ref, "old", threading.Event())
    assert not list(target.iterdir())
