# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The models store (``model_sources/store.py``): releases downloaded once, resumable, checked and locked."""

import json
import threading

import pytest

from khai.core.errors import KhaiError, ValidationError
from khai.integrations.model_sources.base import Release, ReleaseFile
from khai.integrations.model_sources.store import RELEASE_FILE, ModelFiles, release_path

URI = "hf://google/siglip@main"
COMMIT = "c0ffee"


class FakeSource:
    """A ``ModelSource`` over in-memory files; ``fail_after`` stops the download after that many files."""

    def __init__(self, files, *, sizes=None, fail_after=None):
        self.files, self.sizes, self.fail_after = files, sizes or {}, fail_after
        self.fetched, self.resolved, self.gate = [], 0, None  # gate: a threading.Event a fetch waits on

    def resolve(self, uri):
        self.resolved += 1
        return Release(
            uri,
            COMMIT,
            tuple(ReleaseFile(name, self.sizes.get(name, len(data))) for name, data in self.files.items()),
        )

    def fetch(self, release, file, destination, progress):
        if self.gate is not None:
            self.gate.wait(5)
        if self.fail_after is not None and len(self.fetched) >= self.fail_after:
            raise KhaiError("source_unavailable", "connection lost")
        self.fetched.append(file.path)
        data = self.files[file.path]
        destination.write_bytes(data)
        progress(len(data))


def no_progress(uri, done, total):
    pass


def ensure(root, source, progress=no_progress):
    return ModelFiles(root, {"hf": source}).ensure(URI, progress)


def test_a_release_is_downloaded_once_into_its_pinned_folder(tmp_path):
    source = FakeSource({"config.json": b"{}", "weights/model.bin": b"x" * 10})
    seen = []
    release = ensure(tmp_path, source, lambda uri, done, total: seen.append((done, total)))

    assert release.folder == tmp_path / "hf" / "google" / "siglip" / COMMIT
    assert (release.folder / "weights" / "model.bin").read_bytes() == b"x" * 10
    manifest = json.loads((release.folder / RELEASE_FILE).read_text())
    assert (manifest["uri"], manifest["pinned"]) == (URI, COMMIT)
    assert [entry["path"] for entry in manifest["files"]] == ["config.json", "weights/model.bin"]
    assert seen[-1] == (12, 12)
    assert ensure(tmp_path, source).folder == release.folder
    assert source.fetched == ["config.json", "weights/model.bin"]


def test_a_stopped_download_resumes_with_the_files_it_has(tmp_path):
    files = {"a.bin": b"a" * 4, "b.bin": b"b" * 4}
    with pytest.raises(KhaiError):
        ensure(tmp_path, FakeSource(files, fail_after=1))
    assert not (tmp_path / release_path(URI, COMMIT)).exists()

    ensure(tmp_path, source := FakeSource(files))
    assert source.fetched == ["b.bin"]


def test_a_file_whose_size_differs_from_the_listing_is_refused(tmp_path):
    with pytest.raises(KhaiError) as raised:
        ensure(tmp_path, FakeSource({"model.bin": b"short"}, sizes={"model.bin": 99}))
    assert raised.value.code == "checksum_mismatch"


def test_a_changed_copy_in_the_store_is_reported(tmp_path):
    (ensure(tmp_path, FakeSource({"m.bin": b"1234"})).folder / "m.bin").write_bytes(b"12")
    with pytest.raises(KhaiError) as raised:
        ensure(tmp_path, FakeSource({"m.bin": b"1234"}))
    assert raised.value.code == "checksum_mismatch"


def test_a_scheme_without_a_provider_is_refused(tmp_path):
    with pytest.raises(ValidationError) as raised:
        ModelFiles(tmp_path, {}).ensure("ngc://nvidia/tao/m:1", no_progress)
    assert raised.value.code == "model_source_missing"


def test_two_callers_share_one_download(tmp_path):
    source = FakeSource({"m.bin": b"weights"})
    source.gate = threading.Event()
    results = []
    threads = [threading.Thread(target=lambda: results.append(ensure(tmp_path, source).folder)) for _ in "ab"]
    for thread in threads:
        thread.start()
    source.gate.set()
    for thread in threads:
        thread.join(10)
    assert len(results) == 2 and results[0] == results[1]
    assert source.fetched == ["m.bin"]


def test_a_cancel_raised_by_the_progress_stops_the_download(tmp_path):
    cancelled = type("Cancelled", (Exception,), {})

    def cancel(uri, done, total):
        raise cancelled

    with pytest.raises(cancelled):
        ensure(tmp_path, FakeSource({"m.bin": b"x"}), cancel)
    assert not (tmp_path / release_path(URI, COMMIT)).exists()


def test_the_checkpoint_file_of_a_release(tmp_path):
    release = ensure(tmp_path, FakeSource({"a": b"1", "b": b"2"}))
    assert release.file("b") == release.folder / "b"
    with pytest.raises(ValidationError):
        release.file(None)
    with pytest.raises(ValidationError):
        release.file("missing")


def test_without_a_named_file_the_checkpoint_is_the_only_pth_file(tmp_path):
    files = {"experiment.yaml": b"spec", "siglip_v2.pth": b"w", "labels/classes.txt": b"c"}
    release = ensure(tmp_path / "beside_its_spec", FakeSource(files))
    assert release.file(None) == release.folder / "siglip_v2.pth"
    single = ensure(tmp_path / "single", FakeSource({"model.safetensors": b"w"}))
    assert single.file(None) == single.folder / "model.safetensors"  # an only file, whatever its name


def test_several_pth_files_need_the_catalog_to_name_the_checkpoint(tmp_path):
    release = ensure(
        tmp_path, FakeSource({"best.pth": b"1", "last.pth": b"2", "experiment.yaml": b"3"})
    )
    with pytest.raises(ValidationError) as raised:
        release.file(None)
    assert raised.value.code == "model_source_missing"
    assert "holds 3 files, 2 of them .pth" in raised.value.message
    # The error carries the evidence a diagnosis shows: the release's files and what fixes it.
    details = raised.value.info.details
    assert sorted(details["files"]) == ["best.pth", "experiment.yaml", "last.pth"]
    assert details["file_count"] == 3
    assert "sources.checkpoint.file" in details["remediation"]
    assert release.file("best.pth") == release.folder / "best.pth"
    with pytest.raises(ValidationError) as missing:
        release.file("final.pth")
    assert missing.value.info.details["file_count"] == 3


def test_a_held_release_is_found_without_asking_its_source(tmp_path):
    stored = ensure(tmp_path, FakeSource({"model.pth": b"w"}))

    class Unreachable:
        def resolve(self, uri):
            raise AssertionError("held must not ask the source")

    store = ModelFiles(tmp_path, {"hf": Unreachable()})
    held = store.held(URI)
    assert (held.pinned, held.folder, held.files) == (COMMIT, stored.folder, stored.files)
    assert store.held("hf://google/other@main") is None  # never downloaded


def test_release_folders_follow_the_source_names():
    for uri, pinned, folder in [
        ("ngc://nvidia/tao/siglip2_pas:v2.0", "v2.0", "ngc/nvidia/tao/siglip2_pas/v2.0"),
        ("ngc://nvidia/model:1", "1", "ngc/nvidia/model/1"),
        ("hf://google/siglip@main", "abc", "hf/google/siglip/abc"),
    ]:
        assert release_path(uri, pinned).as_posix() == folder


def test_a_release_in_the_store_is_used_without_asking_the_source(tmp_path):
    first = ensure(tmp_path, FakeSource({"m.bin": b"1"}))

    class Offline(FakeSource):
        def resolve(self, uri):
            raise KhaiError("source_unavailable", "offline")

    again = ensure(tmp_path, Offline({}))
    assert (again.folder, again.pinned) == (first.folder, COMMIT)
