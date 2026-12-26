# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rules for the files of a container step: names, paths, links, archives and what is remembered."""

import io
import json
import subprocess
import tarfile
from pathlib import Path, PurePosixPath

import pytest

from khai.harness.workflow import files as step_files
from khai.harness.workflow.files import (
    PACK_SCRIPT,
    FileRecord,
    ObjectStorage,
    SharedFolders,
    SiteFolder,
    StepFiles,
    output_file,
    unpack,
)
from khai.harness.workflow.steps import StepFailed


@pytest.fixture
def data(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    return folder


@pytest.fixture
def files(data, tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    folders = (
        SiteFolder(data, PurePosixPath("/khai/data")),
        SiteFolder(models, PurePosixPath("/khai/models"), whole=True),
    )
    return StepFiles("run-1.train.r0.t1", PurePosixPath("/khai/jobs"), folders)


def mounts(files, tmp_path):
    """What a container gets beside its own folder: path in the container -> path here."""
    given = SharedFolders(tmp_path / "jobs").mounts(files)["mounts"]
    own = str(files.folder)
    return {mount.target: Path(mount.source) for mount in given if not mount.target.startswith(own)}


@pytest.mark.parametrize("name", ["", "/etc/passwd", "../other", "a/../../b"])
def test_an_input_stays_in_the_inputs_folder(files, tmp_path, name):
    with pytest.raises(ValueError, match="inside the inputs folder"):
        files.add(name, tmp_path / "file")


@pytest.mark.parametrize("name", ["inputs", "outputs", "archive", "files.json", "a/b.json", ".."])
def test_a_document_has_a_name_of_its_own(files, name):
    with pytest.raises(ValueError, match="Not a file name"):
        files.document(name, {})


def test_paths_of_the_site_become_paths_in_the_container(files, data):
    (data / "proxy").mkdir()
    (data.parent / "file").write_text("not for steps")
    reference = {"uri": f"file://{data}/x", "sha256": "ab", "schema": "s"}
    value = {
        "sets": [str(data / "proxy"), str(data / "proxy" / ".." / "proxy"), "/khai/data/proxy", "a text"],
        "stored": reference,
        "count": 3,
    }
    assert files.translated(value) == {
        "sets": ["/khai/data/proxy", "/khai/data/proxy", "/khai/data/proxy", "a text"],
        "stored": reference,
        "count": 3,
    }
    for path, words in (
        (data / "missing", "does not exist"),
        ("/khai/data/missing", "does not exist"),
        ("/etc", "is outside the folders"),
        ("/khai/other", "is outside the folders"),
        (data / ".." / "file", "is outside the folders"),
    ):
        with pytest.raises(StepFailed, match=words) as failed:
            files.translated([str(path)])
        assert failed.value.cause == "bad_request"


def test_a_path_that_another_container_saw_is_here_as_well(files, data, tmp_path):
    """A program can answer with the path of a folder as it saw it, and the next program reads the folder."""
    (data / "words").mkdir()
    own = f"{files.folder}/outputs"
    assert files.translated(["/khai/data/words", own]) == ["/khai/data/words", own]
    assert mounts(files, tmp_path) == {
        "/khai/models": tmp_path / "models",
        "/khai/data/words": data / "words",
    }


def test_a_container_gets_what_the_step_names_and_nothing_twice(files, data, tmp_path):
    for name in ("a/images", "b"):
        (data / name).mkdir(parents=True)
    models = tmp_path / "models"
    assert mounts(files, tmp_path) == {"/khai/models": models}
    for path in (data / "a", data / "a" / "images", models):
        files.site(path)
    assert mounts(files, tmp_path) == {"/khai/models": models, "/khai/data/a": data / "a"}


def test_the_folders_that_links_lead_to_come_with_a_data_set(files, data, tmp_path):
    (data / "images").mkdir()
    (data / "images" / "1.png").write_bytes(b"1")
    (data / "masks").mkdir()
    scene = data / "sets" / "proxy"
    scene.mkdir(parents=True)
    (scene / "1.png").symlink_to("../../images/1.png")
    (scene / "masks").symlink_to("../../masks")
    (scene / "hosts").symlink_to("/etc/hosts")  # cannot work in a container
    (scene / "outside").symlink_to("../../../secret")  # not a folder of this site
    files.site(scene)
    assert mounts(files, tmp_path) == {
        "/khai/models": tmp_path / "models",
        "/khai/data/sets/proxy": scene,
        "/khai/data/images": data / "images",
        "/khai/data/masks": data / "masks",
    }


def test_over_object_storage_a_link_out_of_the_sites_folder_is_refused(files, data, tmp_path):
    (tmp_path / "secret").write_text("secret")
    (data / "proxy").mkdir()
    (data / "proxy" / "secret").symlink_to("../../secret")
    files.site(data / "proxy")
    record = FileRecord(tmp_path / "files.sqlite")
    way = ObjectStorage(tmp_path / "jobs", "s3://b/x/", "w1", record, lambda _: None, lambda _: None)
    way.prepare(files)
    with pytest.raises(StepFailed, match="links to a file outside") as failed:
        way.send(files, lambda transfers, links: ())
    assert failed.value.cause == "bad_request"


def test_over_object_storage_a_closed_file_never_leaves_this_machine(data, tmp_path):
    """Neither by its own name nor through a link. A mounted folder is closed by the sandbox itself."""
    for name in ("pool/rows.csv", "pool/test/rows.csv", "sets/test.csv"):
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        (data / name).write_text(name)
    (data / "pool" / "linked.csv").symlink_to("../sets/test.csv")
    (tmp_path / "same").symlink_to(data)  # the plan may name the folder in another way
    sent = {}
    files = StepFiles(
        "own",
        PurePosixPath(tmp_path / "jobs"),
        [SiteFolder(data, PurePosixPath(data))],
        closed=[str(tmp_path / "same" / "pool" / "test"), str(data / "sets" / "test.csv")],
    )
    files.site(data / "pool")
    record = FileRecord(tmp_path / "files.sqlite")
    way = ObjectStorage(tmp_path / "jobs", "s3://b/x/", "w1", record, sent.update, lambda _: None)
    way.prepare(files)
    way.send(files, lambda transfers, links: ())
    names = json.loads((tmp_path / "jobs" / "own" / "files.json").read_text())
    assert list(names) == ["site-0/pool/rows.csv"]
    assert sorted(path.name for path in sent.values()) == ["files.json", "rows.csv"]


def test_an_output_cannot_name_another_file_of_this_machine(tmp_path):
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    (outputs / "rows.jsonl").write_text("{}")
    (outputs / "same.jsonl").symlink_to("rows.jsonl")
    (outputs / "folder").symlink_to("/etc")
    assert output_file(outputs, "rows.jsonl") == outputs / "rows.jsonl"
    assert output_file(outputs, "same.jsonl") == outputs / "same.jsonl"
    assert output_file(outputs, "missing") is None
    for name in ("folder/hostname", "../secret", "/etc/hostname"):
        with pytest.raises(StepFailed, match="leads out of the outputs folder"):
            output_file(outputs, name)


@pytest.mark.parametrize(
    "member",
    [
        tarfile.TarInfo("/etc/cron.d/job"),
        tarfile.TarInfo("../../job"),
        type("Link", (tarfile.TarInfo,), {})("link"),
    ],
    ids=["absolute", "upwards", "link"],
)
def test_an_archive_unpacks_only_into_its_folder(tmp_path, member):
    if member.name == "link":
        member.type, member.linkname = tarfile.SYMTYPE, "/etc"
    archive = tmp_path / "outputs.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.addfile(member, io.BytesIO())
    folder = tmp_path / "outputs"
    folder.mkdir()
    with pytest.raises(StepFailed, match="which is no file or folder of theirs") as failed:
        unpack(archive, folder)
    assert failed.value.cause == "bad_output" and list(folder.iterdir()) == []


# ---- the program and the packing of its outputs ------------------------------------------------------------
def pack(tmp_path, program, part=1000):
    """Run ``program`` as a container over object storage does; the finished process."""
    outputs, archive = tmp_path / "outputs", tmp_path / "archive"
    command = ["sh", "-c", PACK_SCRIPT, "khai-pack", str(outputs), str(archive), str(part)]
    return subprocess.run([*command, "sh", "-c", program, "sh", str(outputs)], capture_output=True, text=True)


def test_the_outputs_are_packed_in_parts(tmp_path):
    (tmp_path / "shared.txt").write_text("from elsewhere")
    program = """
        mkdir -p "$1/folder" && printf '%5000s' x | tr ' ' "$(date +%N | cut -c1)" > "$1/folder/a file"
        head -c 5000 /dev/urandom > "$1/noise" && ln -s ../shared.txt "$1/link"
    """
    assert pack(tmp_path, program).returncode == 0
    parts = sorted((tmp_path / "archive").iterdir())
    assert len(parts) > 5 and all(part.stat().st_size <= 1000 for part in parts)
    archive, unpacked = tmp_path / "all.tar.gz", tmp_path / "unpacked"
    archive.write_bytes(b"".join(part.read_bytes() for part in parts))
    unpacked.mkdir()
    assert unpack(archive, unpacked) == 3
    for name in ("folder/a file", "noise"):
        assert (unpacked / name).read_bytes() == (tmp_path / "outputs" / name).read_bytes()
    assert (unpacked / "link").read_text() == "from elsewhere" and not (unpacked / "link").is_symlink()


def test_a_program_that_fails_keeps_its_exit_code_and_nothing_is_packed(tmp_path):
    assert pack(tmp_path, "echo no; exit 7").returncode == 7
    assert not (tmp_path / "archive").exists()


def test_outputs_that_cannot_be_packed_fail_the_program(tmp_path):
    done = pack(tmp_path, 'ln -s missing "$1/broken"')
    assert done.returncode != 0 and "broken" in done.stderr


# ---- what is remembered ------------------------------------------------------------------------------------
def test_a_file_is_read_again_only_when_it_changed(tmp_path, monkeypatch):
    record, file, read = FileRecord(tmp_path / "files.sqlite"), tmp_path / "file", []
    real = step_files.file_sha256
    monkeypatch.setattr(step_files, "file_sha256", lambda path: (read.append(path), real(path))[1])
    file.write_text("one")
    first = record.sha256(file)
    assert record.sha256(file) == FileRecord(tmp_path / "files.sqlite").sha256(file) == first
    assert len(read) == 1
    file.write_text("another")
    assert record.sha256(file) != first and len(read) == 2


def test_what_was_sent_is_remembered_for_each_worker(tmp_path):
    record = FileRecord(tmp_path / "files.sqlite")
    digests = [f"{number:064x}" for number in range(1200)]  # more than one query asks for
    record.stored(digests[:700])
    record.held("w1", digests[:600])
    assert record.not_stored([*digests, digests[0]]) == digests[700:]
    assert record.not_held("w1", digests) == digests[600:]
    assert record.not_held("w2", digests) == digests
    record.lost("w1", digests[:10])
    assert record.not_held("w1", digests[:20]) == digests[:10]
