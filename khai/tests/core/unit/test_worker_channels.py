# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker registration remains a strict domain record outside the RPC envelope."""

import hashlib

import pytest

from khai.core.contracts.scope import AccessScope
from khai.core.contracts.worker_channels import (
    MAX_GPUS,
    MAX_SANDBOX_ERROR_CHARS,
    NO_SANDBOXES,
    UPGRADE_WORKER,
    GpuInfo,
    OutdatedWorker,
    WorkerRegistration,
    gpu_matches,
    gpu_types,
    has_gpu_type,
    machine_identity,
    outdated_worker,
    same_machine,
)
from khai.core.errors import SchemaVersionError, ValidationError
from khai.core.worker_version import WORKER_SERVICE_VERSION, is_newer

A100 = GpuInfo(index=0, name="NVIDIA A100 80GB PCIe", memory_mib=81920)
GB10 = GpuInfo(index=0, name="NVIDIA GB10", memory_mib=122_571, shared_memory=True)


def registration(**changes):
    return WorkerRegistration(
        **{
            "worker_id": "worker-1",
            "instance_id": "boot-1",
            "scope": AccessScope(user_id="user", workspace_id="workspace"),
            "target_id": "target-1",
            **changes,
        }
    )


def test_registration_round_trip_and_process_identity():
    first = registration()
    assert WorkerRegistration.from_dict(first.to_dict()) == first
    restarted = registration(instance_id="boot-2")
    assert first.worker_id == restarted.worker_id
    assert first.instance_id != restarted.instance_id


@pytest.mark.parametrize("value", ["", " ", "bad\x00id", "bad\nid", "a" * 257, True, 3])
@pytest.mark.parametrize("field", ["worker_id", "instance_id", "target_id"])
def test_bad_registration_identity(field, value):
    with pytest.raises(ValidationError):
        registration(**{field: value})


def test_schema_unknown_fields_and_nested_scope_fail_closed():
    wire = registration().to_dict()
    # Version 5 added the version of the worker service. Peers of other versions reject each other.
    for version in (4, 6):
        with pytest.raises(SchemaVersionError):
            WorkerRegistration.from_dict({**wire, "schema_version": version})
    with pytest.raises(ValidationError):
        WorkerRegistration.from_dict({**wire, "token": "not-a-contract-field"})
    wire["scope"]["schema_version"] = 2
    with pytest.raises(SchemaVersionError):
        WorkerRegistration.from_dict(wire)


def test_a_registration_carries_the_workers_gpus_or_why_it_lists_none():
    """Since version 2: each GPU with its name and memory (a GPU without memory of its own reports the
    system's, marked shared), or the error code of a worker that could list none."""
    listed = registration(gpus=(A100, GpuInfo(index=1, name="NVIDIA A100 80GB PCIe", memory_mib=81920)))
    shared = registration(gpus=(GB10,))
    unlisted = registration(gpu_error="nvidia_driver_missing")
    for record in (listed, shared, unlisted, registration()):
        wire = record.to_dict()
        assert wire["schema_version"] == 5
        assert WorkerRegistration.from_dict(wire) == record
    assert shared.to_dict()["gpus"][0] == {
        "schema_version": 5,
        "index": 0,
        "name": "NVIDIA GB10",
        "memory_mib": 122_571,
        "shared_memory": True,
    }
    assert GpuInfo(index=0, name="Orin (nvgpu)").memory_mib is None  # memory not known


@pytest.mark.parametrize(
    "changes",
    [
        {"gpus": (A100, A100)},  # an index twice
        {"gpus": tuple(GpuInfo(index=index, name="GPU") for index in range(MAX_GPUS + 1))},
        {"gpus": (A100,), "gpu_error": "nvidia_driver_missing"},  # GPUs listed, and why none were
        {"gpu_error": " "},
        {"gpu_error": "x" * 129},
    ],
)
def test_a_malformed_gpu_listing_is_refused(changes):
    with pytest.raises(ValidationError) as refused:
        registration(**changes)
    assert refused.value.code == "invalid_worker_gpus"


@pytest.mark.parametrize(
    "gpu", [{"index": -1, "name": "GPU"}, {"index": 0, "name": ""}, {"index": 0, "name": "a\nb"},
            {"index": 0, "name": "n" * 129}, {"index": 0, "name": "GPU", "memory_mib": -1}]
)
def test_a_malformed_gpu_is_refused(gpu):
    with pytest.raises(ValidationError):
        GpuInfo(**gpu)


@pytest.mark.parametrize(
    "name, gpu_type, matches",
    [
        ("NVIDIA A100 80GB PCIe", "A100", True),
        ("NVIDIA A100-SXM4-40GB", "a100", True),
        ("NVIDIA A100 80GB PCIe", "A10", False),  # whole words only
        ("NVIDIA A10", "A100", False),
        ("NVIDIA H100 80GB HBM3", "H100 HBM3", True),  # in order, other words between
        ("NVIDIA H100 80GB HBM3", "HBM3 H100", False),
        ("NVIDIA GB10", "GB10", True),
        ("NVIDIA GB10", "DGX Spark", True),
        ("NVIDIA GB10", "NVIDIA DGX Spark", True),
        ("NVIDIA H200", "DGX Spark", False),
        ("NVIDIA GB200", "GB10", False),
        ("NVIDIA Jetson AGX Orin Developer Kit", "Jetson Orin", True),
        ("Orin (nvgpu)", "Orin", True),
        ("NVIDIA RTX 6000 Ada Generation", "RTX 6000", True),
        ("NVIDIA RTX A6000", "RTX 6000", False),
        ("NVIDIA RTX PRO 4500 Blackwell Server Edition", "RTX PRO4500", True),  # words written together
        ("NVIDIA RTX PRO 4500 Blackwell Server Edition", "RTXPRO4500", True),
        ("NVIDIA RTX PRO 4500 Blackwell Server Edition", "PRO4500 RTX", False),
        ("NVIDIA L40S", "L40", False),
        ("NVIDIA L40 S", "L40S", True),
        ("NVIDIA A100 80GB PCIe", " - ", False),  # no word asks for nothing
    ],
)
def test_a_gpu_type_matches_whole_words_of_the_name_in_order_ignoring_case(name, gpu_type, matches):
    assert gpu_matches(name, gpu_type) is matches


def test_a_worker_has_a_gpu_type_when_one_of_its_gpus_is_of_it():
    mixed = registration(gpus=(GpuInfo(index=1, name="NVIDIA L4"), A100, GpuInfo(index=2, name="NVIDIA L4")))
    assert gpu_types(mixed) == ("NVIDIA A100 80GB PCIe", "NVIDIA L4")  # each once, by index
    assert has_gpu_type(mixed, "L4") and has_gpu_type(mixed, "A100")
    assert not has_gpu_type(mixed, "H100")
    assert not has_gpu_type(registration(gpu_error="nvidia_driver_missing"), "A100")


def test_a_worker_names_its_machine_by_a_digest_of_its_machine_id(tmp_path):
    """Version 3: the worker's machine, as the SHA-256 of KHAI's prefix and systemd's machine ID (the ID
    itself is not sent), by which the host tells a worker on its own machine."""
    machine = tmp_path / "machine-id"
    machine.write_text("0123456789abcdef0123456789abcdef\n")
    here = machine_identity(machine)
    assert here == hashlib.sha256(b"khai-machine:0123456789abcdef0123456789abcdef").hexdigest()
    assert "0123456789abcdef" not in here
    worker = registration(machine_id=here)
    assert WorkerRegistration.from_dict(worker.to_dict()) == worker
    assert same_machine(worker, here)
    assert not same_machine(worker, "b" * 64)
    assert not same_machine(registration(), here)  # a worker that named no machine
    assert not same_machine(worker, None)  # a host that cannot read its own


def test_an_unreadable_or_empty_machine_id_names_no_machine(tmp_path):
    assert machine_identity(tmp_path / "missing") is None
    (tmp_path / "empty").write_text("\n")
    assert machine_identity(tmp_path / "empty") is None


@pytest.mark.parametrize("machine_id", ["", "A" * 64, "a" * 63, "0123456789abcdef0123456789abcdef"])
def test_a_machine_id_that_is_not_a_digest_is_refused(machine_id):
    with pytest.raises(ValidationError) as refused:
        registration(machine_id=machine_id)
    assert refused.value.code == "invalid_worker_identity"


def test_a_worker_says_whether_it_can_run_the_scripts_of_agents():
    assert registration().sandbox_error == NO_SANDBOXES  # one that knows nothing of it cannot
    for why in (None, "its Linux is too old"):
        sent = registration(sandbox_error=why)
        assert WorkerRegistration.from_dict(sent.to_dict()).sandbox_error == why


@pytest.mark.parametrize("why", ["", "  ", "two\nlines", "x" * (MAX_SANDBOX_ERROR_CHARS + 1), 3])
def test_a_reason_that_is_no_short_text_is_refused(why):
    with pytest.raises(ValidationError):
        registration(sandbox_error=why)


# ---- the version of the worker service ---------------------------------------------------------------------
def test_a_worker_tells_its_version_and_one_with_the_right_version_is_not_outdated():
    wire = registration().to_dict()
    assert wire["service_version"] == WORKER_SERVICE_VERSION
    assert outdated_worker(wire, 1.0) is None


@pytest.mark.parametrize("version", ["", "v 1", "v1\n", "x" * 33, 1])
def test_a_version_that_is_no_short_word_is_refused(version):
    with pytest.raises(ValidationError):
        registration(service_version=version)


def test_a_worker_with_another_version_is_outdated_and_keeps_what_is_known_of_it():
    wire = registration(gpus=(A100,)).to_dict() | {"service_version": "v0.9"}
    found = outdated_worker(wire, 7.5)
    assert found == OutdatedWorker(
        worker_id="worker-1", target_id="target-1", gpus=(A100,), service_version="v0.9", last_seen=7.5
    )
    assert found.problem == (
        f"has version v0.9 of the worker service, and this gateway needs {WORKER_SERVICE_VERSION}"
    )
    assert found.advice == UPGRADE_WORKER


def test_a_worker_from_before_there_were_versions_is_outdated():
    wire = registration(gpus=(A100,)).to_dict()
    del wire["service_version"]
    wire["schema_version"] = wire["gpus"][0]["schema_version"] = 4
    found = outdated_worker(wire, 0.0)
    assert (found.worker_id, found.gpus, found.service_version) == ("worker-1", (A100,), None)
    assert "before there were versions" in found.problem


def test_of_an_unknown_layout_only_what_can_be_read_is_taken():
    """A later KHAI may send anything."""
    gpus = [{"index": 0, "name": "NVIDIA H200", "cores": 5}, {"name": "no index"}, "text", A100.to_dict()]
    wire = {"worker_id": "new", "schema_version": 99, "service_version": "v99.1", "target_id": 5}
    wire["gpus"] = gpus
    found = outdated_worker(wire, 0.0)
    assert (found.worker_id, found.target_id, found.service_version) == ("new", None, "v99.1")
    assert [gpu.name for gpu in found.gpus] == ["NVIDIA H200", A100.name]
    assert found.advice == "The gateway is the older one: update the gateway"
    assert outdated_worker({**wire, "gpus": None, "service_version": ["v1"]}, 0.0).service_version is None


@pytest.mark.parametrize("data", [None, [], {}, {"worker_id": ""}, {"worker_id": "a\nb"}, {"worker_id": 5}])
def test_who_has_no_name_cannot_be_remembered(data):
    assert outdated_worker(data, 0.0) is None


@pytest.mark.parametrize(
    ("version", "than", "newer"),
    [
        ("v1.1", "v1.0", True),
        ("v1.10", "v1.9", True),
        ("v2.0", "v1.9", True),
        ("v1.0", "v1.0", False),
        ("v1.0", "v1.1", False),
        ("1.1", "v1.0", False),
        (None, "v1.0", False),
        ("latest", "v1.0", False),
    ],
)
def test_versions_are_compared_as_numbers(version, than, newer):
    assert is_newer(version, than) is newer


_FIRST_IMAGE = "registry/cpu@sha256:" + "a" * 64
_SECOND_IMAGE = "registry/deploy@sha256:" + "b" * 64


@pytest.mark.parametrize("gpu", [False, True])
def test_target_grant_versions_only_the_enabled_worker(gpu):
    runtime = "openshell-gpu" if gpu else "openshell"
    devices = (GpuInfo(index=2, name="A100", uuid="GPU-11111111-2222-3333-4444-555555555555"),) if gpu else ()
    original = registration(runtime=runtime, gpus=devices)
    assert not original.supports_targets and "target_images" not in original.to_dict()
    assert original.to_dict()["schema_version"] == (9 if gpu else 8)
    shared = registration(runtime=runtime, gpus=devices, target_images=(_FIRST_IMAGE, _SECOND_IMAGE))
    wire = shared.to_dict()
    assert outdated_worker(original.to_dict(), 0.0) is None
    assert outdated_worker(wire, 0.0) is None
    assert shared.supports_targets and wire["schema_version"] == 11
    assert wire["target_images"] == [_FIRST_IMAGE, _SECOND_IMAGE]
    assert WorkerRegistration.from_dict(wire) == shared
    for version in range(3, 11):
        with pytest.raises(SchemaVersionError):
            WorkerRegistration.from_dict({**wire, "schema_version": version})
    with pytest.raises(SchemaVersionError):
        WorkerRegistration.from_dict({**original.to_dict(), "schema_version": 11})


@pytest.mark.parametrize("images", [
    [], None, ["latest"], ["untrusted:latest"], [1], [_FIRST_IMAGE, _FIRST_IMAGE],
    [_SECOND_IMAGE, _FIRST_IMAGE], [f"registry/{i:02}@sha256:" + "f" * 64 for i in range(65)],
])
def test_reject_noncanonical_target_grants(images):
    wire = registration(runtime="openshell").to_dict()
    with pytest.raises((SchemaVersionError, ValidationError)):
        WorkerRegistration.from_dict({**wire, "schema_version": 11, "target_images": images})


@pytest.mark.parametrize("runtime", ["openshell-target", "docker"])
def test_other_worker_types_cannot_claim_shared_target_images(runtime):
    with pytest.raises(ValidationError):
        registration(runtime=runtime, target_images=(_FIRST_IMAGE,))
