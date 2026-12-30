# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transfer Jobs: a JobSpec runs pre transfers, a container operation and post transfers, each
optional, and container Jobs keep the identities they had before transfers existed. Transfers
name object URLs only: the worker chooses where their files live."""

from dataclasses import replace
from uuid import uuid4

import pytest

from khai.core.contracts.artifacts import ArtifactRef
from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.jobs import (
    MAX_JOB_TRANSFERS,
    MAX_OBJECT_URL_CHARS,
    BindMount,
    ContainerSpec,
    DataMount,
    JobKey,
    JobSpec,
    ObjectLinks,
    ObjectTransfer,
    ResourceRequirements,
    TransferDirection,
    job_spec_digest,
)
from khai.core.contracts.scope import AccessScope
from khai.core.errors import SchemaVersionError, ValidationError

DOWNLOAD, UPLOAD = TransferDirection.DOWNLOAD, TransferDirection.UPLOAD
# Computed with the JobSpec of before transfers existed (khai.core 8cccb44) for the spec below.
DIGEST_BEFORE_TRANSFERS = "3fec2b4bce1aa9f0696cff14bd0931bbf096ee6f1a64fca5b14ce88360dedef3"


def _key():
    return JobKey(
        scope=AccessScope(user_id="u", workspace_id="w"),
        target_id="gpu-1",
        execution=ExecutionRef(plan_id="p", project_id="pr", run_id="r", job_id="j"),
    )


def _container_spec(**changes):
    return JobSpec(
        **{
            "key": _key(),
            "submission_key": "s-1",
            "container": ContainerSpec(
                image="example/image@sha256:" + "a" * 64,
                argv=("python", "-c", "print(1)"),
                mounts=(BindMount(source="/data", target="/khai/data", read_only=False),),
                resources=ResourceRequirements(gpu_devices=("all",)),
            ),
            **changes,
        }
    )


def _transfer_spec(*transfers):
    return JobSpec(key=_key(), submission_key="t-1", pre_transfers=transfers)


def _download(**changes):
    return ObjectTransfer(
        **{
            "direction": DOWNLOAD,
            "url": "s3://khaibucket/in/a.png",
            **changes,
        }
    )


def _upload(**changes):
    return ObjectTransfer(
        **{
            "direction": UPLOAD,
            "url": "http://10.86.83.44:8333/khaibucket/out/b.png",
            **changes,
        }
    )


def _artifact():
    return ArtifactRef(
        artifact_id="a",
        storage_binding="s3",
        uri="s3://khaibucket/in/a.png",
        sha256="d" * 64,
        size_bytes=1,
        kind="object",
        producer="test",
    )


def test_container_jobs_keep_the_digest_they_had_before_transfers():
    spec = _container_spec()
    assert job_spec_digest(spec) == DIGEST_BEFORE_TRANSFERS
    stored = spec.to_dict()
    del stored["pre_transfers"], stored["post_transfers"]  # A record journaled before transfers.
    del stored["links"], stored["container"]["data_mounts"]  # Nor had it links or single folders.
    del stored["container"]["progress_file"], stored["container"]["cancel_file"]
    assert job_spec_digest(JobSpec.from_dict(stored)) == DIGEST_BEFORE_TRANSFERS


def test_transfer_jobs_round_trip_and_their_items_bind_the_identity():
    spec = _transfer_spec(
        _download(sha256="c" * 64, size_bytes=10),
        _download(url="s3://khaibucket/datasets/coco/"),
        _upload(),
    )
    payload = spec.to_dict()
    assert payload["container"] is None
    assert JobSpec.from_dict(payload) == spec
    with pytest.raises(SchemaVersionError):
        ObjectTransfer.from_dict({**payload["pre_transfers"][0], "schema_version": 2})
    changes = (
        _transfer_spec(_download(sha256="c" * 64, size_bytes=10), _upload()),
        _transfer_spec(_upload(), _download(url="s3://khaibucket/datasets/coco/")),
        replace(spec, pre_transfers=spec.pre_transfers[:2] + (_upload(url="s3://khaibucket/out/other.png"),)),
        replace(spec, pre_transfers=spec.pre_transfers[:2], post_transfers=spec.pre_transfers[2:]),
    )
    assert all(job_spec_digest(changed) != job_spec_digest(spec) for changed in changes)


def test_a_job_runs_a_container_transfers_or_both_in_phase_order():
    with pytest.raises(ValidationError) as error:
        JobSpec(key=_key(), submission_key="s")
    assert error.value.code == "invalid_job_spec"
    with pytest.raises(ValidationError):
        replace(_container_spec(), container=None)
    staged = _container_spec(pre_transfers=(_download(),), post_transfers=(_upload(),))
    assert staged.transfers == (_download(), _upload())
    assert JobSpec.from_dict(staged.to_dict()) == staged
    assert job_spec_digest(staged) != job_spec_digest(_container_spec())
    publish_only = JobSpec(key=_key(), submission_key="t-1", post_transfers=(_upload(),))
    assert (publish_only.container, publish_only.transfers) == (None, (_upload(),))


def test_the_former_single_transfer_list_is_not_a_field():
    payload = _container_spec().to_dict()
    with pytest.raises(ValidationError) as error:
        JobSpec.from_dict({**payload, "transfers": []})
    assert error.value.code == "unknown_field"


def test_a_transfer_names_no_worker_path():
    with pytest.raises(ValidationError) as error:
        ObjectTransfer.from_dict({**_download().to_dict(), "worker_path": "/srv/khai/data/a.png"})
    assert error.value.code == "unknown_field"


def test_transfer_count_is_bounded_and_destinations_are_unique_across_phases():
    many = tuple(_upload(url=f"s3://khaibucket/out/{index}.png") for index in range(MAX_JOB_TRANSFERS))
    assert len(_transfer_spec(*many).transfers) == MAX_JOB_TRANSFERS
    with pytest.raises(ValidationError) as error:
        _transfer_spec(*many, _upload(url="s3://khaibucket/out/extra.png"))
    assert error.value.code == "too_many_transfers"
    with pytest.raises(ValidationError) as error:
        _container_spec(pre_transfers=many[:200], post_transfers=many[200:] + (_download(),))
    assert error.value.code == "too_many_transfers"
    for duplicate in ((_download(), _download(sha256="c" * 64)), (_upload(), _upload())):
        with pytest.raises(ValidationError) as error:
            _transfer_spec(*duplicate)
        assert error.value.code == "duplicate_transfer_destination"
    with pytest.raises(ValidationError) as error:
        _container_spec(pre_transfers=(_upload(),), post_transfers=(_upload(),))
    assert error.value.code == "duplicate_transfer_destination"
    # Fetch an object before the operation and publish its new content after it.
    round_trip = _container_spec(pre_transfers=(_download(url=_upload().url),), post_transfers=(_upload(),))
    assert len(round_trip.transfers) == 2


@pytest.mark.parametrize(
    "url",
    [
        "s3://khaibucket/in/a.png",
        "https://storage.example.com/data.set/a b/c",
        "http://[::1]:9000/bucket/key",
        "gs://another-provider/key",
    ],
)
def test_core_checks_only_the_provider_neutral_shape_of_object_urls(url):
    assert _download(url=url).url == url
    assert not _download(url=url).is_prefix


def test_a_trailing_slash_names_a_prefix():
    assert _download(url="s3://khaibucket/datasets/").is_prefix
    assert _download(url="s3://khaibucket/").is_prefix


@pytest.mark.parametrize(
    "url",
    [
        "s3://khaibucket/in/a.png?x",
        "http://10.0.0.5:8333/b/k?X-Amz-Signature=secret",
        "s3://khaibucket/in/a.png#fragment",
        "khaibucket/in/a.png",
        "s3:///in/a.png",
        "s3://khaibucket",
        "s3://khaibucket/in\n/a.png",
        "http://[::1/bucket/key",
        "s3://khaibucket/" + "k" * (MAX_OBJECT_URL_CHARS - len("s3://khaibucket/") + 1),
    ],
)
def test_object_urls_with_credentials_or_without_a_path_are_rejected(url):
    with pytest.raises(ValidationError) as error:
        _download(url=url)
    assert error.value.code == "invalid_object_url"


def test_object_url_userinfo_is_rejected_without_echoing_credentials():
    # Synthetic credentials exist only for this test's execution.
    password = uuid4().hex
    url = f"http://user:{password}@10.0.0.5/b/k"
    with pytest.raises(ValidationError) as error:
        _download(url=url)
    assert error.value.code == "invalid_object_url"
    rendered = str(error.value) + repr(error.value.info.to_dict())
    assert password not in rendered
    assert url not in rendered


def test_the_longest_object_url_is_accepted():
    url = "s3://khaibucket/" + "k" * (MAX_OBJECT_URL_CHARS - len("s3://khaibucket/"))
    assert len(_download(url=url).url) == MAX_OBJECT_URL_CHARS


@pytest.mark.parametrize(
    "item",
    [
        lambda: _download(url=""),
        lambda: _download(sha256="C" * 64),
        lambda: _download(size_bytes=-1),
        lambda: _upload(sha256="c" * 64),
        lambda: _download(url="s3://khaibucket/in/", sha256="c" * 64),
    ],
)
def test_invalid_transfer_items_are_rejected(item):
    with pytest.raises(ValidationError):
        item()


def test_input_artifacts_belong_to_a_container_operation():
    with pytest.raises(ValidationError) as error:
        replace(_transfer_spec(_download()), input_artifacts=(_artifact(),))
    assert error.value.code == "invalid_job_spec"
    staged = _container_spec(input_artifacts=(_artifact(),), pre_transfers=(_download(),))
    assert staged.input_artifacts == (_artifact(),)


def test_the_data_directory_mount_is_part_of_the_container_profile():
    spec = _container_spec()
    mounted = replace(spec, container=replace(spec.container, mounts=(), data_dir_mount="/khai/work"))
    assert JobSpec.from_dict(mounted.to_dict()) == mounted
    assert job_spec_digest(mounted) != job_spec_digest(
        replace(mounted, container=replace(mounted.container, data_dir_mount="/khai/other"))
    )


@pytest.mark.parametrize(
    "mount,code",
    [
        ("khai/work", "invalid_job_path"),
        ("/khai/../work", "invalid_job_path"),
        ("/", "invalid_job_path"),
        ("", "invalid_value"),
        ("/khai/data/", "duplicate_mount_target"),
    ],
)
def test_the_data_directory_mount_needs_its_own_absolute_container_path(mount, code):
    spec = _container_spec()
    with pytest.raises(ValidationError) as error:
        replace(spec.container, data_dir_mount=mount)
    assert error.value.code == code


def _links(**changes):
    return ObjectLinks(
        **{
            "listing": "s3://khaibucket/steps/a/inputs.json",
            "source": "s3://khaibucket/objects/",
            "destination": "s3://khaibucket/steps/a/inputs/",
            **changes,
        }
    )


def test_links_belong_to_a_job_that_downloads_their_listing_and_bind_its_identity():
    listing = _download(url="s3://khaibucket/steps/a/inputs.json")
    linked = _container_spec(pre_transfers=(listing,), links=_links())
    assert JobSpec.from_dict(linked.to_dict()) == linked
    unlinked = replace(linked, links=None)
    elsewhere = replace(linked, links=_links(destination="s3://khaibucket/steps/b/inputs/"))
    assert len({job_spec_digest(spec) for spec in (linked, unlinked, elsewhere)}) == 3
    for phases in ({}, {"pre_transfers": (_download(),)}, {"post_transfers": (_upload(url=listing.url),)}):
        with pytest.raises(ValidationError) as error:
            _container_spec(links=_links(), **phases)
        assert error.value.code == "invalid_object_links"


@pytest.mark.parametrize(
    "change,code",
    [
        ({"listing": "s3://khaibucket/steps/a/"}, "invalid_object_links"),
        ({"source": "s3://khaibucket/objects"}, "invalid_object_links"),
        ({"destination": "s3://khaibucket/steps/a/inputs"}, "invalid_object_links"),
        ({"source": "/srv/khai/objects/"}, "invalid_object_url"),
    ],
)
def test_links_name_a_listing_and_two_prefixes_by_url(change, code):
    with pytest.raises(ValidationError) as error:
        _links(**change)
    assert error.value.code == code


def test_a_container_that_names_folders_of_the_data_directory_sees_only_those():
    spec = _container_spec()
    own = DataMount(folder="steps/a/inputs", target="/khai/work")
    assert own.read_only
    mounted = replace(spec, container=replace(spec.container, data_mounts=(own,)))
    assert JobSpec.from_dict(mounted.to_dict()) == mounted
    writable = replace(mounted.container, data_mounts=(replace(own, read_only=False),))
    assert len({job_spec_digest(s) for s in (spec, mounted, replace(mounted, container=writable))}) == 3
    with pytest.raises(ValidationError) as both:
        replace(mounted.container, data_dir_mount="/khai/all")
    assert both.value.code == "invalid_job_path"
    for target in ("/khai/data", "/khai/data/"):  # taken by a mount of the container
        with pytest.raises(ValidationError) as twice:
            replace(spec.container, data_mounts=(replace(own, target=target),))
        assert twice.value.code == "duplicate_mount_target"


@pytest.mark.parametrize("folder", ["/srv/khai", "..", "steps/../..", "steps//a", "steps/a/", ".", ""])
def test_a_named_folder_lies_inside_the_data_directory(folder):
    with pytest.raises(ValidationError):
        DataMount(folder=folder, target="/khai/work")
    with pytest.raises(ValidationError):
        replace(_container_spec().container, data_scratch=folder)


def test_the_folder_of_one_container_joins_the_identity_only_when_it_is_named():
    spec = _container_spec()
    named = replace(spec, container=replace(spec.container, data_scratch="steps/a"))
    assert JobSpec.from_dict(named.to_dict()) == named
    assert job_spec_digest(named) != job_spec_digest(spec)
    stored = spec.to_dict()
    del stored["container"]["data_scratch"]  # A record written before the field existed.
    assert JobSpec.from_dict(stored) == spec
