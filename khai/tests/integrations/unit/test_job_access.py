# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a worker may ask its host for while it runs a Job."""

from dataclasses import replace

import pytest

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.jobs import (
    ContainerSpec,
    JobKey,
    JobSpec,
    JobState,
    ObjectTransfer,
    TransferDirection,
    job_handle,
)
from khai.core.contracts.scope import AccessScope
from khai.core.errors import ConflictError, ValidationError
from khai.integrations.compute.job_access import JournaledJobs, require_credential, require_object
from khai.integrations.compute.journal import JobJournal
from khai.integrations.compute.object_url_messages import ObjectAccess, ObjectUrlRequest

READ, WRITE, LIST = ObjectAccess.READ, ObjectAccess.WRITE, ObjectAccess.LIST
STORE = "https://s3.example.invalid/bucket"


def job(name="job", **fields):
    return JobSpec(
        key=JobKey(
            scope=AccessScope(user_id="user", workspace_id="workspace"),
            target_id="target",
            execution=ExecutionRef(plan_id="plan", project_id="project", run_id="run", job_id=name),
        ),
        submission_key=f"submit-{name}",
        container=ContainerSpec(image="cv@sha256:" + "a" * 64, argv=("operation",), **fields),
        pre_transfers=(
            ObjectTransfer(direction=TransferDirection.DOWNLOAD, url="s3://bucket/khai/request.json"),
            ObjectTransfer(direction=TransferDirection.DOWNLOAD, url=f"{STORE}/khai/data/"),
        ),
        post_transfers=(
            ObjectTransfer(direction=TransferDirection.UPLOAD, url="s3://bucket/khai/jobs/one/"),
            ObjectTransfer(direction=TransferDirection.UPLOAD, url="s3://bucket/khai/log.txt"),
        ),
    )


def ended(journal, handle):
    entry = journal.load(handle)
    journal.observe(replace(entry.snapshot, state=JobState.SUCCEEDED, exit_code=0, version=1))


@pytest.fixture
def journal(tmp_path):
    return JobJournal(tmp_path / "jobs.sqlite")


def test_a_job_counts_from_the_moment_it_is_sent_until_it_has_ended(journal):
    request, jobs = job(), JournaledJobs(journal.path)
    handle = job_handle(request)
    assert jobs.running(handle) is None  # nobody has asked for it
    journal.reserve_submission(request)
    assert jobs.running(handle) is None  # written down, not sent
    journal.begin_submission(handle, "attempt")
    assert jobs.running(handle) == request  # the worker can have it before its answer arrives
    journal.uncertain_submission(handle, "attempt")
    assert jobs.running(handle) == request  # the answer was lost
    journal.accept_submission(handle)
    assert jobs.running(handle) == request
    journal.request_cancel(handle)
    assert jobs.running(handle) == request  # it still uploads what it has made
    ended(journal, handle)
    assert jobs.running(handle) is None


def test_a_job_that_its_worker_refused_does_not_count(journal):
    handle = journal.reserve_submission(job()).handle
    journal.begin_submission(handle, "attempt")
    refusal = ValidationError("mount_not_allowed", "Refused", {"job_admission": "rejected"})
    journal.reject_submission(handle, refusal.info, attempt="attempt")
    assert JournaledJobs(journal.path).running(handle) is None


def test_a_stop_that_came_before_its_job_does_not_count(journal):
    handle = job_handle(job())
    journal.request_cancel(handle)
    assert JournaledJobs(journal.path).running(handle) is None


def test_another_request_under_the_name_of_a_sent_job_is_refused(journal):
    handle = journal.reserve_submission(job()).handle
    journal.begin_submission(handle, "attempt")
    with pytest.raises(ConflictError) as error:
        JournaledJobs(journal.path).running(job_handle(job(environment={"MODE": "other"})))
    assert error.value.code == "job_identity_conflict"


def test_the_jobs_of_several_journals_count_also_of_one_that_is_made_later(tmp_path):
    first, second = tmp_path / "plans" / "jobs.sqlite", tmp_path / "smoke" / "jobs.sqlite"
    jobs = JournaledJobs(first, second)
    requests = job("one"), job("two")
    assert [jobs.running(job_handle(request)) for request in requests] == [None, None]
    assert list(tmp_path.iterdir()) == []  # looking makes no journal
    for path, request in zip((second, first), requests):
        journal = JobJournal(path)
        journal.begin_submission(journal.reserve_submission(request).handle, "attempt")
        assert jobs.running(job_handle(request)) == request
    assert [jobs.running(job_handle(request)) for request in requests] == list(requests)


@pytest.mark.parametrize(
    "access,url",
    [
        (READ, "s3://bucket/khai/request.json"),
        (READ, f"{STORE}/khai/data/images/1.png"),
        (LIST, f"{STORE}/khai/data/"),
        (WRITE, "s3://bucket/khai/jobs/one/model.pth"),
        (WRITE, "s3://bucket/khai/log.txt"),
    ],
)
def test_a_worker_moves_what_its_job_names(access, url):
    require_object(job(), ObjectUrlRequest(request_id="url", job=job_handle(job()), url=url, access=access))


@pytest.mark.parametrize(
    "access,url",
    [
        (READ, "s3://bucket/khai/other.json"),  # another object
        (READ, "s3://bucket/khai/request.json.bak"),  # only the name begins the same
        (READ, "s3://other/khai/request.json"),  # another bucket
        (READ, f"{STORE}/khai/request.json"),  # another endpoint
        (READ, "s3://bucket/khai/data/images/1.png"),
        (READ, f"{STORE}/khai/database/1.png"),
        (READ, "s3://bucket/khai/log.txt"),  # an upload is not for reading
        (READ, "s3://bucket/khai/jobs/one/model.pth"),
        (WRITE, "s3://bucket/khai/request.json"),  # a download is not for writing
        (WRITE, f"{STORE}/khai/data/images/1.png"),
        (WRITE, "s3://bucket/khai/jobs/two/model.pth"),
        (LIST, "s3://bucket/khai/"),  # more than the Job names
        (LIST, "s3://bucket/"),
        (LIST, "s3://bucket/khai/jobs/one/"),  # an upload is not for listing
    ],
)
def test_a_worker_moves_nothing_else(access, url):
    asked = ObjectUrlRequest(request_id="url", job=job_handle(job()), url=url, access=access)
    with pytest.raises(ValidationError) as error:
        require_object(job(), asked)
    assert error.value.code == "object_not_in_job"
    assert url not in str(error.value)


def test_an_operation_gets_only_the_credentials_that_its_job_names():
    require_credential(job(credentials=("KHAI_KEY_ONE", "KHAI_KEY_TWO")), "KHAI_KEY_TWO")
    for request in (job(), job(credentials=("KHAI_KEY_ONE",)), replace(job(), container=None)):
        with pytest.raises(ValidationError) as error:
            require_credential(request, "KHAI_KEY_TWO")
        assert error.value.code == "credential_not_in_job"
