# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Project coordination persists stop/start intents before target effects."""

import asyncio
from dataclasses import replace

import pytest

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import ProjectKey, ProjectSpec, ProjectState, project_handle
from khai.core.contracts.jobs import (
    ContainerSpec,
    JobAdmission,
    JobAdmissionState,
    JobKey,
    JobSpec,
    JobState,
    job_handle,
)
from khai.core.contracts.scope import AccessScope
from khai.core.errors import ConflictError, NotFoundError, ProviderError, ValidationError
from khai.integrations.compute.controller import ComputeController
from khai.integrations.compute.journal import JobJournal, SubmissionState
from khai.integrations.compute.projects import ProjectJournal


class ProjectPlugin:
    """Target simulation records accepted effects before optionally losing replies."""

    def __init__(self, projects):
        self.projects = projects
        self.accepted = {}
        self.snapshots = {}
        self.jobs = {}
        self.calls = []
        self.starts = 0
        self.lookup_error = None
        self.prepare_error = None
        self.stop_error = None
        self.full = False  # a worker without room refuses a new Project before recording it

    async def lookup_project(self, key):
        self.calls.append("lookup_project")
        assert self.projects.lookup(key) is not None
        if self.lookup_error:
            raise self.lookup_error
        return self.accepted.get(key)

    async def prepare_project(self, spec):
        self.calls.append("prepare_project")
        handle = project_handle(spec)
        local = self.projects.load(handle)
        assert local.spec == spec
        if self.full and spec.key not in self.accepted:
            raise ConflictError("worker_project_capacity", "Close a Project before preparing another")
        if spec.key not in self.accepted:
            self.starts += 1
            self.accepted[spec.key] = handle
            self.snapshots[handle] = replace(
                local.snapshot, state=ProjectState.READY, container_id="container", version=1
            )
        if self.prepare_error:
            error, self.prepare_error = self.prepare_error, None
            raise error
        return handle

    async def get_project(self, handle):
        self.calls.append("get_project")
        if handle not in self.snapshots:
            raise NotFoundError("project_not_found", "Project is absent from this worker")
        return self.snapshots[handle]

    async def _stop(self, handle, kind):
        self.calls.append(kind)
        assert self.projects.load(handle).stop_kind == kind
        prior = self.snapshots[handle]
        self.snapshots[handle] = replace(prior, state=ProjectState.STOP_REQUESTED, version=prior.version + 1)
        if self.stop_error:
            raise self.stop_error
        return self.snapshots[handle]

    async def close_project(self, handle):
        return await self._stop(handle, "close")

    async def cancel_project(self, handle):
        return await self._stop(handle, "cancel")

    async def submit(self, spec):
        self.calls.append("submit")
        return job_handle(spec)

    async def lookup(self, key, submission_key):
        self.calls.append("lookup")
        return None

    async def get(self, handle):
        self.calls.append("get")
        return self.jobs[handle]

    async def admission(self, handle):
        if handle in self.jobs:
            return JobAdmission(handle=handle, state=JobAdmissionState.ACCEPTED)
        return None

    async def result(self, handle):
        raise AssertionError("Not used by Project controller tests")

    async def cancel(self, handle):
        raise AssertionError("Individual Job cancellation is unsupported")

    async def logs(self, handle, *, tail=100, max_bytes=65536):
        raise AssertionError("Not used by Project controller tests")

    async def progress(self, handle):
        raise AssertionError("Not used by Project controller tests")


@pytest.fixture
def setup(tmp_path):
    spec = ProjectSpec(
        key=ProjectKey(
            scope=AccessScope(user_id="user", workspace_id="workspace"),
            target_id="target",
            plan_id="plan",
            project_id="project",
        ),
        container=ContainerSpec(image="cv@sha256:" + "a" * 64, argv=("project-host", "--serve")),
    )
    journal = JobJournal(tmp_path / "jobs.sqlite")
    projects = ProjectJournal(tmp_path / "projects.sqlite")
    plugin = ProjectPlugin(projects)
    controller = ComputeController(
        scope=spec.key.scope, plugins={"target": plugin}, journal=journal, projects=projects
    )
    return controller, plugin, spec


def job_spec(project):
    return JobSpec(
        key=JobKey(
            scope=project.key.scope,
            target_id=project.key.target_id,
            execution=ExecutionRef(
                plan_id=project.key.plan_id,
                project_id=project.key.project_id,
                run_id="run",
                job_id="job",
            ),
        ),
        submission_key="submission",
        container=replace(project.container, argv=("operation",)),
    )


def test_preparation_persists_identity_before_target_effects_and_reuses_container(setup):
    controller, plugin, spec = setup

    async def scenario():
        first = await controller.prepare_project(spec)
        assert await controller.prepare_project(spec) == first
        assert await controller.lookup_project(spec.key) == first
        assert (await controller.get_project(first)).state is ProjectState.READY

    asyncio.run(scenario())
    assert plugin.starts == 1
    assert len(controller.projects.entries()) == 1


@pytest.mark.parametrize(
    "failure", [ProviderError("lost_reply", "No acknowledgement"), asyncio.CancelledError()]
)
def test_uncertain_preparation_recovers_the_accepted_project_without_new_container(setup, failure):
    controller, plugin, spec = setup
    plugin.prepare_error = failure

    async def scenario():
        with pytest.raises(type(failure)):
            await controller.prepare_project(spec)
        assert controller.projects.load(project_handle(spec)).spec == spec
        return await controller.prepare_project(spec)

    assert asyncio.run(scenario()) == project_handle(spec)
    assert plugin.starts == 1


def test_failed_lookup_does_not_become_absence_or_trigger_preparation(setup):
    controller, plugin, spec = setup
    plugin.lookup_error = ProviderError("target_unavailable", "Target unavailable")
    with pytest.raises(ProviderError):
        asyncio.run(controller.prepare_project(spec))
    assert plugin.calls == ["lookup_project"]
    assert controller.projects.load(project_handle(spec)).snapshot.state is ProjectState.STARTING


def test_conflicting_startup_configuration_fails_before_target_call(setup):
    controller, plugin, spec = setup
    asyncio.run(controller.prepare_project(spec))
    calls = list(plugin.calls)
    with pytest.raises(ConflictError):
        asyncio.run(
            controller.prepare_project(
                replace(spec, container=replace(spec.container, argv=("different-host",)))
            )
        )
    assert plugin.calls == calls


def test_scope_target_and_invalid_types_fail_before_journal_or_remote_effects(setup, monkeypatch):
    controller, plugin, spec = setup

    def forbidden(*args, **kwargs):
        raise AssertionError("Validation must precede journal access")

    for name in ("load", "lookup", "reserve", "request_stop"):
        monkeypatch.setattr(controller.projects, name, forbidden)
    keys = (
        replace(spec.key, target_id="missing"),
        replace(spec.key, scope=replace(spec.key.scope, user_id="other")),
        replace(spec.key, scope=replace(spec.key.scope, workspace_id="other")),
    )
    for key in keys:
        request = replace(spec, key=key)
        handle = project_handle(request)
        for method, argument in (
            (controller.prepare_project, request),
            (controller.lookup_project, key),
            (controller.get_project, handle),
            (controller.close_project, handle),
            (controller.cancel_project, handle),
        ):
            with pytest.raises(ValidationError):
                asyncio.run(method(argument))
    for method in (
        controller.prepare_project,
        controller.get_project,
        controller.close_project,
        controller.cancel_project,
    ):
        with pytest.raises(ValidationError):
            asyncio.run(method({}))
    assert plugin.calls == []


@pytest.mark.parametrize("state", [JobState.RUNNING, JobState.UNKNOWN])
def test_graceful_close_rejects_active_or_uncertain_jobs_without_stop_intent(setup, state):
    controller, plugin, spec = setup
    handle = asyncio.run(controller.prepare_project(spec))
    job = controller.journal.reserve(job_spec(spec))
    plugin.jobs[job.handle] = replace(job.snapshot, state=state, container_id="container", version=1)
    with pytest.raises(ConflictError) as error:
        asyncio.run(controller.close_project(handle))
    assert error.value.code == "project_has_active_job"
    assert controller.projects.load(handle).stop_kind is None
    assert "close" not in plugin.calls


def test_graceful_close_accepts_completed_jobs_and_persists_before_remote_stop(setup):
    controller, plugin, spec = setup
    handle = asyncio.run(controller.prepare_project(spec))
    job = controller.journal.reserve(job_spec(spec))
    plugin.jobs[job.handle] = replace(job.snapshot, state=JobState.SUCCEEDED, exit_code=0, version=1)
    snapshot = asyncio.run(controller.close_project(handle))
    assert snapshot.state is ProjectState.STOP_REQUESTED
    assert not snapshot.state.terminal
    assert controller.projects.load(handle).stop_kind == "close"


def test_lost_project_cancel_reply_blocks_new_jobs_locally_after_controller_recreation(setup):
    controller, plugin, spec = setup
    handle = asyncio.run(controller.prepare_project(spec))
    plugin.stop_error = ProviderError("lost_reply", "No acknowledgement")
    with pytest.raises(ProviderError):
        asyncio.run(controller.cancel_project(handle))
    assert controller.projects.load(handle).stop_kind == "cancel"
    controller = ComputeController(
        scope=spec.key.scope,
        plugins={"target": plugin},
        journal=controller.journal,
        projects=controller.projects,
    )
    calls = list(plugin.calls)
    with pytest.raises(ConflictError) as error:
        asyncio.run(controller.submit(job_spec(spec)))
    assert error.value.code == "project_stopping"
    assert plugin.calls == calls
    assert controller.journal.entries() == ()


@pytest.mark.parametrize("dispatched", [False, True])
def test_close_after_host_restart_accepts_unsubmitted_or_confirmed_rejected_jobs(
    setup, monkeypatch, dispatched
):
    controller, plugin, spec = setup
    handle = asyncio.run(controller.prepare_project(spec))
    request = job_spec(spec)
    if dispatched:

        async def reject(request):
            raise ConflictError(
                "project_profile_mismatch", "Profile differs", details={"job_admission": "rejected"}
            )

        monkeypatch.setattr(plugin, "submit", reject)
        with pytest.raises(ConflictError):
            asyncio.run(controller.submit(request))
    else:
        controller.journal.reserve_submission(request)
    restored = ComputeController(
        scope=spec.key.scope,
        plugins={"target": plugin},
        journal=JobJournal(controller.journal.path),
        projects=ProjectJournal(controller.projects.path),
    )
    assert asyncio.run(restored.close_project(handle)).state is ProjectState.STOP_REQUESTED
    assert restored.journal.load(job_handle(request)).submission_state is SubmissionState.REJECTED
    assert "get" not in plugin.calls
    assert plugin.jobs == {}


def test_close_never_treats_pending_delivery_absence_as_rejection(setup, monkeypatch):
    controller, plugin, spec = setup
    handle = asyncio.run(controller.prepare_project(spec))
    request = job_spec(spec)
    controller.journal.reserve_submission(request)
    controller.journal.begin_submission(job_handle(request), "in-flight")
    with pytest.raises(ConflictError) as error:
        asyncio.run(controller.close_project(handle))
    assert error.value.code == "project_has_active_job"
    assert controller.projects.load(handle).stop_kind is None
    assert controller.journal.load(job_handle(request)).submission_state is SubmissionState.ATTEMPTED
    assert "close" not in plugin.calls


def test_close_intent_can_escalate_to_cancel_but_cannot_downgrade(setup):
    controller, plugin, spec = setup
    handle = asyncio.run(controller.prepare_project(spec))
    asyncio.run(controller.close_project(handle))
    asyncio.run(controller.cancel_project(handle))
    assert controller.projects.load(handle).stop_kind == "cancel"
    asyncio.run(controller.close_project(handle))
    assert plugin.calls[-1] == "cancel"
    assert plugin.calls.count("close") == 1


def test_close_does_not_downgrade_concurrently_escalated_stop_intent(setup, monkeypatch):
    controller, plugin, spec = setup
    handle = asyncio.run(controller.prepare_project(spec))
    original = controller.projects.request_stop

    def concurrent_cancel(requested, kind):
        original(requested, "cancel")
        return original(requested, kind)

    monkeypatch.setattr(controller.projects, "request_stop", concurrent_cancel)
    asyncio.run(controller.close_project(handle))
    assert plugin.calls[-1] == "cancel"
    assert controller.projects.load(handle).stop_kind == "cancel"


def test_project_stop_intent_blocks_prepare_and_get_does_not_repeat_stop_effects(setup):
    controller, plugin, spec = setup
    handle = asyncio.run(controller.prepare_project(spec))
    asyncio.run(controller.cancel_project(handle))
    calls = list(plugin.calls)
    with pytest.raises(ConflictError):
        asyncio.run(controller.prepare_project(spec))
    assert plugin.calls == calls
    asyncio.run(controller.get_project(handle))
    assert plugin.calls[-1] == "get_project"
    assert plugin.calls.count("cancel") == 1


@pytest.mark.parametrize("method", ["get_project", "close_project", "cancel_project"])
def test_project_observation_must_match_exact_handle(setup, monkeypatch, method):
    controller, plugin, spec = setup
    handle = asyncio.run(controller.prepare_project(spec))

    async def wrong_identity(requested):
        return replace(plugin.snapshots[handle], handle=replace(handle, request_digest="b" * 64))

    monkeypatch.setattr(plugin, method, wrong_identity)
    with pytest.raises(ConflictError):
        asyncio.run(getattr(controller, method)(handle))
    assert controller.projects.load(handle).snapshot.handle == handle


@pytest.mark.parametrize("method", ["lookup_project", "prepare_project"])
def test_preparation_rejects_another_worker_identity(setup, monkeypatch, method):
    controller, plugin, spec = setup
    wrong = replace(project_handle(spec), request_digest="b" * 64)

    async def wrong_identity(argument):
        return wrong

    monkeypatch.setattr(plugin, method, wrong_identity)
    with pytest.raises(ConflictError):
        asyncio.run(controller.prepare_project(spec))
    assert controller.projects.load(project_handle(spec)).snapshot.state is ProjectState.STARTING


def test_stale_observation_is_ignored_but_same_version_conflict_is_rejected(setup):
    controller, plugin, spec = setup
    handle = asyncio.run(controller.prepare_project(spec))
    ready = plugin.snapshots[handle]
    plugin.snapshots[handle] = replace(ready, state=ProjectState.UNKNOWN, version=0)
    assert asyncio.run(controller.get_project(handle)) == ready
    plugin.snapshots[handle] = replace(ready, state=ProjectState.UNKNOWN)
    with pytest.raises(ConflictError):
        asyncio.run(controller.get_project(handle))
    assert controller.projects.load(handle).snapshot == ready


@pytest.mark.parametrize("state", [ProjectState.CLOSED, ProjectState.CANCELLED])
def test_terminal_project_is_cached_without_restarting_or_repeating_stop(setup, state):
    controller, plugin, spec = setup
    handle = asyncio.run(controller.prepare_project(spec))
    terminal = replace(plugin.snapshots[handle], state=state, version=2)
    plugin.snapshots[handle] = terminal
    assert asyncio.run(controller.get_project(handle)) == terminal
    calls = list(plugin.calls)
    assert asyncio.run(controller.prepare_project(spec)) == handle
    assert asyncio.run(controller.get_project(handle)) == terminal
    assert asyncio.run(controller.close_project(handle)) == terminal
    assert asyncio.run(controller.cancel_project(handle)) == terminal
    assert plugin.calls == calls


def test_constructor_rejects_invalid_project_store_and_nul_target_without_new_database(setup):
    controller, plugin, spec = setup
    with pytest.raises(ValidationError):
        ComputeController(
            scope=spec.key.scope, plugins={"target": plugin}, journal=controller.journal, projects={}
        )
    with pytest.raises(ValidationError):
        ComputeController(
            scope=spec.key.scope, plugins={"target\x00suffix": plugin}, journal=controller.journal
        )


def test_lookup_rejects_cross_kind_keys_before_journal_io(setup, monkeypatch):
    controller, plugin, spec = setup

    def forbidden(*args, **kwargs):
        raise AssertionError("Key validation must precede persistence access")

    monkeypatch.setattr(controller.projects, "lookup", forbidden)
    monkeypatch.setattr(controller.journal, "lookup", forbidden)
    with pytest.raises(ValidationError):
        asyncio.run(controller.lookup_project(job_spec(spec).key))
    with pytest.raises(ValidationError):
        asyncio.run(controller.lookup(spec.key, "submission"))
    with pytest.raises(ValidationError):
        asyncio.run(controller.lookup(job_spec(spec).key, "bad\x00submission"))


def test_failed_close_does_not_retire_reservations_before_stop_intent(setup):
    controller, plugin, spec = setup
    project = asyncio.run(controller.prepare_project(spec))
    reserved = controller.journal.reserve_submission(job_spec(spec))
    active_spec = replace(
        job_spec(spec),
        key=replace(job_spec(spec).key, execution=replace(job_spec(spec).key.execution, job_id="active")),
        submission_key="active-submission",
    )
    active = controller.journal.reserve(active_spec)
    plugin.jobs[active.handle] = replace(active.snapshot, state=JobState.RUNNING, version=1)
    with pytest.raises(ConflictError) as caught:
        asyncio.run(controller.close_project(project))
    assert caught.value.code == "project_has_active_job"
    assert controller.projects.load(project).stop_kind is None
    assert controller.journal.load(reserved.handle) == reserved
    assert "close" not in plugin.calls


def test_project_cancel_retires_only_reserved_jobs_after_persisting_intent(setup, monkeypatch):
    controller, plugin, spec = setup
    project = asyncio.run(controller.prepare_project(spec))
    reserved = controller.journal.reserve_submission(job_spec(spec))
    attempted_spec = replace(
        job_spec(spec),
        key=replace(job_spec(spec).key, execution=replace(job_spec(spec).key.execution, job_id="attempted")),
        submission_key="attempted-submission",
    )
    attempted = controller.journal.reserve_submission(attempted_spec)
    controller.journal.begin_submission(attempted.handle, "pending")
    original = controller.journal.reject_submission

    def assert_persisted_stop(handle, error, **kwargs):
        assert controller.projects.load(project).stop_kind == "cancel"
        return original(handle, error, **kwargs)

    monkeypatch.setattr(controller.journal, "reject_submission", assert_persisted_stop)
    plugin.stop_error = ProviderError("lost_reply", "Cannot confirm stop")
    with pytest.raises(ProviderError):
        asyncio.run(controller.cancel_project(project))
    retired = controller.journal.load(reserved.handle)
    assert retired.submission_state is SubmissionState.REJECTED
    assert retired.snapshot.error.code == "job_not_submitted"
    assert controller.journal.load(attempted.handle).submission_state is SubmissionState.ATTEMPTED
    assert asyncio.run(controller.get(attempted.handle)).state is JobState.UNKNOWN
    assert asyncio.run(controller.result(attempted.handle)) is None


def test_stopped_project_and_missing_admission_never_invent_a_job_rejection(setup):
    controller, plugin, spec = setup
    project = asyncio.run(controller.prepare_project(spec))
    pending = controller.journal.reserve_submission(job_spec(spec))
    controller.journal.begin_submission(pending.handle, "pending")
    asyncio.run(controller.cancel_project(project))
    stopped = replace(plugin.snapshots[project], state=ProjectState.CANCELLED, version=3)
    plugin.snapshots[project] = stopped
    assert asyncio.run(controller.get_project(project)) == stopped
    assert asyncio.run(controller.get(pending.handle)).state is JobState.UNKNOWN
    assert controller.journal.load(pending.handle).submission_state is SubmissionState.ATTEMPTED


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_controller_rejects_shared_job_project_database_files(setup, tmp_path, alias):
    controller, plugin, spec = setup
    path = controller.journal.path
    if alias != "same":
        path = tmp_path / f"{alias}.sqlite"
        if alias == "symlink":
            path.symlink_to(controller.journal.path)
        else:
            path.hardlink_to(controller.journal.path)
    shared = ProjectJournal(path)
    with pytest.raises(ValidationError) as caught:
        ComputeController(
            scope=spec.key.scope, plugins={"target": plugin}, journal=controller.journal, projects=shared
        )
    assert caught.value.code == "shared_compute_journal"


def test_stop_committed_before_late_reservation_leaves_no_job(setup, monkeypatch):
    from threading import Event

    controller, plugin, spec = setup
    project = asyncio.run(controller.prepare_project(spec))
    other = ComputeController(
        scope=spec.key.scope,
        plugins={"target": plugin},
        journal=JobJournal(controller.journal.path),
        projects=ProjectJournal(controller.projects.path),
    )
    entered, release = Event(), Event()
    original = controller.projects.guard_job_admission

    def delayed_guard(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(controller.projects, "guard_job_admission", delayed_guard)

    async def scenario():
        submitting = asyncio.create_task(controller.submit(job_spec(spec)))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            await other.cancel_project(project)
            assert controller.journal.entries() == ()
        finally:
            release.set()
        with pytest.raises(ConflictError) as caught:
            await submitting
        assert caught.value.code == "project_stopping"

    asyncio.run(scenario())
    assert controller.journal.entries() == ()
    assert "submit" not in plugin.calls


def test_stop_between_reservation_and_dispatch_is_rechecked_before_fencing(setup, monkeypatch):
    controller, plugin, spec = setup
    project = asyncio.run(controller.prepare_project(spec))
    other = ComputeController(
        scope=spec.key.scope,
        plugins={"target": plugin},
        journal=JobJournal(controller.journal.path),
        projects=ProjectJournal(controller.projects.path),
    )

    async def lookup_then_stop(key, submission_key):
        await other.cancel_project(project)
        return None

    monkeypatch.setattr(plugin, "lookup", lookup_then_stop)
    with pytest.raises(ConflictError) as caught:
        asyncio.run(controller.submit(job_spec(spec)))
    assert caught.value.code == "project_stopping"
    entry = controller.journal.load(job_handle(job_spec(spec)))
    assert entry.submission_state is SubmissionState.REJECTED
    assert entry.submission_attempt is None
    assert "submit" not in plugin.calls


def test_non_delivery_reset_after_project_stop_retires_the_new_reservation(setup, monkeypatch):
    from khai.integrations.compute.delivery import RequestNotSentError

    controller, plugin, spec = setup
    project = asyncio.run(controller.prepare_project(spec))
    other = ComputeController(
        scope=spec.key.scope,
        plugins={"target": plugin},
        journal=JobJournal(controller.journal.path),
        projects=ProjectJournal(controller.projects.path),
    )
    request = job_spec(spec)
    failure = RequestNotSentError("not_connected", "Request never entered the channel", retryable=True)

    async def stop_then_prove_not_sent(received):
        assert controller.journal.load(job_handle(received)).submission_state is SubmissionState.ATTEMPTED
        await other.cancel_project(project)
        assert controller.journal.load(job_handle(received)).submission_state is SubmissionState.ATTEMPTED
        raise failure

    monkeypatch.setattr(plugin, "submit", stop_then_prove_not_sent)
    with pytest.raises(RequestNotSentError) as caught:
        asyncio.run(controller.submit(request))
    assert caught.value is failure
    entry = controller.journal.load(job_handle(request))
    assert entry.submission_state is SubmissionState.REJECTED
    assert entry.submission_attempt is None
    assert entry.snapshot.error.code == "job_not_submitted"
    assert asyncio.run(controller.get(entry.handle)).state is JobState.FAILED


TIMINGS = {"ready_seconds": 5, "submit_seconds": 5, "poll_seconds": 0.01}


def ended(plugin, handle):
    """The worker reports the Project's container stopped."""
    prior = plugin.snapshots[handle]
    plugin.snapshots[handle] = replace(prior, state=ProjectState.CANCELLED, version=prior.version + 1)


def test_a_job_starts_in_the_first_generation_and_is_found_there(setup):
    controller, _, spec = setup
    job = job_spec(spec)

    async def scenario():
        assert await controller.find_job(job.key, job.submission_key) is None
        started = await controller.start_job(spec, job, **TIMINGS)
        assert (started.key.execution.project_id, started.submission_key) == ("project.1", "submission")
        assert await controller.find_job(job.key, job.submission_key) == started

    asyncio.run(scenario())


def test_after_its_project_ends_a_job_runs_in_the_next_generation_with_its_own_submission_key(setup):
    controller, plugin, spec = setup
    job = job_spec(spec)

    async def scenario():
        first = await controller.start_job(spec, job, **TIMINGS)
        await controller.cancel_generations(spec.key)
        ended(plugin, project_handle(replace(spec, key=replace(spec.key, project_id="project.1"))))
        again = replace(job, key=replace(job.key, execution=replace(job.key.execution, job_id="job-2")))
        second = await controller.start_job(spec, again, **TIMINGS)
        assert (second.key.execution.project_id, second.submission_key) == ("project.2", "submission.g2")
        assert await controller.find_job(job.key, job.submission_key) == first  # still found in gen 1

    asyncio.run(scenario())


def test_open_project_readies_the_open_generation_once_and_the_next_after_it_ends(setup):
    """A gear session opens its containers before any Job; a later Job runs in the one it opened."""
    controller, plugin, spec = setup
    ready = {key: value for key, value in TIMINGS.items() if key != "submit_seconds"}

    async def scenario():
        opened = await controller.open_project(spec, **ready)
        assert opened.key.project_id == "project.1"
        assert await controller.open_project(spec, **ready) == opened
        started = await controller.start_job(spec, job_spec(spec), **TIMINGS)
        assert started.key.execution.project_id == "project.1"
        await controller.cancel_generations(spec.key)
        ended(plugin, opened)
        assert (await controller.open_project(spec, **ready)).key.project_id == "project.2"

    asyncio.run(scenario())


def test_a_container_is_prepared_and_a_job_submitted_in_separate_calls(setup):
    """A caller that must not block while an image is pulled prepares first, and submits once it is ready."""
    controller, plugin, spec = setup
    job = job_spec(spec)
    waits = {"submit_seconds": 5, "poll_seconds": 0.01}

    async def scenario():
        assert await controller.newest_generation(spec.key) is None
        assert await controller.close_generations(spec.key) == ()
        first = await controller.prepare_open(spec)
        assert await controller.prepare_open(spec) == first
        assert (await controller.newest_generation(spec.key)).handle == first
        started = await controller.submit_open(job, **waits)
        assert (started.key.execution.project_id, started.submission_key) == ("project.1", "submission")
        running = controller.journal.load(started).snapshot
        plugin.jobs[started] = replace(running, state=JobState.RUNNING, version=1)
        # The Job still runs, so closing cancels, and the caller sees whether the stop is confirmed.
        (stopping,) = await controller.close_generations(spec.key)
        assert (stopping.handle, stopping.state.terminal) == (first, False)
        assert controller.projects.load(first).stop_kind == "cancel"
        ended(plugin, first)
        assert (await controller.prepare_open(spec)).key.project_id == "project.2"
        closed = [snapshot.handle for snapshot in await controller.close_generations(spec.key)]
        assert [controller.projects.load(handle).stop_kind for handle in closed] == ["cancel", "close"]

    asyncio.run(scenario())


def test_a_project_the_worker_refused_ends_failed_so_the_plans_others_are_still_stopped(setup):
    """A worker without room refuses a Project before recording it: its reservation must not block the
    plan's cleanup, which still stops the plan's open containers, nor the key's next generation."""
    controller, plugin, spec = setup
    ready = {key: value for key, value in TIMINGS.items() if key != "submit_seconds"}
    other = replace(spec, key=replace(spec.key, project_id="other"))

    async def scenario():
        opened = await controller.open_project(spec, **ready)
        plugin.full = True
        with pytest.raises(ConflictError):
            await controller.open_project(other, **ready)
        await controller.cancel_plan("plan")
        assert controller.projects.load(opened).stop_kind == "cancel"
        refused = await controller.lookup_project(replace(other.key, project_id="other.1"))
        snapshot = await controller.get_project(refused)
        assert (snapshot.state, snapshot.error.code) == (ProjectState.FAILED, "project_not_prepared")
        plugin.full = False
        assert (await controller.open_project(other, **ready)).key.project_id == "other.2"

    asyncio.run(scenario())


def test_a_project_the_worker_once_confirmed_is_not_failed_by_a_missing_record(setup):
    """Only a reservation the worker never confirmed can end on its absence: a confirmed one's
    disappearance stays an error to reconcile."""
    controller, plugin, spec = setup

    async def scenario():
        handle = await controller.prepare_project(spec)
        del plugin.snapshots[handle]
        with pytest.raises(NotFoundError):
            await controller.get_project(handle)
        assert controller.projects.load(handle).snapshot.state is ProjectState.READY

    asyncio.run(scenario())


def test_closing_and_cancelling_a_plan_stop_only_its_open_projects(setup):
    controller, plugin, spec = setup
    other_plan = replace(spec, key=replace(spec.key, plan_id="other-plan"))

    async def scenario():
        mine = await controller.prepare_project(spec)
        theirs = await controller.prepare_project(other_plan)
        await controller.close_plan("plan")
        assert controller.projects.load(mine).stop_kind == "close"
        assert controller.projects.load(theirs).stop_kind is None
        await controller.cancel_plan("other-plan")
        assert controller.projects.load(theirs).stop_kind == "cancel"

    asyncio.run(scenario())


def test_wait_project_ready_reports_each_state_until_ready(setup):
    controller, plugin, spec = setup
    seen = []

    async def scenario():
        handle = await controller.prepare_project(spec)
        ready = plugin.snapshots[handle]
        plugin.snapshots[handle] = replace(ready, state=ProjectState.STARTING, version=2)

        async def become_ready():
            await asyncio.sleep(0.05)
            plugin.snapshots[handle] = replace(ready, state=ProjectState.READY, version=3)

        task = asyncio.create_task(become_ready())
        snapshot = await controller.wait_project_ready(
            handle, timeout_seconds=5, poll_seconds=0.01, on_state=seen.append
        )
        await task
        return snapshot

    assert asyncio.run(scenario()).state is ProjectState.READY
    assert seen == [ProjectState.STARTING, ProjectState.READY]


def test_wait_project_ready_fails_for_an_ended_project_and_times_out_while_preparing(setup):
    controller, plugin, spec = setup

    async def scenario():
        handle = await controller.prepare_project(spec)
        ready = plugin.snapshots[handle]
        plugin.snapshots[handle] = replace(ready, state=ProjectState.STARTING, version=2)
        with pytest.raises(ProviderError) as timeout:
            await controller.wait_project_ready(handle, timeout_seconds=0.05, poll_seconds=0.01)
        assert (timeout.value.code, timeout.value.info.retryable) == ("project_ready_timeout", True)
        await controller.cancel_project(handle)
        with pytest.raises(ProviderError) as ended:
            await controller.wait_project_ready(handle, timeout_seconds=5, poll_seconds=0.01)
        return ended.value

    error = asyncio.run(scenario())
    assert error.code == "project_not_ready"
    assert error.info.details == {"state": "stop_requested", "error": "-"}


def test_a_failed_image_pull_ends_the_wait_at_once_and_says_why(setup, monkeypatch):
    """The worker leaves the Project in ``pulling`` with an error and pulls again only when it is asked to
    prepare it again, so waiting on would only end at the timeout."""
    controller, plugin, spec = setup

    prepare = plugin.prepare_project
    failed_pull = ProviderError(
        "image_pull_failed", "Project preparation failed", {"cause_code": "registry_login_required"}
    )

    async def fail_the_pull(project):
        handle = await prepare(project)
        plugin.snapshots[handle] = replace(
            plugin.snapshots[handle], state=ProjectState.PULLING, container_id=None, error=failed_pull.info
        )
        return handle

    monkeypatch.setattr(plugin, "prepare_project", fail_the_pull)

    async def scenario():
        handle = await controller.prepare_project(spec)
        with pytest.raises(ProviderError) as error:
            await asyncio.wait_for(
                controller.wait_project_ready(handle, timeout_seconds=60, poll_seconds=0.01), 5
            )
        return error.value

    error = asyncio.run(scenario())
    assert error.code == "project_not_ready"
    assert error.info.details == {
        "state": "pulling",
        "error": "image_pull_failed",
        "cause": "registry_login_required",
    }
    assert "registry_login_required" in error.info.message


def test_submit_when_dispatched_asks_again_only_while_the_request_was_not_sent(setup, monkeypatch):
    from khai.integrations.compute.delivery import RequestNotSentError

    controller, plugin, spec = setup
    accept = plugin.submit
    refusals = [RequestNotSentError("worker_busy", "busy")] * 2

    async def busy_then_accept(job):
        if refusals:
            raise refusals.pop()
        return await accept(job)

    monkeypatch.setattr(plugin, "submit", busy_then_accept)
    job = job_spec(spec)

    async def scenario():
        await controller.prepare_project(spec)
        return await controller.submit_when_dispatched(job, timeout_seconds=5, poll_seconds=0.01)

    assert asyncio.run(scenario()) == job_handle(job)
    assert refusals == []


def test_submit_when_dispatched_raises_other_errors_and_gives_up_at_its_deadline(setup, monkeypatch):
    from khai.integrations.compute.delivery import RequestNotSentError

    controller, plugin, spec = setup
    job = job_spec(spec)

    async def refuse(job):
        raise RequestNotSentError("worker_busy", "busy")

    async def scenario():
        await controller.prepare_project(spec)
        monkeypatch.setattr(plugin, "submit", refuse)
        with pytest.raises(RequestNotSentError):
            await controller.submit_when_dispatched(job, timeout_seconds=0.05, poll_seconds=0.01)
        rejected = ProviderError("bad_image", "no", {"job_admission": "rejected"})

        async def reject(job):
            raise rejected

        monkeypatch.setattr(plugin, "submit", reject)
        with pytest.raises(ProviderError) as raised:
            await controller.submit_when_dispatched(job, timeout_seconds=5, poll_seconds=0.01)
        return raised.value

    assert asyncio.run(scenario()).code == "bad_image"


def test_session_usage_includes_all_images_and_generations_but_excludes_other_plans(setup):
    controller, plugin, spec = setup

    async def scenario():
        owners = []
        for name, plan, seconds, state in [
            ("project.image", "plan", 2.0, ProjectState.CLOSED),
            ("project.image.2", "plan", 7.0, ProjectState.RUNNING),
            ("project.other-image", "plan", 11.0, ProjectState.CLOSED),
            ("project2.image", "plan", 100.0, ProjectState.RUNNING),
            ("project.image", "another-plan", 1000.0, ProjectState.RUNNING),
        ]:
            owner = await controller.prepare_project(
                replace(spec, key=replace(spec.key, project_id=name, plan_id=plan))
            )
            plugin.snapshots[owner] = replace(
                plugin.snapshots[owner], version=2, state=state, execution_seconds=seconds
            )
            owners.append(owner)
        assert await controller.execution_usage("plan", "project") == 20.0
        assert not await controller.execution_settled("plan", "project")
        owner = owners[1]
        plugin.snapshots[owner] = replace(plugin.snapshots[owner], state=ProjectState.CLOSED, version=3)
        assert await controller.execution_settled("plan", "project")
        assert await controller.execution_usage("plan", "project") == 20.0  # repeat reads never double charge

    asyncio.run(scenario())


def test_a_workers_controller_counts_and_stops_only_the_plans_projects_on_its_worker(setup):
    """Every worker's controller reads one journal (the gateway's), and a plan's rounds may run on several
    workers: each controller counts, settles and stops the plan's Projects on its own worker, and never
    fails over those on another."""
    controller, plugin, spec = setup
    elsewhere = ProjectPlugin(controller.projects)
    second = ComputeController(
        scope=spec.key.scope,
        plugins={"target-2": elsewhere},
        journal=controller.journal,
        projects=controller.projects,
    )

    async def scenario():
        here = await controller.prepare_project(spec)
        there = await second.prepare_project(replace(spec, key=replace(spec.key, target_id="target-2")))
        for owner, handle, seconds in ((plugin, here, 30.0), (elsewhere, there, 12.0)):
            owner.snapshots[handle] = replace(
                owner.snapshots[handle], version=2, state=ProjectState.RUNNING, execution_seconds=seconds
            )
        assert await controller.execution_usage("plan", "project") == 30.0
        assert await second.execution_usage("plan", "project") == 12.0

        elsewhere.snapshots[there] = replace(
            elsewhere.snapshots[there], version=3, state=ProjectState.CLOSED
        )
        assert await second.execution_settled("plan", "project")
        assert not await controller.execution_settled("plan", "project")

        again = await second.prepare_project(
            replace(spec, key=replace(spec.key, target_id="target-2", project_id="project.2"))
        )
        await second.cancel_plan("plan")
        assert controller.projects.load(again).stop_kind == "cancel"
        assert controller.projects.load(here).stop_kind is None
        await controller.close_plan("plan")
        assert controller.projects.load(here).stop_kind == "close"

    asyncio.run(scenario())
