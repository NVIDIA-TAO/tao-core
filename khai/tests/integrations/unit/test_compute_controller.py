# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Controller effects require persisted scoped identity and verified worker evidence."""

import asyncio
from dataclasses import replace

import pytest

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.jobs import (
    BindMount,
    ContainerSpec,
    JobAdmission,
    JobAdmissionState,
    JobKey,
    JobLogs,
    JobResult,
    JobSnapshot,
    JobSpec,
    JobState,
    job_handle,
)
from khai.core.contracts.scope import AccessScope
from khai.core.errors import CapabilityError, ConflictError, ProviderError, ValidationError
from khai.integrations.compute.controller import ComputeController
from khai.integrations.compute.delivery import (
    RequestNotAdmittedError,
    RequestNotSentCancelled,
    RequestNotSentError,
)
from khai.integrations.compute.journal import JobJournal, SubmissionState


@pytest.fixture
def spec():
    return JobSpec(
        key=JobKey(
            scope=AccessScope(user_id="user", workspace_id="workspace"),
            target_id="target",
            execution=ExecutionRef(plan_id="plan", project_id="project", run_id="run", job_id="job"),
        ),
        submission_key="submission",
        container=ContainerSpec(image="cv@sha256:" + "a" * 64, argv=("operation",)),
    )


class FakePlugin:
    """A durable target simulation with explicit faults, not a real container provider."""

    def __init__(self, journal):
        self.journal = journal
        self.accepted = {}
        self.snapshots = {}
        self.results = {}
        self.calls = []
        self.launches = 0
        self.lookup_error = None
        self.failure_after_accept = None
        self.cancel_error = None
        self.line = None  # what the operation says about how far it is

    async def prepare_project(self, spec):
        raise NotImplementedError("Not exercised by controller Job tests")

    async def lookup_project(self, key):
        raise NotImplementedError("Not exercised by controller Job tests")

    async def get_project(self, handle):
        raise NotImplementedError("Not exercised by controller Job tests")

    async def close_project(self, handle):
        raise NotImplementedError("Not exercised by controller Job tests")

    async def cancel_project(self, handle):
        raise NotImplementedError("Not exercised by controller Job tests")

    async def lookup(self, key, submission_key):
        self.calls.append("lookup")
        assert self.journal.lookup(key, submission_key) is not None
        if self.lookup_error is not None:
            raise self.lookup_error
        return self.accepted.get(submission_key)

    async def submit(self, spec):
        self.calls.append("submit")
        expected = job_handle(spec)
        assert self.journal.load(expected).spec == spec
        if spec.submission_key not in self.accepted:
            self.launches += 1
            self.accepted[spec.submission_key] = expected
            self.snapshots[spec.submission_key] = JobSnapshot(
                handle=expected,
                state=JobState.RUNNING,
                version=1,
                created_at="2026-10-23T00:00:00Z",
                updated_at="2026-10-23T00:00:01Z",
                container_id="container",
            )
        if self.failure_after_accept is not None:
            failure = self.failure_after_accept
            self.failure_after_accept = None
            raise failure
        return self.accepted[spec.submission_key]

    async def get(self, handle):
        self.calls.append("get")
        return self.snapshots[handle.submission_key]

    async def admission(self, handle):
        self.calls.append("admission")
        accepted = self.accepted.get(handle.submission_key)
        if accepted is None:
            return None
        return JobAdmission(handle=accepted, state=JobAdmissionState.ACCEPTED)

    async def result(self, handle):
        self.calls.append("result")
        return self.results.get(handle.submission_key)

    async def cancel(self, handle):
        self.calls.append("cancel")
        entry = self.journal.load(handle)
        assert entry.cancel_intent, "The intent is saved before the worker is asked"
        assert entry.spec.container.cancel_file is not None, "A Job that cannot end by itself is refused"
        if self.cancel_error is not None:
            raise self.cancel_error
        now = self.snapshots[handle.submission_key]
        asked = replace(now, version=now.version + 1, cancel_requested=True)
        self.snapshots[handle.submission_key] = asked
        return asked

    async def logs(self, handle, *, tail=100, max_bytes=65536):
        self.calls.append("logs")
        return JobLogs(handle=handle, text="")

    async def progress(self, handle):
        self.calls.append("progress")
        return self.line


@pytest.fixture
def setup(tmp_path, spec):
    journal = JobJournal(tmp_path / "controller.sqlite")
    plugin = FakePlugin(journal)
    controller = ComputeController(scope=spec.key.scope, plugins={"target": plugin}, journal=journal)
    return controller, plugin, journal


def test_submission_persists_before_plugin_calls_and_recovers_without_duplicate_launch(setup, spec):
    controller, plugin, journal = setup

    async def scenario():
        first = await controller.submit(spec)
        assert await controller.submit(spec) == first
        assert await controller.lookup(spec.key, spec.submission_key) == first
        assert (await controller.get(first)).state is JobState.RUNNING
        return first

    handle = asyncio.run(scenario())
    assert plugin.launches == 1
    assert journal.load(handle).snapshot.state is JobState.RUNNING


@pytest.mark.parametrize(
    "failure", [ProviderError("lost_reply", "Acknowledgement unavailable"), asyncio.CancelledError()]
)
def test_lost_acknowledgement_and_caller_cancellation_reconcile_existing_work(setup, spec, failure):
    controller, plugin, journal = setup
    plugin.failure_after_accept = failure

    async def scenario():
        with pytest.raises(type(failure)):
            await controller.submit(spec)
        assert journal.load(job_handle(spec)).spec == spec
        return await controller.submit(spec)

    assert asyncio.run(scenario()) == job_handle(spec)
    assert plugin.launches == 1
    assert plugin.calls.count("submit") == 1


def test_unavailable_lookup_never_becomes_absent_or_triggers_submission(setup, spec):
    controller, plugin, journal = setup
    plugin.lookup_error = ProviderError("target_unavailable", "Target unavailable", retryable=True)
    with pytest.raises(ProviderError):
        asyncio.run(controller.submit(spec))
    assert plugin.calls == ["lookup"]
    assert journal.load(job_handle(spec)).snapshot.state is JobState.SUBMITTED


def test_concurrent_identical_submissions_do_not_create_distinct_execution(setup, spec):
    controller, plugin, journal = setup

    async def scenario():
        return await asyncio.gather(*(controller.submit(spec) for _ in range(8)))

    assert all(handle == job_handle(spec) for handle in asyncio.run(scenario()))
    assert plugin.launches == 1 and len(journal.entries()) == 1


def test_conflicting_submission_never_reaches_the_plugin(setup, spec):
    controller, plugin, journal = setup
    asyncio.run(controller.submit(spec))
    calls = list(plugin.calls)
    with pytest.raises(ConflictError):
        asyncio.run(controller.submit(replace(spec, container=replace(spec.container, argv=("other",)))))
    assert plugin.calls == calls
    assert journal.load(job_handle(spec)).spec == spec


def test_scope_target_and_invalid_types_fail_before_local_or_remote_io(setup, spec, monkeypatch):
    controller, plugin, journal = setup

    def forbidden(*args, **kwargs):
        raise AssertionError("Validation must precede journal I/O")

    for name in ("load", "reserve", "lookup"):
        monkeypatch.setattr(journal, name, forbidden)
    foreign_keys = (
        replace(spec.key, scope=replace(spec.key.scope, user_id="other")),
        replace(spec.key, scope=replace(spec.key.scope, workspace_id="other")),
        replace(spec.key, target_id="unconfigured"),
    )
    for key in foreign_keys:
        request = replace(spec, key=key)
        handle = job_handle(request)
        calls = (
            controller.submit(request),
            controller.lookup(key, request.submission_key),
            controller.get(handle),
            controller.result(handle),
            controller.cancel(handle),
            controller.logs(handle),
            controller.progress(handle),
        )
        for call in calls:
            with pytest.raises(ValidationError):
                asyncio.run(call)
    for call in (
        controller.submit({}),
        controller.get({}),
        controller.cancel({}),
        controller.result({}),
    ):
        with pytest.raises(ValidationError):
            asyncio.run(call)
    assert plugin.calls == []


def stoppable(spec):
    """The Job, with an operation that ends by itself once the file ``cancel`` is there."""
    work = BindMount(source="/srv/one", target="/work", read_only=False)
    return replace(spec, container=replace(spec.container, mounts=(work,), cancel_file="/work/cancel"))


def test_a_job_is_asked_to_end_once_the_intent_is_saved_and_ends_later(setup, spec):
    controller, plugin, journal = setup

    async def scenario():
        handle = await controller.submit(stoppable(spec))
        asked = await controller.cancel(handle)
        assert (asked.state, asked.cancel_requested) == (JobState.RUNNING, True)
        assert journal.load(handle).snapshot == asked
        key = handle.submission_key
        over = replace(asked, state=JobState.CANCELLED, exit_code=10, version=asked.version + 1)
        plugin.snapshots[key] = over
        ended = await controller.get(handle)
        assert (ended.state, ended.exit_code) == (JobState.CANCELLED, 10)
        calls = list(plugin.calls)
        assert await controller.cancel(handle) == ended  # there is nothing to end any more
        assert plugin.calls == calls

    asyncio.run(scenario())


def test_the_intent_to_end_a_job_stays_when_the_worker_does_not_answer(setup, spec):
    controller, plugin, journal = setup
    handle = asyncio.run(controller.submit(stoppable(spec)))
    plugin.cancel_error = ProviderError("target_unavailable", "Target unavailable", retryable=True)
    with pytest.raises(ProviderError):
        asyncio.run(controller.cancel(handle))
    entry = journal.load(handle)
    assert entry.cancel_intent and entry.snapshot.state is JobState.SUBMITTED
    plugin.cancel_error = None
    assert asyncio.run(controller.cancel(handle)).cancel_requested


@pytest.mark.parametrize("line", [None, '{"step": 3}'])
def test_progress_is_asked_of_the_worker_each_time_and_not_saved(setup, spec, line):
    controller, plugin, journal = setup
    handle = asyncio.run(controller.submit(spec))
    entry, plugin.line = journal.load(handle), line
    assert [asyncio.run(controller.progress(handle)) for _ in range(2)] == [line, line]
    assert plugin.calls[-2:] == ["progress", "progress"]
    assert journal.load(handle) == entry


def test_progress_that_is_not_text_is_refused(setup, spec):
    controller, plugin, _ = setup
    handle = asyncio.run(controller.submit(spec))
    plugin.line = {"step": 3}
    with pytest.raises(ProviderError) as failure:
        asyncio.run(controller.progress(handle))
    assert failure.value.code == "invalid_worker_progress"


def test_a_job_that_cannot_end_by_itself_is_refused_without_any_state_or_remote_change(setup, spec):
    controller, plugin, journal = setup
    handle = asyncio.run(controller.submit(spec))
    original = journal.load(handle)
    calls = list(plugin.calls)
    with pytest.raises(CapabilityError) as failure:
        asyncio.run(controller.cancel(handle))
    assert failure.value.code == "job_cancel_unsupported"
    assert journal.load(handle) == original
    assert plugin.calls == calls


def test_persisted_stop_intent_blocks_submission_without_launching_or_cancelling(setup, spec):
    controller, plugin, journal = setup
    journal.request_cancel(job_handle(spec))
    with pytest.raises(ConflictError) as failure:
        asyncio.run(controller.submit(spec))
    assert failure.value.code == "job_stop_pending"
    assert plugin.calls == []


def test_wrong_worker_identity_is_rejected_for_submit_admission_and_get(setup, spec, monkeypatch):
    controller, plugin, journal = setup
    wrong = replace(job_handle(spec), request_digest="f" * 64)

    async def wrong_submit(request):
        return wrong

    monkeypatch.setattr(plugin, "submit", wrong_submit)
    with pytest.raises(ConflictError):
        asyncio.run(controller.submit(spec))

    async def wrong_admission(handle):
        return JobAdmission(handle=wrong, state=JobAdmissionState.ACCEPTED)

    monkeypatch.setattr(plugin, "admission", wrong_admission)
    with pytest.raises(ConflictError):
        asyncio.run(controller.submit(spec))

    async def wrong_get(handle):
        return replace(journal.load(handle).snapshot, handle=wrong)

    async def correct_admission(handle):
        return JobAdmission(handle=handle, state=JobAdmissionState.ACCEPTED)

    monkeypatch.setattr(plugin, "admission", correct_admission)
    monkeypatch.setattr(plugin, "get", wrong_get)
    with pytest.raises(ConflictError):
        asyncio.run(controller.get(job_handle(spec)))
    assert journal.load(job_handle(spec)).snapshot.state is JobState.SUBMITTED


def test_terminal_status_is_cached_and_replayed_without_remote_restart(setup, spec):
    controller, plugin, journal = setup
    handle = asyncio.run(controller.submit(spec))
    terminal = replace(
        plugin.snapshots[spec.submission_key], state=JobState.SUCCEEDED, exit_code=0, version=2
    )
    plugin.snapshots[spec.submission_key] = terminal
    assert asyncio.run(controller.get(handle)) == terminal
    calls = list(plugin.calls)
    assert asyncio.run(controller.get(handle)) == terminal
    assert asyncio.run(controller.submit(spec)) == handle
    assert plugin.calls == calls
    assert journal.load(handle).snapshot == terminal


def test_result_cross_checks_identity_and_terminal_evidence(setup, spec):
    controller, plugin, journal = setup
    handle = asyncio.run(controller.submit(spec))
    assert asyncio.run(controller.result(handle)) is None
    result = JobResult(handle=handle, state=JobState.SUCCEEDED, exit_code=0)
    plugin.results[spec.submission_key] = result
    with pytest.raises(ConflictError):
        asyncio.run(controller.result(handle))
    plugin.snapshots[spec.submission_key] = replace(
        plugin.snapshots[spec.submission_key],
        state=JobState.SUCCEEDED,
        exit_code=0,
        version=2,
    )
    assert asyncio.run(controller.result(handle)) == result
    plugin.results[spec.submission_key] = replace(
        result, handle=replace(handle, request_digest="f" * 64)
    )
    with pytest.raises(ConflictError):
        asyncio.run(controller.result(handle))
    plugin.results[spec.submission_key] = None
    with pytest.raises(ConflictError) as failure:
        asyncio.run(controller.result(handle))
    assert failure.value.code == "worker_result_missing"


def test_result_can_reconcile_completion_between_status_and_result_calls(setup, spec, monkeypatch):
    controller, plugin, journal = setup
    handle = asyncio.run(controller.submit(spec))
    result = JobResult(handle=handle, state=JobState.SUCCEEDED, exit_code=0)

    async def complete_on_result(requested):
        plugin.snapshots[spec.submission_key] = replace(
            plugin.snapshots[spec.submission_key],
            state=JobState.SUCCEEDED,
            exit_code=0,
            version=2,
        )
        return result

    monkeypatch.setattr(plugin, "result", complete_on_result)
    assert asyncio.run(controller.result(handle)) == result


@pytest.mark.parametrize("method", ["get", "result", "logs"])
def test_invalid_worker_response_is_a_typed_error(setup, spec, monkeypatch, method):
    controller, plugin, journal = setup
    handle = asyncio.run(controller.submit(spec))

    async def malformed(*args, **kwargs):
        return {"unexpected": "response"}

    monkeypatch.setattr(plugin, method, malformed)
    with pytest.raises(ProviderError):
        asyncio.run(getattr(controller, method)(handle))


@pytest.mark.parametrize(
    "text,tail,max_bytes",
    [("漢字", 1, 5), ("line1\nline2\n", 1, 100), ("output", 0, 100), ("\ud800", 1, 10)],
)
def test_worker_log_output_cannot_exceed_requested_bytes_or_lines(
    setup, spec, monkeypatch, text, tail, max_bytes
):
    controller, plugin, journal = setup
    handle = asyncio.run(controller.submit(spec))

    async def logs(*args, **kwargs):
        return JobLogs(handle=handle, text=text)

    monkeypatch.setattr(plugin, "logs", logs)
    with pytest.raises(ProviderError):
        asyncio.run(controller.logs(handle, tail=tail, max_bytes=max_bytes))


def test_valid_unicode_logs_preserve_loss_markers(setup, spec, monkeypatch):
    controller, plugin, journal = setup
    handle = asyncio.run(controller.submit(spec))
    expected = JobLogs(handle=handle, text="漢字", incomplete=True, truncated=True)

    async def logs(*args, **kwargs):
        return expected

    monkeypatch.setattr(plugin, "logs", logs)
    assert asyncio.run(controller.logs(handle, tail=1, max_bytes=6)) == expected


@pytest.mark.parametrize("plugins", [None, {}, {"target": object()}, {"": object()}, []])
def test_invalid_plugin_configuration_is_rejected(setup, spec, plugins):
    controller, plugin, journal = setup
    with pytest.raises(ValidationError):
        ComputeController(scope=spec.key.scope, plugins=plugins, journal=journal)


def test_confirmed_rejection_is_recoverable_without_worker_job_record(setup, spec, monkeypatch):
    controller, plugin, journal = setup
    rejection = ConflictError(
        "project_profile_mismatch", "Job profile differs", details={"job_admission": "rejected"}
    )

    async def reject(request):
        plugin.calls.append("submit")
        assert journal.load(job_handle(request)).submission_state is SubmissionState.ATTEMPTED
        raise rejection

    monkeypatch.setattr(plugin, "submit", reject)
    with pytest.raises(ConflictError):
        asyncio.run(controller.submit(spec))
    restored = ComputeController(
        scope=spec.key.scope, plugins={"target": plugin}, journal=JobJournal(journal.path)
    )
    handle = job_handle(spec)
    calls = list(plugin.calls)
    assert asyncio.run(restored.lookup(spec.key, spec.submission_key)) is None
    with pytest.raises(ConflictError) as replayed:
        asyncio.run(restored.submit(spec))
    assert replayed.value.info == rejection.info
    assert asyncio.run(restored.get(handle)).error == rejection.info
    assert asyncio.run(restored.result(handle)) == JobResult(
        handle=handle, state=JobState.FAILED, error=rejection.info
    )
    assert asyncio.run(restored.logs(handle)).text == ""
    assert journal.load(handle).submission_state is SubmissionState.REJECTED
    assert plugin.calls == calls
    assert plugin.launches == 0


@pytest.mark.parametrize(
    "failure",
    [
        ConflictError("job_busy", "Worker busy"),
        ProviderError("lost_reply", "No acknowledgement"),
        asyncio.CancelledError(),
    ],
)
def test_absence_after_ambiguous_delivery_never_authorizes_retry(setup, spec, monkeypatch, failure):
    controller, plugin, journal = setup

    async def uncertain(request):
        plugin.calls.append("submit")
        raise failure

    monkeypatch.setattr(plugin, "submit", uncertain)
    with pytest.raises(type(failure)):
        asyncio.run(controller.submit(spec))
    restored = ComputeController(
        scope=spec.key.scope, plugins={"target": plugin}, journal=JobJournal(journal.path)
    )
    for call in (
        restored.submit(spec),
        restored.lookup(spec.key, spec.submission_key),
    ):
        with pytest.raises(ConflictError) as error:
            asyncio.run(call)
        assert error.value.code == "job_submission_unknown"
    prior = journal.load(job_handle(spec))
    snapshot = asyncio.run(restored.get(job_handle(spec)))
    assert snapshot.state is JobState.UNKNOWN
    assert snapshot.error.code == "job_submission_unknown"
    assert asyncio.run(restored.result(job_handle(spec))) is None
    assert journal.load(job_handle(spec)) == prior
    assert plugin.calls.count("submit") == 1
    assert journal.load(job_handle(spec)).submission_state is SubmissionState.UNKNOWN


def test_crash_after_persisted_attempt_requires_reconciliation(setup, spec):
    controller, plugin, journal = setup
    handle = journal.reserve_submission(spec).handle
    journal.begin_submission(handle, "crashed-before-acknowledgement")
    with pytest.raises(ConflictError) as error:
        asyncio.run(controller.submit(spec))
    assert error.value.code == "job_submission_unknown"
    assert "submit" not in plugin.calls


def test_lookup_error_marker_does_not_reject_an_unattempted_job(setup, spec):
    controller, plugin, journal = setup
    plugin.lookup_error = ConflictError("job_busy", "Busy", details={"job_admission": "rejected"})
    with pytest.raises(ConflictError):
        asyncio.run(controller.submit(spec))
    assert journal.load(job_handle(spec)).submission_state is SubmissionState.RESERVED
    assert asyncio.run(controller.lookup(spec.key, spec.submission_key)) is None


def test_other_controller_cannot_resubmit_while_first_delivery_is_in_flight(setup, spec, monkeypatch):
    controller, plugin, journal = setup
    other = ComputeController(
        scope=spec.key.scope, plugins={"target": plugin}, journal=JobJournal(journal.path)
    )
    original = plugin.submit

    async def scenario():
        pending, release = asyncio.Event(), asyncio.Event()

        async def delayed(request):
            pending.set()
            await release.wait()
            return await original(request)

        monkeypatch.setattr(plugin, "submit", delayed)
        first = asyncio.create_task(controller.submit(spec))
        await pending.wait()
        try:
            with pytest.raises(ConflictError) as error:
                await other.submit(spec)
            assert error.value.code == "job_submission_unknown"
            assert journal.load(job_handle(spec)).submission_state is SubmissionState.ATTEMPTED
        finally:
            release.set()
        assert await first == job_handle(spec)
        assert await other.submit(spec) == job_handle(spec)

    asyncio.run(scenario())
    assert plugin.launches == 1
    assert plugin.calls.count("submit") == 1
    assert controller._submissions == {}


@pytest.mark.parametrize(
    "failure",
    [
        RequestNotSentError("not_connected", "Worker is disconnected"),
        RequestNotSentCancelled(),
        RequestNotAdmittedError("worker_request_limit", "Busy", retryable=True),
    ],
)
def test_proven_non_delivery_can_retry_same_job_after_controller_restart(
    setup, spec, monkeypatch, failure
):
    controller, plugin, journal = setup
    original = plugin.submit

    async def not_sent(request):
        assert journal.load(job_handle(request)).submission_state is SubmissionState.ATTEMPTED
        raise failure

    monkeypatch.setattr(plugin, "submit", not_sent)
    with pytest.raises(type(failure)) as caught:
        asyncio.run(controller.submit(spec))
    assert caught.value is failure
    handle = job_handle(spec)
    assert journal.load(handle).submission_state is SubmissionState.RESERVED
    assert journal.load(handle).submission_attempt is None
    monkeypatch.setattr(plugin, "submit", original)
    restored = ComputeController(
        scope=spec.key.scope, plugins={"target": plugin}, journal=JobJournal(journal.path)
    )
    assert asyncio.run(restored.submit(spec)) == handle
    assert plugin.launches == 1
    assert asyncio.run(restored.admission(handle)).state is JobAdmissionState.ACCEPTED


def test_worker_receipt_recovers_rejection_after_lost_submit_reply(setup, spec, tmp_path, monkeypatch):
    controller, plugin, journal = setup
    worker_journal = JobJournal(tmp_path / "worker.sqlite")
    rejection = ConflictError("project_busy", "Project has an active Job").info

    async def lose_rejection(request):
        worker_journal.reject_worker_submission(request, rejection)
        raise ProviderError("connection_lost", "Reply unavailable")

    async def worker_admission(handle):
        return worker_journal.worker_admission(handle)

    monkeypatch.setattr(plugin, "submit", lose_rejection)
    monkeypatch.setattr(plugin, "admission", worker_admission)
    with pytest.raises(ProviderError):
        asyncio.run(controller.submit(spec))
    handle = job_handle(spec)
    assert journal.load(handle).submission_state is SubmissionState.UNKNOWN
    restored = ComputeController(
        scope=spec.key.scope, plugins={"target": plugin}, journal=JobJournal(journal.path)
    )
    # The first replay reconciles UNKNOWN; subsequent replays use the cached
    # rejection. Neither may return an accepted-looking JobHandle.
    for _ in range(2):
        with pytest.raises(ConflictError) as replayed:
            asyncio.run(restored.submit(spec))
        assert replayed.value.info == rejection
    assert asyncio.run(restored.get(handle)).error == rejection
    assert asyncio.run(restored.result(handle)) == JobResult(
        handle=handle, state=JobState.FAILED, error=rejection
    )
    assert asyncio.run(restored.lookup(spec.key, spec.submission_key)) is None
    assert asyncio.run(restored.admission(handle)).state is JobAdmissionState.REJECTED
    assert journal.load(handle).submission_state is SubmissionState.REJECTED
    assert plugin.launches == 0


def test_admission_receipt_must_bind_exact_job_before_resolving_unknown(setup, spec, monkeypatch):
    controller, plugin, journal = setup
    handle = journal.reserve_submission(spec).handle
    journal.begin_submission(handle, "attempt")

    async def wrong_admission(requested):
        return JobAdmission(
            handle=replace(handle, request_digest="b" * 64), state=JobAdmissionState.ACCEPTED
        )

    monkeypatch.setattr(plugin, "admission", wrong_admission)
    with pytest.raises(ConflictError) as caught:
        asyncio.run(controller.get(handle))
    assert caught.value.code == "worker_identity_mismatch"
    assert journal.load(handle).submission_state is SubmissionState.ATTEMPTED
    assert plugin.launches == 0
