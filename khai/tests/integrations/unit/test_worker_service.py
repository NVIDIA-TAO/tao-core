# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""WorkerService delegates commands and owns the outbound connection lifecycle."""

import asyncio
import logging
from dataclasses import replace

import pytest

from khai.core.contracts.callbacks import ExecutionRef
from khai.core.contracts.compute_projects import (
    ProjectSnapshot,
    ProjectSpec,
    ProjectState,
    project_handle,
    project_key,
)
from khai.core.contracts.images import ImageState, PullState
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
from khai.core.contracts.sandboxes import MAX_CODE_CHARS, MAX_PART_BYTES, CodeResult, CodeRun, FilePart
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.workers import WorkerAction, WorkerReply, WorkerRequest
from khai.core.errors import CapabilityError, ConflictError, ProviderError, ValidationError
from khai.integrations.compute.backends._base import TransportComputePlugin
from khai.integrations.compute.channel import encode_message, rpc_request, rpc_result
from khai.integrations.compute.transport import MAX_FRAME_BYTES
from khai.integrations.compute.workers.service import WorkerService


@pytest.fixture
def spec():
    return JobSpec(
        key=JobKey(
            scope=AccessScope(user_id="user", workspace_id="workspace"),
            target_id="target",
            execution=ExecutionRef(plan_id="plan", project_id="project", run_id="run", job_id="job"),
        ),
        submission_key="submit-1",
        container=ContainerSpec(image="registry.invalid/cv@sha256:" + "a" * 64, argv=("operation",)),
    )


class FakeWorker:
    """Observable fake port; all lifecycle behavior is deliberately outside the service."""

    def __init__(self, spec):
        self.spec = spec
        self.project_spec = ProjectSpec(key=project_key(spec.key), container=spec.container)
        self.handle = job_handle(spec)
        self.project = project_handle(self.project_spec)
        self.calls = []
        self.accepted = False

    async def record_host_contact(self, observed_at=None):
        pass

    async def enforce_safeguards(self):
        pass

    async def prune_finished_plans(self):
        self.calls.append(("prune",))
        return 0

    def _check(self, key):
        if key.scope != self.spec.key.scope or key.target_id != self.spec.key.target_id:
            raise ValidationError("foreign_worker_scope", "Worker scope does not match")

    def _project_snapshot(self, state):
        return ProjectSnapshot(
            handle=self.project,
            state=state,
            version=1,
            container_id="container",
            created_at="2026-10-23T00:00:00Z",
            updated_at="2026-10-23T00:00:00Z",
        )

    async def prepare_project(self, spec):
        self._check(spec.key)
        self.calls.append("prepare_project")
        return self.project

    async def lookup_project(self, key):
        self._check(key)
        self.calls.append("lookup_project")
        return self.project

    async def get_project(self, handle):
        self._check(handle.key)
        self.calls.append("get_project")
        return self._project_snapshot(ProjectState.READY)

    async def close_project(self, handle):
        self._check(handle.key)
        self.calls.append("close_project")
        return self._project_snapshot(ProjectState.CLOSED)

    async def cancel_project(self, handle):
        self._check(handle.key)
        self.calls.append("cancel_project")
        return self._project_snapshot(ProjectState.CANCELLED)

    async def submit(self, spec):
        self._check(spec.key)
        self.calls.append("submit")
        self.accepted = True
        return self.handle

    async def admission(self, handle):
        self._check(handle.key)
        self.calls.append("admission")
        return JobAdmission(handle=handle, state=JobAdmissionState.ACCEPTED) if self.accepted else None

    async def reject_submission(self, spec, error):
        self._check(spec.key)
        self.calls.append("reject_submission")
        return JobAdmission(
            handle=self.handle,
            state=JobAdmissionState.ACCEPTED if self.accepted else JobAdmissionState.REJECTED,
            error=None if self.accepted else error,
        )

    async def lookup(self, key, submission_key):
        self._check(key)
        self.calls.append("lookup")
        return self.handle

    async def get(self, handle):
        self._check(handle.key)
        self.calls.append("get")
        return JobSnapshot(
            handle=handle,
            state=JobState.SUCCEEDED,
            version=1,
            exit_code=0,
            created_at="2026-10-23T00:00:00Z",
            updated_at="2026-10-23T00:00:00Z",
        )

    async def result(self, handle):
        self._check(handle.key)
        self.calls.append("result")
        return JobResult(handle=handle, state=JobState.SUCCEEDED, exit_code=0)

    async def cancel(self, handle):
        self._check(handle.key)
        self.calls.append("cancel")
        raise CapabilityError("job_cancel_unsupported", "Use explicit project cancellation")

    async def logs(self, handle, *, tail, max_bytes):
        self._check(handle.key)
        self.calls.append(("logs", tail, max_bytes))
        return JobLogs(handle=handle, text="operation output")

    async def progress(self, handle):
        self._check(handle.key)
        self.calls.append("progress")
        return '{"step": 3}'

    async def check_mounts(self, spec):
        self._check(spec.key)
        self.calls.append("check_mounts")
        first, *others = spec.container.mounts
        return {first.source: "token"}, {mount.source: "mount_source_not_allowed" for mount in others}

    async def check_readiness(self, spec):
        self._check(spec.key)
        self.calls.append("check_readiness")
        return {"image": "registry_login_required: log in on the worker"}, 7 * 10**9

    async def pull_image(self, image):
        self.calls.append(("pull_image", image))
        return ImageState(image=image, state=PullState.PULLING)

    async def open_sandbox(self, handle):
        self._check(handle.key)
        self.calls.append("open_sandbox")
        return True

    async def run_code(self, handle, code):
        self._check(handle.key)
        self.calls.append(("run_code", code.script))
        return CodeResult(run_id=code.run_id, ended=False, seconds=0.5)

    async def get_code(self, handle, run_id):
        self._check(handle.key)
        self.calls.append(("get_code", run_id))
        return CodeResult(run_id=run_id, ended=True, seconds=2.5, exit_code=0, stdout="shown")

    async def read_file(self, handle, part):
        self._check(handle.key)
        self.calls.append(("read_file", part.path))
        return b"\x00\xff rows"


def test_all_lifecycle_actions_dispatch_to_the_worker(spec):
    worker = FakeWorker(spec)
    service = WorkerService(worker)

    class Transport:
        async def call(self, request):
            return await service.dispatch(request)

    plugin = TransportComputePlugin(spec.key.scope, spec.key.target_id, transport=Transport())

    async def scenario():
        project = await plugin.prepare_project(worker.project_spec)
        assert await plugin.lookup_project(project.key) == project
        assert (await plugin.get_project(project)).state is ProjectState.READY
        handle = await plugin.submit(spec)
        assert await plugin.lookup(spec.key, spec.submission_key) == handle
        assert (await plugin.admission(handle)).state is JobAdmissionState.ACCEPTED
        assert (await plugin.get(handle)).state is JobState.SUCCEEDED
        assert (await plugin.result(handle)).exit_code == 0
        assert (await plugin.logs(handle, tail=3, max_bytes=100)).text == "operation output"
        assert await plugin.progress(handle) == '{"step": 3}'
        with pytest.raises(CapabilityError):
            await plugin.cancel(handle)
        assert (await plugin.close_project(project)).state is ProjectState.CLOSED
        assert (await plugin.cancel_project(project)).state is ProjectState.CANCELLED
        mounts = tuple(BindMount(source=f"/srv/{name}", target=f"/khai/{name}") for name in ("jobs", "data"))
        container = replace(worker.project_spec.container, mounts=mounts)
        checked = replace(worker.project_spec, container=container)
        assert await plugin.check_mounts(checked) == (
            {"/srv/jobs": "token"},
            {"/srv/data": "mount_source_not_allowed"},
        )
        assert await plugin.check_readiness(worker.project_spec) == (
            {"image": "registry_login_required: log in on the worker"},
            7 * 10**9,
        )
        assert (await plugin.pull_image("ghcr.io/team/tool:v1")).state is PullState.PULLING
        assert await plugin.open_sandbox(project) is True
        code = CodeRun(run_id="7", interpreter="python", script="print(1)", timeout_seconds=30)
        assert (await plugin.run_code(project, code)).ended is False
        assert (await plugin.get_code(project, "7")).stdout == "shown"
        part = FilePart(path="rows", offset=0, size=100)
        assert await plugin.read_file(project, part) == b"\x00\xff rows"

    asyncio.run(scenario())
    assert worker.calls == [
        "prepare_project",
        "lookup_project",
        "get_project",
        "submit",
        "lookup",
        "admission",
        "get",
        "result",
        ("logs", 3, 100),
        "progress",
        "cancel",
        "close_project",
        "cancel_project",
        "check_mounts",
        "check_readiness",
        ("pull_image", "ghcr.io/team/tool:v1"),
        "open_sandbox",
        ("run_code", "print(1)"),
        ("get_code", "7"),
        ("read_file", "rows"),
    ]


def test_the_largest_script_and_the_largest_part_of_a_file_fit_into_a_message(spec):
    """Whatever they hold: a script can grow sixfold on its way, and is measured as it travels."""
    project = FakeWorker(spec).project

    def size(message):
        return len(encode_message(message).encode())

    script = "\0" * ((MAX_CODE_CHARS - 2) // 6)
    closed = tuple(f"/{number:03}" + "x" * 1000 for number in range(200))
    code = CodeRun(run_id="1", interpreter="bash", script=script, timeout_seconds=30, closed=closed)
    request = WorkerRequest(request_id="r", action=WorkerAction.RUN_CODE, project_handle=project, code=code)
    assert size(rpc_request("worker.run_code", request.to_dict(), "r")) < 0.8 * MAX_FRAME_BYTES

    class Reading(FakeWorker):
        async def read_file(self, handle, part):
            return b"\xff" * part.size

    part = FilePart(path="rows", offset=0, size=MAX_PART_BYTES)
    reply = asyncio.run(
        WorkerService(Reading(spec)).dispatch(
            WorkerRequest(
                request_id="r", action=WorkerAction.READ_FILE, project_handle=project, file_part=part
            )
        )
    )
    assert reply.error is None
    assert size(rpc_result("r", reply.to_dict())) < 0.8 * MAX_FRAME_BYTES


def test_foreign_request_remains_rejected(spec):
    worker = FakeWorker(spec)
    foreign = replace(spec, key=replace(spec.key, target_id="foreign"))
    reply = asyncio.run(
        WorkerService(worker).dispatch(
            WorkerRequest(request_id="r", action=WorkerAction.SUBMIT, spec=foreign)
        )
    )
    assert reply.error.code == "foreign_worker_scope"
    assert worker.calls == []


def test_unexpected_worker_error_is_safe_and_correlated(spec):
    class Broken(FakeWorker):
        async def submit(self, spec):
            raise RuntimeError("private-secret")

    reply = asyncio.run(
        WorkerService(Broken(spec)).dispatch(
            WorkerRequest(request_id="r", action=WorkerAction.SUBMIT, spec=spec)
        )
    )
    assert reply.request_id == "r" and reply.error.code == "worker_internal_error"
    assert "private-secret" not in str(reply.to_dict())


def test_service_drains_on_failure_and_cannot_start_twice(spec):
    calls = []

    class Connection:
        def set_host_contact_handler(self, handler):
            self.contact = handler

        def set_rejection_handler(self, handler):
            assert handler.__self__.__class__ is WorkerService
            calls.append("handler")

        async def run(self, stop):
            calls.append("run")
            raise RuntimeError("connection ended")

        async def drain(self):
            calls.append("drain")

    async def scenario():
        stop = asyncio.Event()
        service = WorkerService(FakeWorker(spec))
        with pytest.raises(RuntimeError):
            await service.run(Connection(), stop)
        assert calls == ["handler", "run", "drain"]
        with pytest.raises(ConflictError):
            await service.run(Connection(), stop)
        await service.close()
        assert stop.is_set()

    asyncio.run(scenario())


def test_close_waits_for_reader_quiescence_and_late_accepted_work(spec):
    """A dispatch admitted while the connection processes stop must still drain."""

    async def scenario():
        started = asyncio.Event()
        stop_seen = asyncio.Event()
        reader_exit = asyncio.Event()
        admitted = asyncio.Event()
        finish_command = asyncio.Event()
        effects = []

        class Connection:
            def __init__(self):
                self.commands = []

            def set_host_contact_handler(self, handler):
                self.contact = handler

            def set_rejection_handler(self, handler):
                self.reject = handler

            async def run(self, stop):
                started.set()
                await stop.wait()
                stop_seen.set()
                await reader_exit.wait()
                # Simulate a command that was read just before transport shutdown.
                self.commands.append(asyncio.create_task(self.command()))
                admitted.set()

            async def command(self):
                await finish_command.wait()
                effects.append("settled")

            async def drain(self):
                await asyncio.gather(*tuple(self.commands))

        service = WorkerService(FakeWorker(spec))
        connection = Connection()
        running = asyncio.create_task(service.run(connection, asyncio.Event()))
        await started.wait()
        closing = asyncio.create_task(service.close())
        await stop_seen.wait()
        await asyncio.sleep(0)
        assert not closing.done()
        reader_exit.set()
        await admitted.wait()
        await asyncio.sleep(0)
        assert not closing.done()
        assert effects == []
        finish_command.set()
        await closing
        await running
        assert effects == ["settled"]

    asyncio.run(scenario())


def test_close_before_run_prevents_late_start(spec):
    class Connection:
        async def run(self, stop):
            pytest.fail("Closed service started its connection")

    async def scenario():
        service = WorkerService(FakeWorker(spec))
        await service.close()
        with pytest.raises(ConflictError):
            await service.run(Connection(), asyncio.Event())

    asyncio.run(scenario())


@pytest.mark.parametrize("accepted", [False, True])
def test_capacity_refusal_never_writes_job_admission(spec, accepted):
    worker = FakeWorker(spec)
    worker.accepted = accepted
    request = WorkerRequest(request_id="capacity", action=WorkerAction.SUBMIT, spec=spec)
    error = ProviderError("worker_request_limit", "Worker request was not admitted", retryable=True).info
    reply = asyncio.run(WorkerService(worker).reject(request, error))
    assert reply.request_id == request.request_id and reply.action is request.action
    assert worker.calls == []
    assert worker.accepted is accepted
    assert reply.error.code == error.code
    assert reply.error.retryable
    assert reply.error.details == {"request_admission": "not_dispatched"}
    assert reply.handle is None


def test_non_submission_refusal_does_not_write_job_admission(spec):
    worker = FakeWorker(spec)
    request = WorkerRequest(request_id="query", action=WorkerAction.ADMISSION, handle=worker.handle)
    error = ProviderError("worker_request_limit", "Worker request was not admitted", retryable=True).info
    reply = asyncio.run(WorkerService(worker).reject(request, error))
    assert reply.error.code == error.code
    assert reply.error.details == {"request_admission": "not_dispatched"}
    assert worker.calls == []


def test_failed_rejection_persistence_does_not_claim_durable_refusal(spec):
    class Broken(FakeWorker):
        async def reject_submission(self, spec, error):
            raise RuntimeError("private database diagnostics")

    request = WorkerRequest(request_id="capacity", action=WorkerAction.SUBMIT, spec=spec)
    reply = asyncio.run(
        WorkerService(Broken(spec)).reject(request, ProviderError("capacity", "Busy").info)
    )
    assert reply.error.code == "worker_internal_error"
    assert "job_admission" not in reply.error.details
    assert "private" not in str(reply.to_dict())


def test_admission_dispatch_returns_missing_receipt_without_claiming_rejection(spec):
    worker = FakeWorker(spec)
    request = WorkerRequest(request_id="query", action=WorkerAction.ADMISSION, handle=worker.handle)
    reply = asyncio.run(WorkerService(worker).dispatch(request))
    assert reply.admission is None and reply.error is None
    assert worker.calls == ["admission"]


def test_safety_watchdog_runs_while_host_is_unavailable(spec):
    async def scenario():
        checks = []
        stop = asyncio.Event()

        class Worker(FakeWorker):
            async def enforce_safeguards(self):
                checks.append(None)
                if len(checks) == 3:
                    stop.set()

        class OfflineConnection:
            def set_rejection_handler(self, handler):
                pass

            def set_host_contact_handler(self, handler):
                self.contact = handler

            async def run(self, stop):
                await stop.wait()

            async def drain(self):
                pass

        service = WorkerService(Worker(spec), safeguard_interval_seconds=0.001)
        await asyncio.wait_for(service.run(OfflineConnection(), stop), 1)
        assert len(checks) == 3

    asyncio.run(scenario())


def test_failed_safety_watchdog_stops_admission_and_surfaces_failure(spec):
    async def scenario():
        drained = []
        stop = asyncio.Event()

        class Worker(FakeWorker):
            async def enforce_safeguards(self):
                raise ProviderError("journal_unavailable", "Safeguard persistence unavailable")

        class Connection:
            def set_rejection_handler(self, handler):
                pass

            def set_host_contact_handler(self, handler):
                pass

            async def run(self, stop):
                await stop.wait()

            async def drain(self):
                drained.append(None)

        service = WorkerService(Worker(spec))
        with pytest.raises(ProviderError, match="Safeguard"):
            await service.run(Connection(), stop)
        assert stop.is_set()
        assert drained == [None]

    asyncio.run(scenario())


def test_transient_safeguard_engine_failure_retries_without_restarting_connection(spec, caplog):
    async def scenario():
        checks, connects = [], []
        stop = asyncio.Event()

        class Worker(FakeWorker):
            async def enforce_safeguards(self):
                checks.append(None)
                if len(checks) < 3:
                    raise ProviderError(
                        "worker_safeguard_retryable", "private engine diagnostics", retryable=True
                    )
                stop.set()

        class Connection:
            def set_rejection_handler(self, handler):
                pass

            def set_host_contact_handler(self, handler):
                pass

            async def run(self, stop):
                connects.append(None)
                await stop.wait()

            async def drain(self):
                pass

        service = WorkerService(Worker(spec), safeguard_interval_seconds=0.001)
        await asyncio.wait_for(service.run(Connection(), stop), 2)
        assert len(checks) == 3 and len(connects) == 1
        assert "private engine" not in caplog.text
        assert caplog.text.count("safety enforcement deferred") == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("action", [WorkerAction.SUBMIT, WorkerAction.GET])
@pytest.mark.parametrize("retryable", [False, True])
@pytest.mark.parametrize("error_type", [ProviderError, ConflictError])
def test_not_dispatched_evidence_only_resets_retryable_submit_attempts(
    spec, action, retryable, error_type
):
    from khai.integrations.compute.delivery import RequestNotAdmittedError

    async def scenario():
        async def respond(request):
            return WorkerReply(
                request_id=request.request_id,
                action=request.action,
                error=error_type(
                    "worker_request_limit",
                    "Busy",
                    details={"request_admission": "not_dispatched"},
                    retryable=retryable,
                ).info,
            )

        class Transport:
            async def call(self, request):
                return await respond(request)

        plugin = TransportComputePlugin(spec.key.scope, spec.key.target_id, Transport())
        expected = RequestNotAdmittedError if action is WorkerAction.SUBMIT and retryable else error_type
        with pytest.raises(expected) as caught:
            if action is WorkerAction.SUBMIT:
                await plugin.submit(spec)
            else:
                await plugin.get(job_handle(spec))
        assert caught.value.info.category == error_type.category
        assert isinstance(caught.value, RequestNotAdmittedError) == (
            action is WorkerAction.SUBMIT and retryable
        )

    asyncio.run(scenario())


def test_capacity_refusal_allows_same_job_after_controller_restart(spec, tmp_path):
    from khai.integrations.compute.controller import ComputeController
    from khai.integrations.compute.delivery import RequestNotAdmittedError
    from khai.integrations.compute.journal import JobJournal, SubmissionState

    class Worker(FakeWorker):
        def __init__(self, spec):
            super().__init__(spec)
            self.launches = 0

        async def lookup(self, key, submission_key):
            return self.handle if self.accepted else None

        async def submit(self, spec):
            self.launches += 1
            return await super().submit(spec)

    async def scenario():
        worker = Worker(spec)
        service = WorkerService(worker)

        class Transport:
            busy = True

            async def call(self, request):
                if self.busy and request.action is WorkerAction.SUBMIT:
                    return await service.reject(
                        request, ProviderError("worker_request_limit", "Busy", retryable=True).info
                    )
                return await service.dispatch(request)

        transport = Transport()
        plugin = TransportComputePlugin(spec.key.scope, spec.key.target_id, transport)
        journal = JobJournal(tmp_path / "host.sqlite")
        controller = ComputeController(
            scope=spec.key.scope, plugins={spec.key.target_id: plugin}, journal=journal
        )
        with pytest.raises(RequestNotAdmittedError):
            await controller.submit(spec)
        assert journal.load(worker.handle).submission_state is SubmissionState.RESERVED
        assert not worker.accepted and worker.launches == 0
        assert "reject_submission" not in worker.calls
        transport.busy = False
        restored = ComputeController(
            scope=spec.key.scope, plugins={spec.key.target_id: plugin}, journal=JobJournal(journal.path)
        )
        assert await restored.submit(spec) == worker.handle
        assert worker.launches == 1 and worker.accepted
        assert journal.load(worker.handle).submission_state is SubmissionState.ACCEPTED

    asyncio.run(scenario())


def test_persistent_safeguard_failure_warns_periodically_and_resets_after_recovery(
    spec, caplog, monkeypatch
):
    import khai.integrations.compute.workers.service as module

    async def scenario():
        stop = asyncio.Event()
        clock = [0.0]
        attempts = iter((0.0, 59.0, 60.0, 120.0, None, 130.0, 131.0))
        monkeypatch.setattr(module, "monotonic", lambda: clock[0])

        class Worker(FakeWorker):
            async def enforce_safeguards(self):
                value = next(attempts)
                if value is None:
                    return
                clock[0] = value
                if value == 131:
                    stop.set()
                raise ProviderError("worker_safeguard_retryable", "private diagnostic", retryable=True)

        class Connection:
            def set_rejection_handler(self, handler):
                pass

            def set_host_contact_handler(self, handler):
                pass

            async def run(self, stop):
                await stop.wait()

            async def drain(self):
                pass

        service = WorkerService(Worker(spec), safeguard_interval_seconds=0.001)
        await asyncio.wait_for(service.run(Connection(), stop), 2)
        messages = [r.getMessage() for r in caplog.records if "safety enforcement deferred" in r.message]
        assert len(messages) == 4
        assert messages[0].endswith("(attempts=1 elapsed_seconds=0)")
        assert messages[1].endswith("(attempts=3 elapsed_seconds=60)")
        assert messages[2].endswith("(attempts=4 elapsed_seconds=120)")
        assert messages[3].endswith("(attempts=1 elapsed_seconds=0)")
        assert "private diagnostic" not in caplog.text

    asyncio.run(scenario())


def test_finished_plans_are_pruned_at_start_then_once_per_interval(spec, caplog):
    class OfflineConnection:
        def set_rejection_handler(self, handler):
            pass

        def set_host_contact_handler(self, handler):
            self.contact = handler

        async def run(self, stop):
            await stop.wait()

        async def drain(self):
            pass

    async def run(interval, failing):
        stop = asyncio.Event()
        passes = []

        class Worker(FakeWorker):
            async def enforce_safeguards(self):
                passes.append(None)
                if len(passes) == 40:
                    stop.set()

            async def prune_finished_plans(self):
                self.calls.append(("prune",))
                if len(self.calls) == failing:
                    raise ProviderError("project_store_error", "Project state could not be persisted or read")
                return 0

        worker = Worker(spec)
        service = WorkerService(worker, safeguard_interval_seconds=0.001, prune_interval_seconds=interval)
        await asyncio.wait_for(service.run(OfflineConnection(), stop), 5)
        assert len(passes) == 40  # a failed prune never stops the safety passes
        return worker.calls.count(("prune",))

    assert asyncio.run(run(3600, failing=None)) == 1  # the first pass prunes; the next waits an interval
    with caplog.at_level(logging.WARNING):
        assert asyncio.run(run(0.005, failing=1)) >= 2
    assert "Pruning finished plans from the worker journals failed (error=project_store_error)" in caplog.text
