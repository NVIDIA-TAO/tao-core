# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Registered-worker plugin identity, lifecycle and safe-failure behavior."""

import asyncio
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
    ObjectTransfer,
    TransferDirection,
    job_handle,
)
from khai.core.contracts.sandboxes import CodeResult, CodeRun, FilePart
from khai.core.contracts.scope import AccessScope
from khai.core.contracts.workers import WorkerAction, WorkerReply
from khai.core.errors import (
    CapabilityError,
    ConflictError,
    KhaiError,
    ProviderError,
    ValidationError,
)
from khai.core.interfaces.compute import ComputePort
from khai.integrations.compute.backends._base import TransportComputePlugin
from khai.integrations.compute.backends.registered import RegisteredComputePlugin
from khai.integrations.compute.connections import HostWorkerListener, WorkerBinding
from khai.integrations.compute.delivery import RequestNotSentError


@pytest.fixture
def spec():
    return JobSpec(
        key=JobKey(
            scope=AccessScope(user_id="user", workspace_id="workspace"),
            target_id="worker",
            execution=ExecutionRef(plan_id="plan", project_id="project", run_id="run", job_id="job"),
        ),
        submission_key="submission",
        container=ContainerSpec(
            image="registry.invalid/cv@sha256:" + "a" * 64, argv=("task", "literal")
        ),
    )


def _snapshot(handle, state=JobState.RUNNING):
    return JobSnapshot(
        handle=handle,
        state=state,
        version=1,
        created_at="2026-10-23T00:00:00Z",
        updated_at="2026-10-23T00:00:00Z",
    )


class ScriptedTransport:
    def __init__(self, respond):
        self.respond = respond
        self.requests = []

    async def call(self, request):
        self.requests.append(request)
        return self.respond(request)


def test_compute_port_roundtrip_actions(spec):
    handle = job_handle(spec)

    def respond(request):
        result = {"request_id": request.request_id, "action": request.action}
        if request.action in (WorkerAction.SUBMIT, WorkerAction.LOOKUP):
            result["handle"] = handle
        elif request.action in (WorkerAction.GET, WorkerAction.CANCEL):
            result["snapshot"] = _snapshot(handle)
        elif request.action is WorkerAction.RESULT:
            result["result"] = JobResult(handle=handle, state=JobState.SUCCEEDED, exit_code=0)
        elif request.action is WorkerAction.LOGS:
            result["logs"] = JobLogs(handle=handle, text="line", incomplete=True)
        elif request.action is WorkerAction.PROGRESS:
            result["progress"] = '{"step": 3}'
        return WorkerReply(**result)

    transport = ScriptedTransport(respond)
    plugin = RegisteredComputePlugin(spec.key.scope, spec.key.target_id, transport=transport)

    async def run():
        assert isinstance(plugin, ComputePort)
        assert await plugin.submit(spec) == handle
        assert await plugin.lookup(spec.key, spec.submission_key) == handle
        assert (await plugin.get(handle)).state is JobState.RUNNING
        assert (await plugin.cancel(handle)).state is JobState.RUNNING
        assert (await plugin.result(handle)).state is JobState.SUCCEEDED
        assert (await plugin.logs(handle, tail=2, max_bytes=10)).incomplete
        assert await plugin.progress(handle) == '{"step": 3}'

    asyncio.run(run())
    assert [r.action for r in transport.requests] == [
        WorkerAction.SUBMIT,
        WorkerAction.LOOKUP,
        WorkerAction.GET,
        WorkerAction.CANCEL,
        WorkerAction.RESULT,
        WorkerAction.LOGS,
        WorkerAction.PROGRESS,
    ]
    assert len({r.request_id for r in transport.requests}) == 7


@pytest.mark.parametrize("action", ["submit", "lookup", "get", "result", "cancel", "logs", "progress"])
@pytest.mark.parametrize("binding", ["scope", "target"])
def test_foreign_binding_rejected_before_transport(spec, action, binding):
    transport = ScriptedTransport(lambda _: pytest.fail("Must not access remote target"))
    plugin = RegisteredComputePlugin(spec.key.scope, spec.key.target_id, transport=transport)
    changed = replace(
        spec.key,
        **(
            {"scope": replace(spec.key.scope, user_id="other")}
            if binding == "scope"
            else {"target_id": "other"}
        ),
    )
    foreign = replace(spec, key=changed)
    if action == "submit":
        call = plugin.submit(foreign)
    elif action == "lookup":
        call = plugin.lookup(foreign.key, foreign.submission_key)
    else:
        call = getattr(plugin, action)(job_handle(foreign))
    expected_error = RequestNotSentError if action == "submit" else ValidationError
    with pytest.raises(expected_error, match="binding"):
        asyncio.run(call)
    assert not transport.requests


@pytest.mark.parametrize("mismatch", ["request", "action", "job", "digest"])
def test_replies_must_match_full_request(spec, mismatch):
    handle = job_handle(spec)

    def respond(request):
        return WorkerReply(
            request_id="wrong" if mismatch == "request" else request.request_id,
            action=WorkerAction.LOOKUP if mismatch == "action" else request.action,
            handle=(
                replace(handle, request_digest="b" * 64)
                if mismatch == "digest"
                else replace(handle, submission_key="wrong")
                if mismatch == "job"
                else handle
            ),
        )

    plugin = RegisteredComputePlugin(
        spec.key.scope, spec.key.target_id, transport=ScriptedTransport(respond)
    )
    with pytest.raises(ProviderError):
        asyncio.run(plugin.submit(spec))


def test_worker_error_keeps_type_and_is_not_retried(spec):
    transport = ScriptedTransport(
        lambda request: WorkerReply(
            request_id=request.request_id,
            action=request.action,
            error=ConflictError("job_conflict", "Request conflicts").info,
        )
    )
    plugin = RegisteredComputePlugin(spec.key.scope, spec.key.target_id, transport=transport)
    with pytest.raises(ConflictError) as caught:
        asyncio.run(plugin.submit(spec))
    assert caught.value.code == "job_conflict"
    assert len(transport.requests) == 1


def test_absent_lookup_pending_result_and_no_progress_are_not_transport_errors(spec):
    transport = ScriptedTransport(
        lambda request: WorkerReply(request_id=request.request_id, action=request.action)
    )
    plugin = RegisteredComputePlugin(spec.key.scope, spec.key.target_id, transport=transport)
    assert asyncio.run(plugin.lookup(spec.key, spec.submission_key)) is None
    assert asyncio.run(plugin.result(job_handle(spec))) is None
    assert asyncio.run(plugin.progress(job_handle(spec))) is None


def test_project_lifecycle_plugin_methods_preserve_identity(spec):
    project = ProjectSpec(key=project_key(spec.key), container=spec.container)
    handle = project_handle(project)

    def respond(request):
        common = {"request_id": request.request_id, "action": request.action}
        if request.action in (WorkerAction.PREPARE_PROJECT, WorkerAction.LOOKUP_PROJECT):
            return WorkerReply(**common, project_handle=handle)
        return WorkerReply(
            **common,
            project_snapshot=ProjectSnapshot(
                handle=handle,
                state=ProjectState.STOP_REQUESTED,
                version=2,
                created_at="2026-10-23T00:00:00Z",
                updated_at="2026-10-23T00:00:01Z",
            ),
        )

    transport = ScriptedTransport(respond)
    plugin = RegisteredComputePlugin(spec.key.scope, spec.key.target_id, transport=transport)

    async def run():
        assert await plugin.prepare_project(project) == handle
        assert await plugin.lookup_project(project.key) == handle
        assert (await plugin.get_project(handle)).handle == handle
        assert (await plugin.close_project(handle)).state is ProjectState.STOP_REQUESTED
        assert (await plugin.cancel_project(handle)).state is ProjectState.STOP_REQUESTED

    asyncio.run(run())
    assert [request.action for request in transport.requests] == [
        WorkerAction.PREPARE_PROJECT,
        WorkerAction.LOOKUP_PROJECT,
        WorkerAction.GET_PROJECT,
        WorkerAction.CLOSE_PROJECT,
        WorkerAction.CANCEL_PROJECT,
    ]


@pytest.mark.parametrize(
    "action", ["prepare_project", "lookup_project", "get_project", "close_project", "cancel_project"]
)
@pytest.mark.parametrize("binding", ["scope", "target"])
def test_project_binding_rejected_before_transport(spec, action, binding):
    transport = ScriptedTransport(lambda _: pytest.fail("Must not access foreign project"))
    plugin = RegisteredComputePlugin(spec.key.scope, spec.key.target_id, transport=transport)
    key = project_key(spec.key)
    foreign_key = replace(
        key,
        **(
            {"scope": replace(key.scope, workspace_id="other")}
            if binding == "scope"
            else {"target_id": "other"}
        ),
    )
    project = ProjectSpec(key=foreign_key, container=spec.container)
    argument = (
        project
        if action == "prepare_project"
        else (foreign_key if action == "lookup_project" else project_handle(project))
    )
    expected_error = RequestNotSentError if action == "submit" else ValidationError
    with pytest.raises(expected_error, match="binding"):
        asyncio.run(getattr(plugin, action)(argument))
    assert not transport.requests


@pytest.mark.parametrize("method", ["prepare_project", "lookup_project", "get_project"])
def test_wrong_project_reply_is_rejected(spec, method):
    project = ProjectSpec(key=project_key(spec.key), container=spec.container)
    correct = project_handle(project)
    wrong = replace(correct, key=replace(correct.key, project_id="other"))

    def respond(request):
        common = {"request_id": request.request_id, "action": request.action}
        if request.action in (WorkerAction.PREPARE_PROJECT, WorkerAction.LOOKUP_PROJECT):
            return WorkerReply(**common, project_handle=wrong)
        return WorkerReply(
            **common,
            project_snapshot=ProjectSnapshot(
                handle=wrong,
                state=ProjectState.STARTING,
                version=1,
                created_at="2026-10-23T00:00:00Z",
                updated_at="2026-10-23T00:00:00Z",
            ),
        )

    plugin = RegisteredComputePlugin(
        spec.key.scope, spec.key.target_id, transport=ScriptedTransport(respond)
    )
    argument = (
        project
        if method == "prepare_project"
        else (project.key if method == "lookup_project" else correct)
    )
    with pytest.raises(ProviderError, match="project identity"):
        asyncio.run(getattr(plugin, method)(argument))


def test_job_cancel_capability_error_never_escalates_to_project_cancel(spec):
    transport = ScriptedTransport(
        lambda request: WorkerReply(
            request_id=request.request_id,
            action=request.action,
            error=CapabilityError("job_cancel_unsupported", "Use explicit project cancellation").info,
        )
    )
    plugin = RegisteredComputePlugin(spec.key.scope, spec.key.target_id, transport=transport)
    with pytest.raises(CapabilityError):
        asyncio.run(plugin.cancel(job_handle(spec)))
    assert [request.action for request in transport.requests] == [WorkerAction.CANCEL]


def test_logs_must_respect_requested_byte_limit(spec):
    transport = ScriptedTransport(
        lambda request: WorkerReply(
            request_id=request.request_id,
            action=request.action,
            logs=JobLogs(handle=request.handle, text="éé"),
        )
    )
    plugin = RegisteredComputePlugin(spec.key.scope, spec.key.target_id, transport=transport)
    with pytest.raises(ProviderError, match="byte limit"):
        asyncio.run(plugin.logs(job_handle(spec), max_bytes=3))


@pytest.mark.parametrize("state", [None, *JobAdmissionState])
def test_admission_query_returns_only_correlated_durable_receipt(spec, state):
    handle = job_handle(spec)
    error = ConflictError("project_busy", "Another Job is active", retryable=True).info
    receipt = (
        None
        if state is None
        else JobAdmission(
            handle=handle,
            state=state,
            error=error if state is JobAdmissionState.REJECTED else None,
        )
    )
    transport = ScriptedTransport(
        lambda request: WorkerReply(
            request_id=request.request_id,
            action=request.action,
            admission=receipt,
        )
    )
    plugin = RegisteredComputePlugin(spec.key.scope, spec.key.target_id, transport=transport)
    assert asyncio.run(plugin.admission(handle)) == receipt
    assert transport.requests[0].action is WorkerAction.ADMISSION
    assert transport.requests[0].handle == handle


def test_admission_query_rejects_receipt_for_changed_content(spec):
    handle = job_handle(spec)
    transport = ScriptedTransport(
        lambda request: WorkerReply(
            request_id=request.request_id,
            action=request.action,
            admission=JobAdmission(
                handle=replace(handle, request_digest="f" * 64), state=JobAdmissionState.ACCEPTED
            ),
        )
    )
    plugin = RegisteredComputePlugin(spec.key.scope, spec.key.target_id, transport=transport)
    with pytest.raises(ProviderError, match="identity"):
        asyncio.run(plugin.admission(handle))


ROUTABLE_ADDRESS = "192.0.2.10"
LOOPBACK_ADDRESSES = ["127.0.0.1", "::1"]


def _binding(spec, **changes):
    key = spec.key
    return WorkerBinding(
        **{"worker_id": "worker-1", "scope": key.scope, "target_id": key.target_id, **changes}
    )


@pytest.mark.parametrize("address", LOOPBACK_ADDRESSES)
def test_require_loopback_accepts_loopback_listener(spec, address):
    listener = HostWorkerListener(address, 0)
    plugin = RegisteredComputePlugin(
        spec.key.scope,
        spec.key.target_id,
        listener=listener,
        worker_id="worker-1",
        require_loopback=True,
    )
    assert plugin.listener is listener
    assert plugin.worker_id == "worker-1"


@pytest.mark.parametrize("address", [ROUTABLE_ADDRESS, "0.0.0.0"])
def test_require_loopback_rejects_routable_listener(spec, address):
    with pytest.raises(ValidationError) as caught:
        RegisteredComputePlugin(
            spec.key.scope,
            spec.key.target_id,
            listener=HostWorkerListener(address, 0),
            worker_id="worker-1",
            require_loopback=True,
        )
    assert caught.value.code == "invalid_local_worker_transport"


def test_loopback_is_not_required_by_default(spec):
    listener = HostWorkerListener(ROUTABLE_ADDRESS, 0)
    plugin = RegisteredComputePlugin(
        spec.key.scope, spec.key.target_id, listener=listener, worker_id="worker-1"
    )
    assert plugin.listener is listener


def test_matching_configured_binding_is_accepted(spec):
    listener = HostWorkerListener("127.0.0.1", 0, workers=(_binding(spec),))
    plugin = RegisteredComputePlugin(
        spec.key.scope, spec.key.target_id, listener=listener, worker_id="worker-1"
    )
    assert plugin.listener is listener
    assert plugin.worker_id == "worker-1"


def test_listener_and_transport_together_are_rejected(spec):
    with pytest.raises(ValidationError) as caught:
        RegisteredComputePlugin(
            spec.key.scope,
            spec.key.target_id,
            listener=HostWorkerListener("127.0.0.1", 0),
            worker_id="worker-1",
            transport=ScriptedTransport(lambda _: pytest.fail("Must not be called")),
        )
    assert caught.value.code == "invalid_compute_transport"


def test_neither_listener_nor_transport_is_rejected(spec):
    with pytest.raises(ValidationError) as caught:
        RegisteredComputePlugin(spec.key.scope, spec.key.target_id)
    assert caught.value.code == "invalid_compute_transport"


def test_worker_id_without_listener_is_rejected(spec):
    transport = ScriptedTransport(lambda _: pytest.fail("Must not be called"))
    with pytest.raises(ValidationError) as caught:
        RegisteredComputePlugin(
            spec.key.scope, spec.key.target_id, worker_id="worker-1", transport=transport
        )
    assert caught.value.code == "invalid_compute_transport"
    assert not transport.requests


@pytest.mark.parametrize("binding", ["scope", "target"])
def test_configured_binding_must_match_plugin(spec, binding):
    changes = (
        {"scope": replace(spec.key.scope, user_id="other")}
        if binding == "scope"
        else {"target_id": "other"}
    )
    listener = HostWorkerListener("127.0.0.1", 0, workers=(_binding(spec, **changes),))
    with pytest.raises(ValidationError) as caught:
        RegisteredComputePlugin(
            spec.key.scope, spec.key.target_id, listener=listener, worker_id="worker-1"
        )
    assert caught.value.code == "compute_binding_mismatch"


def test_unconfigured_worker_id_is_rejected_by_closed_listener(spec):
    listener = HostWorkerListener("127.0.0.1", 0, workers=(_binding(spec),))
    with pytest.raises(ValidationError) as caught:
        RegisteredComputePlugin(
            spec.key.scope, spec.key.target_id, listener=listener, worker_id="unknown"
        )
    assert caught.value.code == "unknown_worker"


def _transfer_spec(spec):
    upload = ObjectTransfer(
        direction=TransferDirection.UPLOAD,
        url="http://10.0.0.5:8333/khaibucket/out/b.png",
    )
    return JobSpec(key=spec.key, submission_key="transfer", post_transfers=(upload,))


def test_transfer_jobs_are_sent_as_they_are(spec):
    """No grant is recorded first: the host signs whatever object a worker asks for."""
    transfer = _transfer_spec(spec)
    transport = ScriptedTransport(
        lambda request: WorkerReply(
            request_id=request.request_id, action=request.action, handle=job_handle(request.spec)
        )
    )
    plugin = TransportComputePlugin(spec.key.scope, spec.key.target_id, transport)

    assert asyncio.run(plugin.submit(transfer)) == job_handle(transfer)
    assert [request.spec for request in transport.requests] == [transfer]


MOUNTS = (
    BindMount(source="/srv/khai/jobs", target="/khai/jobs", read_only=False),
    BindMount(source="/srv/khai/data", target="/khai/data"),
)


def _mount_answers(tokens, errors):
    return lambda request: WorkerReply(
        request_id=request.request_id, action=request.action, mount_tokens=tokens, mount_errors=errors
    )


def checked_project(spec):
    """The Project whose mounts a check names."""
    return ProjectSpec(key=project_key(spec.key), container=replace(spec.container, mounts=MOUNTS))


def test_mount_check_sends_the_project_alone_and_returns_the_answers(spec):
    """The request names the Project whose mounts are checked; tokens never travel to the worker."""
    transport = ScriptedTransport(
        _mount_answers({"/srv/khai/jobs": "a" * 64}, {"/srv/khai/data": "mount_source_unavailable"})
    )
    plugin = TransportComputePlugin(spec.key.scope, spec.key.target_id, transport)

    tokens, errors = asyncio.run(plugin.check_mounts(checked_project(spec)))

    assert (dict(tokens), dict(errors)) == (
        {"/srv/khai/jobs": "a" * 64},
        {"/srv/khai/data": "mount_source_unavailable"},
    )
    (request,) = transport.requests
    assert (request.action, request.project_spec) == (WorkerAction.CHECK_MOUNTS, checked_project(spec))


@pytest.mark.parametrize(
    "tokens, errors",
    [({"/srv/khai/jobs": "a"}, {}), ({"/srv/khai/jobs": "a", "/srv/other": "b"}, {"/srv/khai/data": "x"})],
    ids=["one-unanswered", "a-stranger-answered"],
)
def test_mount_check_reply_must_answer_exactly_the_asked_mounts(spec, tokens, errors):
    plugin = TransportComputePlugin(
        spec.key.scope, spec.key.target_id, ScriptedTransport(_mount_answers(tokens, errors))
    )
    with pytest.raises(ProviderError) as error:
        asyncio.run(plugin.check_mounts(checked_project(spec)))
    assert error.value.code == "worker_reply_mismatch"


def test_mount_check_of_a_foreign_target_is_rejected_before_transport(spec):
    transport = ScriptedTransport(lambda _: pytest.fail("Must not ask about a foreign target"))
    plugin = TransportComputePlugin(spec.key.scope, spec.key.target_id, transport)
    project = checked_project(spec)
    foreign = replace(project, key=replace(project.key, target_id="other"))
    with pytest.raises(ValidationError, match="binding"):
        asyncio.run(plugin.check_mounts(foreign))
    assert not transport.requests


def test_readiness_check_sends_the_project_alone_and_returns_the_failed_checks_and_free_space(spec):
    """The worker checks the named Project's container; nothing is prepared, so the reply is the answer."""
    project = ProjectSpec(key=project_key(spec.key), container=spec.container)
    transport = ScriptedTransport(
        lambda request: WorkerReply(
            request_id=request.request_id,
            action=request.action,
            readiness_errors={"gpu": "nvidia_toolkit_missing: Install the required NVIDIA prerequisite"},
            free_bytes=12 * 10**9,
        )
    )
    plugin = TransportComputePlugin(spec.key.scope, spec.key.target_id, transport)

    errors, free_bytes = asyncio.run(plugin.check_readiness(project))

    assert (dict(errors), free_bytes) == (
        {"gpu": "nvidia_toolkit_missing: Install the required NVIDIA prerequisite"},
        12 * 10**9,
    )
    (request,) = transport.requests
    assert (request.action, request.project_spec) == (WorkerAction.CHECK_READINESS, project)


def test_readiness_check_of_a_foreign_target_is_rejected_before_transport(spec):
    transport = ScriptedTransport(lambda _: pytest.fail("Must not ask about a foreign target"))
    plugin = TransportComputePlugin(spec.key.scope, spec.key.target_id, transport)
    project = ProjectSpec(key=project_key(spec.key), container=spec.container)
    foreign = replace(project, key=replace(project.key, target_id="other"))
    with pytest.raises(ValidationError, match="binding"):
        asyncio.run(plugin.check_readiness(foreign))
    assert not transport.requests


def test_a_worker_that_cannot_check_its_readiness_raises_its_error(spec):
    project = ProjectSpec(key=project_key(spec.key), container=spec.container)
    error = ProviderError("worker_disk_unreadable", "Cannot read the free space of the worker's disk")
    transport = ScriptedTransport(
        lambda request: WorkerReply(request_id=request.request_id, action=request.action, error=error.info)
    )
    plugin = TransportComputePlugin(spec.key.scope, spec.key.target_id, transport)
    with pytest.raises(KhaiError) as raised:
        asyncio.run(plugin.check_readiness(project))
    assert raised.value.code == "worker_disk_unreadable"


def test_a_worker_that_answers_for_another_image_is_not_believed(spec):
    transport = ScriptedTransport(
        lambda request: WorkerReply(
            request_id=request.request_id,
            action=request.action,
            image_state=ImageState(image="other", state=PullState.PULLING),
        )
    )
    plugin = TransportComputePlugin(spec.key.scope, spec.key.target_id, transport)
    with pytest.raises(ProviderError) as raised:
        asyncio.run(plugin.pull_image("ghcr.io/team/tool:v1"))
    assert raised.value.code == "worker_reply_mismatch"


# ---- the scripts of an agent -------------------------------------------------------------------------------
CODE = CodeRun(run_id="7", interpreter="bash", script="true", timeout_seconds=30)
PART = FilePart(path="rows", offset=4, size=3)
SCRIPT_CALLS = {
    WorkerAction.OPEN_SANDBOX: ("open_sandbox", (), {"sandbox_ready": True}),
    WorkerAction.RUN_CODE: (
        "run_code", (CODE,), {"code_result": CodeResult(run_id="7", ended=False, seconds=0.0)}
    ),
    WorkerAction.GET_CODE: (
        "get_code", ("7",), {"code_result": CodeResult(run_id="7", ended=True, seconds=1.0, exit_code=0)}
    ),
    WorkerAction.READ_FILE: ("read_file", (PART,), {"file_data": "cm93"}),
}


def asked(spec, action, answer, **changes):
    """Call the plugin's method for ``action`` with a worker that gives ``answer``; the requests it got."""
    transport = ScriptedTransport(
        lambda request: WorkerReply(request_id=request.request_id, action=request.action, **answer)
    )
    plugin = TransportComputePlugin(spec.key.scope, spec.key.target_id, transport)
    project = project_handle(ProjectSpec(key=project_key(spec.key), container=spec.container))
    method, arguments, _ = SCRIPT_CALLS[action]
    project = replace(project, key=replace(project.key, **changes))
    return transport.requests, asyncio.run(getattr(plugin, method)(project, *arguments))


@pytest.mark.parametrize("action", SCRIPT_CALLS)
def test_the_calls_for_the_scripts_of_an_agent_name_the_project_and_return_the_answer(spec, action):
    answer = SCRIPT_CALLS[action][2]
    requests, result = asked(spec, action, answer)
    assert result == {"cm93": b"row"}.get(answer.get("file_data"), next(iter(answer.values())))
    (request,) = requests
    assert request.action is action and request.project_handle.key == project_key(spec.key)
    sent = {
        WorkerAction.RUN_CODE: request.code, WorkerAction.GET_CODE: request.code_id,
        WorkerAction.READ_FILE: request.file_part,
    }
    assert sent.get(action) == next(iter(SCRIPT_CALLS[action][1]), None)


@pytest.mark.parametrize("action", SCRIPT_CALLS)
def test_a_script_for_a_foreign_target_is_rejected_before_transport(spec, action):
    with pytest.raises(ValidationError, match="binding"):
        asked(spec, action, {"error": None}, target_id="other")


@pytest.mark.parametrize(
    "action, answer",
    [
        (WorkerAction.RUN_CODE, {"code_result": CodeResult(run_id="8", ended=False, seconds=0.0)}),
        (WorkerAction.GET_CODE, {"code_result": CodeResult(run_id="8", ended=False, seconds=0.0)}),
        (WorkerAction.READ_FILE, {"file_data": "cm93cw=="}),  # more than was asked for
        (WorkerAction.READ_FILE, {"file_data": "no base64"}),
    ],
)
def test_an_answer_about_something_else_is_refused(spec, action, answer):
    with pytest.raises(ProviderError) as error:
        asked(spec, action, answer)
    assert error.value.code == "worker_reply_mismatch"


def test_the_end_of_a_file_is_shorter_than_asked_for(spec):
    for data, content in (("cg==", b"r"), ("", b"")):
        assert asked(spec, WorkerAction.READ_FILE, {"file_data": data})[1] == content
