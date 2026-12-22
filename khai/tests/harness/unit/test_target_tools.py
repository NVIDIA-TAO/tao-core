# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent-level worker contracts exercised through the production dispatcher and process group."""

import asyncio
import hashlib
import shlex
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.targets import TARGET_PAGE_SIZE
from khai.core.contracts.tools import ToolCall, ToolFailureKind
from khai.core.errors import ProviderError, ValidationError
from khai.core.validation import digest
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolRegistry
from khai.harness.tools.sandbox import command_preview, execution_bindings

SESSION = SessionKey(scope=AccessScope(user_id="user", workspace_id="ws"), session_id="one")
APPROVAL = "a" * 32
SOURCE = "b" * 64
OUTPUT = "c" * 64
JOB = "d" * 32
MANIFEST = "e" * 64
ARGV = ["tool", "one arg", ";echo unsafe", "$HOME", ""]
PROFILES = {
    "cpu-prep": ("cpu",), "thor-0": ("khai-deploy",),
    "h100-0": ("torch", "khai-deploy"), "h100-1": ("torch", "khai-deploy"),
}
REMOTE = {"target": "edge_gpu", "approval_id": APPROVAL}
FINISHED = {
    "job_id": JOB, "manifest_sha256": MANIFEST, "cleanup": "confirmed",
    "exit_code": 0, "stdout": "stdout", "stderr": "stderr", "duration_ms": 123,
    "artifacts": [{"name": "check.bin", "artifact_id": OUTPUT, "sha256": OUTPUT, "size": 10}],
}


class Turn:
    def __init__(self, local=True, session=SESSION, *, profiles=None, local_gpu=True):
        self.store = SimpleNamespace(
            start=AsyncMock(), reserve_process=AsyncMock(return_value=None), finish=AsyncMock(),
        )
        self.scratch = SimpleNamespace(
            writable=(), describe=lambda _: {}, run=AsyncMock(), run_process=AsyncMock(),
        )
        self.gpu = SimpleNamespace(
            describe=lambda _: {"available": False}, run=AsyncMock(), run_process=AsyncMock(),
        )
        self.targets = SimpleNamespace(
            request=AsyncMock(return_value={"approval_id": APPROVAL, "state": "pending"}),
            describe=AsyncMock(return_value={"host_cpu": {"available": True, "approval_required": True}}),
            execute=AsyncMock(return_value=FINISHED.copy()),
        )
        if profiles is not None:
            self.targets.target_profiles = profiles
        bindings = execution_bindings(
            self.scratch if local else None, self.gpu if local and local_gpu else None,
            managed=True, provenance=self.store, targets=self.targets,
        )
        self.dispatcher = ToolDispatcher(ToolRegistry(bindings))
        self.previews = []
        self.ctx = ToolContext(
            owner="owner", session=session,
            on_tool_activity=lambda call, result: self.previews.append(command_preview(call, result)),
        )
        self.context = DispatchContext(
            allowed_tools=tuple(b.ref for b in bindings), tool_timeout_seconds=5, tool_context=self.ctx,
        )

    async def call(self, name, **args):
        return await self.dispatcher.invoke(ToolCall(call_id="one", name=name, arguments=args), self.context)

    def check_no_local(self):
        for provider in (self.scratch, self.gpu):
            provider.run.assert_not_awaited()
            provider.run_process.assert_not_awaited()


def test_target_only_configuration_requires_worker_and_offers_no_local_paths():
    turn = Turn(local=False)
    tools = {t.name for t in turn.context.allowed_tools}
    assert tools == {"exec_bash", "exec_python", "execution_environments"}
    found = asyncio.run(turn.call("execution_environments"))
    assert found.output == {"owner": turn.ctx.execution_owner, "targets": turn.targets.describe.return_value}
    turn.targets.describe.assert_awaited_once_with(turn.ctx.execution_owner)
    assert not asyncio.run(turn.call("exec_bash", script="echo hello")).ok
    assert not asyncio.run(turn.call("exec_python", request_id="r", script="x")).ok
    turn.targets.execute.assert_not_awaited()
    assert asyncio.run(turn.call("exec_bash", script="echo hello", **REMOTE)).ok
    with pytest.raises(ValueError):
        execution_bindings(None, targets=turn.targets, managed=True)
    with pytest.raises(ValueError):
        execution_bindings(turn.scratch, targets=turn.targets, provenance=turn.store)


@pytest.mark.parametrize(("tool", "interpreter", "target", "source"), [
    ("exec_bash", "argv", "edge_gpu", {"argv": ARGV}),
    ("exec_python", "python", "host_gpu", {"script": "print('private')"}),
    ("exec_bash", "bash", "host_cpu", {"script": "echo private", "timeout_seconds": 17}),
])
def test_exact_job_on_every_entry_point_with_scoped_approval_and_content_free_receipt(
    tool, interpreter, target, source,
):
    turn = Turn()
    args = {"target": target, **source, "inputs": {"private.bin": SOURCE}, "artifacts": ["check.bin"]}
    expected = {"timeout_seconds": 300, **args}
    events = []
    turn.ctx.on_tool = lambda name, summary: events.append((name, summary))
    requested = asyncio.run(turn.call(tool, **args))
    assert requested.ok and requested.output == {"state": "pending", "approval_id": APPROVAL}
    assert events == [(tool, "private arguments")]
    assert turn.previews == [None, None]
    turn.store.start.assert_not_awaited()
    turn.store.finish.assert_not_awaited()
    turn.targets.request.assert_awaited_once_with(turn.ctx.execution_owner, interpreter, expected)
    turn.targets.execute.assert_not_awaited()

    response = asyncio.run(turn.call(tool, **args, approval_id=APPROVAL))
    assert response.ok and response.output["stdout"] == "stdout"
    assert response.output["artifacts"][0]["artifact_id"] == OUTPUT
    owner, kind, payload, progress, stop = turn.targets.execute.await_args.args
    assert owner == turn.ctx.execution_owner and kind == interpreter
    assert payload == {**expected, "approval_id": APPROVAL}
    assert callable(progress) and not stop.is_set()
    assert turn.previews[-2]["target"] == target
    assert turn.previews[-2]["script"] == source.get("script", shlex.join(ARGV))
    assert turn.store.start.await_args.args[0] == SESSION
    record = turn.store.finish.await_args.args[1]
    assert record.request["environment"] == target and record.request["interpreter"] == interpreter
    assert tuple(record.request["runtime"]["inputs"]) == (SOURCE,)
    assert record.request["runtime"]["approval_id"] == APPROVAL
    assert record.request["runtime"]["timeout_seconds"] == expected["timeout_seconds"]
    sha = digest(ARGV) if "argv" in source else hashlib.sha256(source["script"].encode()).hexdigest()
    assert record.request["script_sha256"] == sha
    assert record.result["manifest_sha256"] == MANIFEST and record.result["job_id"] == JOB
    assert record.result["artifacts"][0]["id"] == OUTPUT
    for private in ("private", "unsafe", "check.bin"):
        assert private not in str(record.to_dict())
    turn.check_no_local()


def test_inconsistent_routes_or_approval_shapes_are_rejected_before_execution():
    async def scenario():
        turn = Turn()
        assert (await turn.call("execution_environments")).output.keys() == {
            "owner", "targets", "pytorch", "scratch",
        }
        process = {"request_id": "r"}
        for name, args in [
            ("exec_bash", {"argv": ARGV}),
            ("exec_bash", {"argv": ARGV, "environment": "pytorch"}),
            ("exec_python", {"script": "x", "approval_id": APPROVAL}),
            ("exec_python", {"script": "x", "inputs": {"x": SOURCE}}),
            ("exec_python", {"script": "x", "target": "host_cpu", "approval_id": "invalid"}),
            ("exec_bash", {**REMOTE, "script": "x", "target": "my-server"}),
            ("exec_bash", {**REMOTE, "script": "x", "environment": "pytorch"}),
            ("exec_bash", {**REMOTE, "script": "x", "estimated_seconds": 5}),
            ("exec_bash", {**REMOTE, "argv": ARGV, "inputs": {"name": "not-an-id"}}),
            ("exec_bash", {**REMOTE, "argv": ARGV, "script": "x"}),
            ("exec_bash", {"approval_id": APPROVAL, "timeout_seconds": 10}),
            ("exec_bash", {"approval_id": APPROVAL, "inputs": {"ref": SOURCE}}),
            ("exec_bash", REMOTE),
            ("exec_bash", {**REMOTE, "argv": []}),
            ("exec_bash", {**REMOTE, "argv": [""]}),
            ("exec_bash", {**REMOTE, "argv": ARGV, "timeout_seconds": 601}),
            ("exec_bash", {**REMOTE, "interpreter": "argv", "argv": ARGV}),
            ("exec_python", {"target": "host_cpu", "argv": ARGV}),
            ("exec_bash", {"target": "host_cpu", "script": "x", "argv": ARGV}),
            ("exec_python", {"target": "host_gpu", "script": "x", "mode": "optimized"}),
            ("exec_bash", {"target": "host_cpu", "script": "x", "expected_settings": {"seed": 10}}),
            ("exec_bash", {**process, "target": "host_cpu", "argv": ARGV}),
            ("execution_environments", {"cursor": 0}),
            ("execution_environments", {"target": "host_gpu"}),
            ("execution_environments", {"refresh": True}),
            ("exec_bash", {"yield_ms": 1, "approval_id": APPROVAL}),
            ("exec_python", {**process, "script": "x", "target": "host_cpu"}),
            ("exec_bash", {**process, "script": "x", "target": "host_cpu"}),
            ("exec_bash", {**process, "argv": ARGV}),
            ("exec_bash", {**process, **REMOTE, "argv": ARGV, "script": "x"}),
            ("exec_bash", {**process, **REMOTE, "argv": ARGV, "environment": "scratch"}),
            ("exec_bash", {**process, **REMOTE, "argv": ARGV, "interpreter": "python"}),
        ]:
            result = await turn.call(name, **args)
            assert not result.ok and result.failure.kind == ToolFailureKind.INVALID_ARGUMENTS, (name, args)
        turn.targets.request.assert_not_awaited()
        turn.targets.execute.assert_not_awaited()
        turn.check_no_local()

    asyncio.run(scenario())


def test_review_failure_never_falls_back_to_local_execution_or_records_a_launch():
    turn = Turn()
    turn.targets.request.side_effect = ValidationError("target_rejected", "Unavailable")
    result = asyncio.run(turn.call("exec_python", target="host_cpu", script="pass"))
    assert result.failure.details == {"code": "target_rejected"}
    turn.targets.request.assert_awaited_once()
    turn.targets.execute.assert_not_awaited()
    turn.store.start.assert_not_awaited()
    turn.check_no_local()


def test_target_rejection_and_failed_intent_never_fall_back_to_another_executor():
    turn = Turn()
    turn.targets.execute.side_effect = ValidationError("target_rejected", "Approval expired.")
    result = asyncio.run(turn.call("exec_bash", **REMOTE, argv=ARGV))
    assert result.failure.details == {"code": "target_rejected"}
    assert turn.store.finish.await_args.args[1].state == "rejected"
    turn.store.start.side_effect = ProviderError("unavailable", "Storage error")
    assert not asyncio.run(turn.call("exec_python", **REMOTE, script="x")).ok
    turn.targets.execute.assert_awaited_once()
    turn.check_no_local()
    anonymous = Turn(session=None)
    assert not asyncio.run(anonymous.call("exec_bash", **REMOTE, argv=ARGV)).ok
    assert not asyncio.run(anonymous.call(
        "exec_bash", target="edge_gpu", argv=ARGV,
    )).ok
    anonymous.targets.execute.assert_not_awaited()
    anonymous.targets.request.assert_not_awaited()


@pytest.mark.parametrize(("interpreter", "source"), [
    ("argv", {"argv": ARGV}), ("bash", {"script": "echo hello"}), ("python", {"script": "print(2)"}),
])
def test_target_process_cancellation_confirms_cleanup_and_reports_both_final_streams(interpreter, source):
    async def scenario():
        async def execute(owner, language, args, progress, stop):
            assert language == interpreter and owner == turn.ctx.execution_owner
            assert args == {**REMOTE, **source, "inputs": {}, "artifacts": [], "timeout_seconds": 300}
            progress({"job_id": JOB})
            await stop.wait()
            return {**FINISHED, "exit_code": None, "stopped": "cancelled"}

        turn = Turn(local=False)
        turn.targets.execute.side_effect = execute
        tool = "exec_python" if interpreter == "python" else "exec_bash"
        args = {"request_id": "r", "yield_ms": 0, **REMOTE, **source}
        first = await turn.call(tool, **args)
        handle = first.output["handle"]
        assert first.output["state"] == "running"
        assert (await turn.call(tool, **args)).output["handle"] == handle
        assert not (await turn.call("exec_bash", **REMOTE, argv=ARGV)).ok
        done = await turn.call("exec_bash", process={"handle": handle, "stop_request_id": "s"})
        assert done.output["state"] == "stopped" and done.output["cleanup"] == "confirmed"
        assert done.output["environment"] == "edge_gpu"
        assert [e["text"] for e in done.output["events"]] == ["stdout", "stderr"]
        receipt = await turn.call("exec_bash", process={"handle": handle})
        assert receipt.output["provenance_id"] == handle
        record = turn.store.finish.await_args.args[1]
        assert record.request["tool"] == tool and record.request["interpreter"] == interpreter
        turn.targets.execute.assert_awaited_once()
        turn.check_no_local()

    asyncio.run(scenario())


def test_worker_errors_are_distinct_from_unknown_outcomes_in_history():
    async def scenario():
        turn = Turn(local=False)
        turn.targets.execute.return_value = {
            "job_id": JOB, "manifest_sha256": MANIFEST, "exit_code": None,
            "error": "capability_mismatch", "cleanup": "confirmed",
        }
        result = await turn.call("exec_python", request_id="r", **REMOTE, script="x")
        assert result.output["state"] == "failed"
        assert result.output["error"] == "capability_mismatch"
        assert turn.store.finish.await_args.args[1].state == "failed"
        turn.targets.execute.return_value = {"job_id": JOB, "cleanup": "uncertain"}
        result = await turn.call("exec_bash", **REMOTE, argv=ARGV)
        assert result.failure.details["outcome"] == "unknown"
        assert turn.store.finish.await_args.args[1].state == "unknown"
        turn.check_no_local()

    asyncio.run(scenario())


def test_largest_artifact_batch_and_escaped_logs_fit_the_result_window():
    turn = Turn()
    stream = "head" + "\0" * 8184 + "tail"
    files = [
        {"name": f"dir{i}/" + "a" * 250 + "/" + "b" * 250, "size": 1, "artifact_id": OUTPUT, "sha256": OUTPUT}
        for i in range(16)
    ]
    turn.targets.execute.return_value = {
        **FINISHED, "stdout": stream, "stderr": stream, "artifacts": files, "runtime": {"data": "x" * 4096},
    }
    result = asyncio.run(turn.call("exec_bash", **REMOTE, argv=ARGV, artifacts=[a["name"] for a in files]))
    assert result.ok and result.output["truncated"] and len(result.output["artifacts"]) == 16
    for name in ("stdout", "stderr"):
        assert result.output[name].startswith("head") and result.output[name].endswith("tail")


def test_frozen_job_uses_private_source_without_changing_the_call_or_exposing_it_to_observers():
    turn = Turn()
    source = "print('redacted implementation')"
    stored = {**REMOTE, "script": source, "timeout_seconds": 77, "inputs": {}, "artifacts": []}
    turn.targets.resolve = AsyncMock(return_value=("python", stored))
    events = []
    turn.ctx.on_tool = lambda name, summary: events.append(summary)
    turn.ctx.on_script_progress = events.append
    result = asyncio.run(turn.call("exec_bash", approval_id=APPROVAL))
    assert result.ok
    turn.targets.resolve.assert_awaited_once_with(turn.ctx.execution_owner, APPROVAL)
    assert turn.targets.execute.await_args.args[1:3] == ("python", stored)
    assert events == ["private arguments"]
    assert turn.previews[0] == {"tool": "exec_bash", "script": "Launch the approved worker job"}
    visible = [turn.previews, result.to_dict(), turn.store.start.await_args]
    assert "redacted implementation" not in str(visible)
    record = turn.store.finish.await_args.args[1]
    assert record.request["script_sha256"] == hashlib.sha256(source.encode()).hexdigest()
    turn.targets.resolve.return_value = ("python", {"script": source, "approval_id": APPROVAL})
    assert not asyncio.run(turn.call("exec_bash", approval_id=APPROVAL)).ok
    turn.targets.execute.assert_awaited_once()
    turn.check_no_local()


@pytest.mark.parametrize(("tool", "interpreter", "source", "selection"), [
    ("exec_python", "python", {"script": "print('x')"}, {"target": "h100-1", "environment": "khai-deploy"}),
    ("exec_bash", "bash", {"script": "pwd"}, {"target": "cpu-prep"}),
    ("exec_bash", "argv", {"argv": ARGV}, {"target": "thor-0", "environment": "khai-deploy"}),
])
def test_named_selection_is_identical_at_review_and_launch(tool, interpreter, source, selection):
    turn = Turn(local=False, profiles=PROFILES)
    args = {**selection, **source}
    assert asyncio.run(turn.call(tool, **args)).ok
    expected = {"timeout_seconds": 300, "inputs": {}, "artifacts": [], **args}
    turn.targets.request.assert_awaited_once_with(turn.ctx.execution_owner, interpreter, expected)
    assert asyncio.run(turn.call(tool, approval_id=APPROVAL, **args)).ok
    assert turn.targets.execute.await_args.args[:3] == (
        turn.ctx.execution_owner, interpreter, {**expected, "approval_id": APPROVAL},
    )
    assert turn.previews[-2].get("environment") == selection.get("environment")
    record = turn.store.finish.await_args.args[1]
    assert record.request["environment"] == selection["target"]
    assert record.request["runtime"]["profile"] == selection.get("environment", "cpu")
    turn.check_no_local()


def test_named_discovery_pages_defaults_and_limits_refresh_to_one_allowed_profile():
    async def scenario():
        profiles = {f"gpu-{n}": ("torch",) for n in range(TARGET_PAGE_SIZE)}
        profiles.update(PROFILES)
        turn = Turn(local=False, profiles=profiles)
        for tool in turn.dispatcher.definitions_for(turn.context.allowed_tools):
            fields = tool.input_schema["properties"]
            assert set(fields["target"]["enum"]) == profiles.keys()
            assert set(fields["environment"]["enum"]) == {"torch", "cpu", "khai-deploy"}

        owner = turn.ctx.execution_owner
        turn.targets.describe.return_value = {"gpu-0": {"available": True}}
        first = await turn.call("execution_environments")
        assert first.output == {
            "owner": owner, "targets": turn.targets.describe.return_value, "next_cursor": TARGET_PAGE_SIZE,
        }
        turn.targets.describe.assert_awaited_once_with(owner, cursor=0)
        last = await turn.call("execution_environments", cursor=first.output["next_cursor"], refresh=False)
        turn.targets.describe.assert_awaited_with(owner, cursor=TARGET_PAGE_SIZE)
        assert "next_cursor" not in last.output

        choices = (
            {}, {"environment": "khai-deploy"}, {"refresh": False},
            {"refresh": True}, {"environment": "khai-deploy", "refresh": True},
        )
        for choice in choices:
            found = await turn.call("execution_environments", target="h100-0", **choice)
            assert found.ok and "next_cursor" not in found.output
            turn.targets.describe.assert_awaited_with(
                owner, target="h100-0", environment=choice.get("environment"),
                refresh=choice.get("refresh", False),
            )
        for invalid in (
            {"cursor": -1}, {"cursor": len(profiles)}, {"cursor": 0, "target": "cpu-prep"},
            {"environment": "torch"}, {"target": "thor-0", "environment": "torch"}, {"target": "host_gpu"},
            {"refresh": True}, {"cursor": 0, "refresh": True}, {"target": "thor-0", "refresh": 1},
            {"target": "h100-0", "refresh": "false"}, {"target": "thor-0", "refresh": True, "cursor": 0},
            {"target": "thor-0", "refresh": True, "environment": "torch"},
        ):
            result = await turn.call("execution_environments", **invalid)
            assert result.failure.kind == ToolFailureKind.INVALID_ARGUMENTS
        assert turn.targets.describe.await_count == 2 + len(choices)

    asyncio.run(scenario())


@pytest.mark.parametrize(("local", "local_gpu"), [(False, False), (True, False), (True, True)])
def test_named_routing_rejects_mixed_profiles_ungranted_routes_and_approval_overrides(local, local_gpu):
    async def scenario():
        turn = Turn(local, profiles=PROFILES, local_gpu=local_gpu)
        route = {"target": "thor-0", "environment": "torch"}
        stored = {"request_id": "new", "approval_id": APPROVAL}
        for name, args in (
            ("exec_bash", {**route, "script": "x"}),
            ("exec_bash", {**route, "argv": ARGV, "approval_id": APPROVAL}),
            ("exec_bash", {**route, "script": "x", "approval_id": APPROVAL}),
            ("exec_python", {**route, "script": "x", "approval_id": APPROVAL}),
            ("exec_python", {**route, **stored, "script": "x"}),
            ("exec_bash", {**stored, "target": "h100-0"}),
            ("exec_bash", {**stored, "timeout_seconds": 300}),
            ("exec_bash", {**stored, "script": "x"}),
            ("exec_bash", {"approval_id": APPROVAL, "environment": "torch"}),
            ("exec_python", {"script": "x", "environment": "torch"}),
            ("exec_python", {"script": "x", "target": "thor-0", "approval_id": ""}),
            ("exec_python", {"script": "x", **REMOTE}),
            ("exec_bash", {
                "script": "x", "approval_id": APPROVAL, "target": "h100-0", "environment": "scratch",
            }),
        ):
            response = await turn.call(name, **args)
            assert response.failure.kind == ToolFailureKind.INVALID_ARGUMENTS, (name, args)
        if not local_gpu:
            assert not (await turn.call("exec_python", environment="pytorch", script="x")).ok
        if not local:
            assert not (await turn.call("exec_python", script="x")).ok
        turn.targets.request.assert_not_awaited()
        turn.targets.execute.assert_not_awaited()
        turn.check_no_local()

    asyncio.run(scenario())


def test_distinct_named_workers_overlap_with_private_replay_and_isolated_stop():
    async def scenario():
        started = {name: asyncio.Event() for name in ("h100-0", "h100-1")}
        stopped = set()

        async def execute(owner, language, args, progress, stop):
            target = args["target"]
            started[target].set()
            await stop.wait()
            stopped.add(target)
            return {**FINISHED, "exit_code": None, "stopped": "cancelled"}

        turn = Turn(profiles=PROFILES)
        turn.targets.execute.side_effect = execute
        source = "print('private stored job')"
        stored = {
            "script": source, "target": "h100-0", "environment": "khai-deploy", "approval_id": APPROVAL,
            "timeout_seconds": 99, "inputs": {}, "artifacts": [],
        }
        turn.targets.resolve = AsyncMock(return_value=("python", stored))
        launch = {"request_id": "first", "approval_id": APPROVAL, "yield_ms": 0}
        other = {
            "request_id": "second", "approval_id": "b" * 32, "yield_ms": 0,
            "target": "h100-1", "environment": "torch", "argv": ARGV,
        }
        first, second = await asyncio.gather(
            turn.call("exec_bash", **launch), turn.call("exec_bash", **other),
        )
        try:
            assert first.ok and second.ok
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in started.values())), 2)
            a, b = first.output["handle"], second.output["handle"]
            assert a != b
            assert first.output["environment"] == "khai-deploy"
            assert source not in str([turn.previews, turn.store.reserve_process.await_args_list])
            processes = (await turn.call("exec_bash", process={})).output["processes"]
            assert {p["target"] for p in processes if p["state"] == "running"} == started.keys()
            again = await turn.call("exec_bash", **launch)
            assert again.output["handle"] == a
            turn.targets.resolve.assert_awaited_once_with(turn.ctx.execution_owner, APPROVAL)
            assert turn.targets.execute.await_args_list[0].args[1:3] == ("python", stored)
            for conflict in (
                {**launch, "approval_id": "b" * 32},
                {**other, "request_id": "new", "environment": "khai-deploy"},
                {"request_id": "local", "script": "x"},
            ):
                failed = await turn.call("exec_bash", **conflict)
                assert failed.failure.kind == ToolFailureKind.TOOL_ERROR
            assert turn.targets.execute.await_count == 2
            turn.check_no_local()
            stranger = Turn(profiles=PROFILES, session=SessionKey(scope=SESSION.scope, session_id="two"))
            control = {"handle": a, "stop_request_id": "stop"}
            assert not (await stranger.call("exec_bash", process=control)).ok
            assert not stopped
            done = await turn.call("exec_bash", process=control)
            assert done.output["cleanup"] == "confirmed" and stopped == {"h100-0"}
            running = await turn.call("exec_bash", process={"handle": b, "wait_ms": 0})
            assert running.output["state"] == "running" and not running.output["stop_requested"]
            assert (await turn.call("exec_bash", **launch)).output["handle"] == a
            turn.targets.resolve.assert_awaited_once()
        finally:
            await turn.ctx.processes.close()
        assert stopped == started.keys()

    asyncio.run(scenario())


@pytest.mark.parametrize("legacy", [True, False])
def test_legacy_workers_and_local_processes_still_reserve_the_whole_turn(legacy):
    async def scenario():
        async def block(*args):
            await args[-1].wait()
            return {**FINISHED, "exit_code": None, "stopped": "cancelled"}

        turn = Turn(profiles=None if legacy else PROFILES)
        turn.scratch.run_process.side_effect = block
        turn.targets.execute.side_effect = block
        job = {"script": "x", "yield_ms": 0}
        route = REMOTE if legacy else {}
        first = await turn.call("exec_python", request_id="first", **job, **route)
        try:
            assert first.output["state"] == "running"
            assert "target" not in first.output
            other = "host_cpu" if legacy else "h100-0"
            result = await turn.call(
                "exec_python", request_id="next", target=other, approval_id=APPROVAL, **job,
            )
            assert result.failure.kind == ToolFailureKind.TOOL_ERROR
            turn.store.reserve_process.assert_awaited_once()
        finally:
            await turn.ctx.processes.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("controls", [{}, {"request_id": "p"}])
@pytest.mark.parametrize("profiles", [None, PROFILES])
def test_stored_job_denial_prevents_reservation_or_local_fallback(controls, profiles):
    turn = Turn(profiles=profiles)
    turn.targets.resolve = AsyncMock(side_effect=ValidationError("target_rejected", "Approval expired"))
    result = asyncio.run(turn.call("exec_bash", approval_id=APPROVAL, **controls))
    assert result.failure.details == {"code": "target_rejected"}
    turn.store.reserve_process.assert_not_awaited()
    turn.store.start.assert_not_awaited()
    turn.targets.execute.assert_not_awaited()
    turn.check_no_local()


def test_unknown_worker_cleanup_blocks_only_that_target_and_local_processes():
    async def scenario():
        turn = Turn(profiles={key: ("torch",) for key in ("h100-0", "h100-1")})
        job = {"script": "x"}
        selected = {"target": "h100-0", "approval_id": APPROVAL}
        turn.targets.execute.return_value = {"job_id": JOB, "cleanup": "uncertain"}
        first = await turn.call("exec_python", request_id="first", **job, **selected)
        assert first.output["state"] == "unknown" and first.output["environment"] == "torch"
        assert not (await turn.call("exec_python", request_id="same", **job, **selected)).ok
        assert not (await turn.call("exec_python", request_id="local", **job)).ok
        turn.targets.execute.return_value = FINISHED.copy()
        other = await turn.call(
            "exec_python", request_id="other", target="h100-1", approval_id="b" * 32, **job,
        )
        assert other.output["state"] == "succeeded" and other.output["target"] == "h100-1"
        assert turn.targets.execute.await_count == 2
        turn.check_no_local()

    asyncio.run(scenario())


def test_stored_legacy_job_with_request_id_keeps_review_private_and_resolves_once():
    async def scenario():
        turn = Turn(local=False)
        source = "print('private approved job')"
        stored = {**REMOTE, "script": source, "timeout_seconds": 77, "inputs": {}, "artifacts": []}
        turn.targets.resolve = AsyncMock(return_value=("python", stored))
        launch = {"approval_id": APPROVAL, "request_id": "launch"}
        result = await turn.call("exec_bash", **launch)
        assert result.output["state"] == "succeeded"
        repeated = await turn.call("exec_bash", **launch, yield_ms=0)
        assert repeated.output["handle"] == result.output["handle"]
        turn.targets.resolve.assert_awaited_once_with(turn.ctx.execution_owner, APPROVAL)
        turn.targets.execute.assert_awaited_once()
        assert turn.targets.execute.await_args.args[1:3] == ("python", stored)
        turn.store.reserve_process.assert_awaited_once()
        record = turn.store.finish.await_args.args[1]
        assert record.request["tool"] == "exec_bash" and record.request["interpreter"] == "python"
        assert source not in str([turn.previews, result.output, record])
        assert turn.previews[0] == {"tool": "exec_bash", "script": "Launch the approved worker job"}
        turn.check_no_local()

    asyncio.run(scenario())
