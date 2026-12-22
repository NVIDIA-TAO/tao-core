# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dispatch session commands and one-use jobs through the same Intake tools."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.tools import ToolCall, ToolFailureKind
from khai.core.errors import ProviderError, ValidationError
from khai.core.interfaces.sandbox import MAX_SESSION_ARGV_BYTES
from khai.core.validation import digest
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolRegistry
from khai.harness.tools.sandbox import execution_bindings

_APPROVAL = "a" * 32
_ARGV = ["python3", "script.py", "$HOME", "", "a b", "&&"]
_SESSION = SessionKey(scope=AccessScope(user_id="user", workspace_id="ws"), session_id="one")
_DONE = {"exit_code": 0, "cleanup": "confirmed", "stdout": "ok"}
_ROUTE = {"target": "h100", "approval_id": _APPROVAL}


class Turn:
    def __init__(self, *, cpu=True, gpu=True, targets=True):
        self.cpu = SimpleNamespace(
            session_workspace=True, writable=(), run=AsyncMock(return_value=dict(_DONE)),
            run_process=AsyncMock(return_value=dict(_DONE)), run_argv=AsyncMock(return_value=dict(_DONE)),
            describe=lambda _: {
                "persistent": True, "available": False, "backend": "openshell",
                "inputs_at_grant": [{"index": 0}], "work_id": "d" * 64,
            },
        )
        self.gpu = SimpleNamespace(
            run=AsyncMock(return_value=dict(_DONE)), run_process=AsyncMock(return_value=dict(_DONE)),
            describe=lambda _: {"available": True, "worker": "gpu", "seconds_remaining": 25},
            release=AsyncMock(),
        )
        self.targets = SimpleNamespace(
            registered=True, target_profiles={"h100": ("pytorch", "scratch"), "thor": ("edge",)},
            request=AsyncMock(return_value={"state": "pending", "approval_id": _APPROVAL}),
            resolve=AsyncMock(return_value=("python", {**_ROUTE, "script": "print(1)"})),
            execute=AsyncMock(return_value=dict(_DONE)), describe=AsyncMock(return_value={"h100": {}}),
        )
        self.store = SimpleNamespace(
            start=AsyncMock(), reserve_process=AsyncMock(return_value=None), finish=AsyncMock(),
        )
        self.events = []
        self.ctx = ToolContext(
            owner="gateway", session=_SESSION, on_tool=lambda *args: self.events.append(args),
        )
        tools = execution_bindings(
            self.cpu if cpu else None, self.gpu if gpu else None, targets=self.targets if targets else None,
            managed=True, provenance=self.store, unified=True,
        )
        self.names = {binding.ref.name for binding in tools}
        self.bash = next(b.definition for b in tools if b.ref.name == "exec_bash")
        assert len(self.names) == len(tools)
        self.dispatcher = ToolDispatcher(ToolRegistry(tools))
        self.context = DispatchContext(
            allowed_tools=tuple(binding.ref for binding in tools), tool_context=self.ctx,
            tool_timeout_seconds=5,
        )

    async def call(self, name, **args):
        call = ToolCall(call_id="one", name=name, arguments=args)
        return await self.dispatcher.invoke(call, self.context)

    @property
    def record(self):
        return self.store.finish.await_args.args[1]

    def assert_no_local(self):
        self.cpu.run.assert_not_awaited()
        self.cpu.run_argv.assert_not_awaited()
        self.cpu.run_process.assert_not_awaited()
        self.gpu.run.assert_not_awaited()
        self.gpu.run_process.assert_not_awaited()


@pytest.mark.parametrize("cpu,gpu,targets", [
    (True, True, True), (False, True, True), (True, False, True), (True, True, False),
    (True, False, False), (False, True, False), (False, False, True),
])
def test_discovery_and_literal_commands_follow_enrolled_routes(cpu, gpu, targets):
    async def run():
        turn = Turn(cpu=cpu, gpu=gpu, targets=targets)
        assert {"exec_python", "exec_bash"} <= turn.names
        assert {"start_process", "read_process", "list_processes", "stop_process"}.isdisjoint(turn.names)
        assert {"request_id", "yield_ms", "process"} <= turn.bash.input_schema["properties"].keys()
        assert {"exec_command", "copy_project", "apply_patch", "workspace_diff"}.isdisjoint(turn.names)
        assert ("project" in turn.bash.input_schema["properties"]) is cpu
        assert {"inspect_reference", "compare_results"}.isdisjoint(turn.names)
        assert ("read_file" in turn.names) is cpu
        assert "ask_approval" not in turn.names
        discovery = (await turn.call("execution_environments")).output
        assert ("scratch" in discovery) is cpu
        assert ("pytorch" in discovery) is gpu
        assert ("targets" in discovery) is targets
        if cpu:
            assert discovery["scratch"] == {"backend": "openshell", "persistent": True, "available": False}
        default = await turn.call("exec_bash", argv=_ARGV)
        assert default.ok is (cpu or gpu)
        if default.ok:
            assert turn.record.request["tool"] == "exec_bash"
            assert turn.record.request["interpreter"] == "argv"
        if cpu:
            turn.cpu.run_argv.assert_awaited_once_with(turn.ctx.execution_owner, tuple(_ARGV), 120)
            assert turn.record.request["environment"] == "scratch"
            assert turn.record.request["inputs_at_grant"][0]["index"] == 0
        elif gpu:
            assert turn.record.request["environment"] == "pytorch"
        if gpu:
            result = await turn.call("exec_bash", argv=_ARGV, environment="pytorch", artifacts=["result"])
            assert result.ok
            owner, language, source, _, selected, _ = turn.gpu.run.await_args.args
            assert (owner, language, selected) == (turn.ctx.execution_owner, "argv", ("result",))
            assert json.loads(source) == _ARGV
            assert turn.record.request["script_sha256"] == digest(_ARGV)
            assert turn.record.request["runtime"]["timeout_seconds"] == 25
            assert "inputs_at_grant" not in turn.record.request
        if targets:
            for profile in ("scratch", "pytorch"):
                response = await turn.call("exec_bash", **_ROUTE, environment=profile, argv=_ARGV)
                assert response.ok
                assert turn.targets.execute.await_args.args[1] == "argv"
                assert turn.record.request["environment"] == "h100"
                assert turn.record.request["runtime"]["profile"] == profile
                assert turn.record.request["runtime"]["timeout_seconds"] == 300
                assert "inputs_at_grant" not in turn.record.request
            result = await turn.call("exec_bash", approval_id=_APPROVAL)
            assert result.ok and turn.targets.execute.await_args.args[1] == "python"
            assert turn.record.request["interpreter"] == "python"
            assert turn.record.request["runtime"]["profile"] == "pytorch"
            assert turn.targets.execute.await_count == 3
        assert turn.cpu.run_argv.await_count == int(cpu)
        assert turn.gpu.run.await_count == int(gpu) + int(gpu and not cpu)
        assert all(message == "private arguments" for name, message in turn.events if name == "exec_bash")

    asyncio.run(run())


def test_cached_target_discovery_keeps_session_grants_and_budget_live():
    async def run():
        turn = Turn()
        target = {"target": "h100", "environment": "pytorch"}
        fresh = (await turn.call("execution_environments", **target, refresh=True)).output
        turn.targets.describe.assert_awaited_once_with(turn.ctx.execution_owner, **target, refresh=True)
        assert fresh["pytorch"]["seconds_remaining"] == 25
        assert not fresh["scratch"]["available"]

        turn.cpu.describe = lambda _: {"available": True}
        turn.gpu.describe = lambda _: {"available": False, "seconds_remaining": 0}
        turn.targets.describe.return_value = {"h100": {"cached": True, "readiness": "ready"}}
        cached = (await turn.call("execution_environments", **target)).output
        turn.targets.describe.assert_awaited_with(turn.ctx.execution_owner, **target, refresh=False)
        assert cached["targets"] == turn.targets.describe.return_value
        assert cached["scratch"]["available"]
        assert cached["pytorch"] == {"available": False, "seconds_remaining": 0}
        turn.targets.request.assert_not_awaited()
        turn.targets.execute.assert_not_awaited()
        turn.assert_no_local()

    asyncio.run(run())


def test_combined_bindings_reject_incompatible_or_missing_providers():
    turn = Turn()
    with pytest.raises(ValueError):
        execution_bindings(None, managed=True, provenance=turn.store, unified=True)
    with pytest.raises(ValueError):
        execution_bindings(turn.cpu, turn.gpu, managed=True, unified=True)
    with pytest.raises(ValueError):
        execution_bindings(turn.cpu, turn.gpu, provenance=turn.store, unified=True)
    turn.targets.registered = False
    with pytest.raises(ValueError):
        execution_bindings(turn.cpu, managed=True, targets=turn.targets, provenance=turn.store, unified=True)
    turn.cpu.disposable = True
    with pytest.raises(ValueError):
        execution_bindings(turn.cpu, turn.gpu, managed=True, provenance=turn.store, unified=True)


@pytest.mark.parametrize("tool,language", [("exec_python", "python"), ("exec_bash", "bash")])
def test_explicit_target_takes_precedence_over_like_named_session_profile(tool, language):
    async def run():
        turn = Turn()
        for environment in ("scratch", "pytorch"):
            args = {"environment": environment, "script": "private"}
            assert (await turn.call(tool, **_ROUTE, **args)).ok
            assert turn.targets.execute.await_args.args[1] == language
            assert turn.record.request["environment"] == "h100"
            assert turn.record.request["runtime"]["profile"] == environment
            assert (await turn.call(tool, **args)).ok
            assert turn.record.request["environment"] == environment
        assert turn.targets.execute.await_count == 2
        turn.cpu.run.assert_awaited_once_with(turn.ctx.execution_owner, language, "private", 120)
        assert turn.gpu.run.await_args.args[1:3] == (language, "private")
        assert turn.events == [(tool, "private arguments")] * 4

    asyncio.run(run())


def test_conflicting_arguments_cannot_choose_a_different_executor():
    async def run():
        turn = Turn()
        for tool, args in (
            ("exec_bash", {}),
            ("exec_bash", {"project": {"input_index": 0}, "script": "echo x"}),
            ("exec_bash", {"project": {"input_index": 0}, "argv": _ARGV}),
            ("exec_bash", {"project": {"input_index": 0}, "target": "h100"}),
            ("exec_bash", {"project": {"input_index": 0}, "approval_id": _APPROVAL}),
            ("exec_bash", {"project": {"input_index": 0}, **_ROUTE, "argv": _ARGV}),
            ("exec_bash", {"project": {"input_index": 0}, "environment": "pytorch"}),
            ("exec_bash", {"project": {"input_index": 0}, "timeout_seconds": 30}),
            ("exec_python", {"project": {"input_index": 0}, "script": "pass"}),
            ("exec_bash", {"script": "echo test", "argv": _ARGV}),
            ("exec_bash", {"script": "echo test", "argv": _ARGV, **_ROUTE}),
            ("exec_bash", {"argv": _ARGV, "interpreter": "bash"}),
            ("exec_bash", {"argv": _ARGV, "mode": "optimized", **_ROUTE}),
            ("exec_python", {"argv": _ARGV}),
            ("exec_bash", {"target": "h100", "argv": _ARGV, "approval_id": ""}),
            ("exec_bash", {"approval_id": _APPROVAL, "argv": _ARGV}),
            ("exec_bash", {"approval_id": _APPROVAL, "environment": "scratch"}),
            ("exec_bash", {**_ROUTE, "environment": "edge", "argv": _ARGV}),
            ("exec_bash", {"inputs": {}, "argv": _ARGV}),
            ("exec_bash", {"argv": _ARGV, "artifacts": ["a"]}),
            ("exec_python", {"script": "s", "environment": "scratch", "artifacts": ["a"]}),
            ("exec_python", {"script": "s", "environment": "edge"}),
            ("exec_bash", {"script": "s", "target": "h100", "environment": "edge"}),
            ("exec_bash", {"script": "s", "approval_id": _APPROVAL}),
            ("exec_bash", {"request_id": "r", "target": "h100", "script": "s"}),
            ("exec_python", {"request_id": "r", "target": "h100", "script": "s"}),
            ("exec_bash", {"request_id": "r", "target": "h100", "argv": _ARGV}),
            ("exec_bash", {"request_id": "r", "approval_id": _APPROVAL, "environment": "pytorch"}),
            ("exec_bash", {"request_id": "r", "project": {"input_index": 0}}),
            ("exec_bash", {"request_id": "r", "approval_id": _APPROVAL, "script": "s"}),
            ("exec_bash", {"process": {}, "approval_id": _APPROVAL}),
            ("exec_bash", {"process": {}, "target": "h100", "argv": _ARGV}),
            ("exec_bash", {"process": {}, "argv": _ARGV}),
            ("exec_bash", {"process": {}, "environment": "scratch"}),
            ("exec_bash", {"process": {}, "project": {"input_index": 0}}),
            ("exec_bash", {"process": {}, "timeout_seconds": 20}),
            ("exec_bash", {"yield_ms": 0, "approval_id": _APPROVAL}),
            ("exec_python", {"request_id": "r", "approval_id": _APPROVAL}),
        ):
            result = await turn.call(tool, **args)
            assert result.failure.kind == ToolFailureKind.INVALID_ARGUMENTS
        turn.store.start.assert_not_awaited()
        turn.store.reserve_process.assert_not_awaited()
        turn.targets.resolve.assert_not_awaited()
        turn.targets.request.assert_not_awaited()
        turn.targets.execute.assert_not_awaited()
        turn.assert_no_local()

    asyncio.run(run())


def test_target_approval_and_size_limits_apply_independently_of_workspace():
    async def run():
        turn = Turn()
        argv = ["command", "a" * MAX_SESSION_ARGV_BYTES]
        assert not (await turn.call("exec_bash", argv=argv)).ok
        assert not (await turn.call("exec_bash", environment="pytorch", argv=argv)).ok
        args = {"target": "h100", "environment": "pytorch", "argv": argv, "timeout_seconds": 411}
        pending = await turn.call("exec_bash", **args)
        assert pending.ok and pending.output["state"] == "pending"
        turn.targets.execute.assert_not_awaited()
        turn.store.start.assert_not_awaited()
        turn.targets.execute.side_effect = ValidationError("target_rejected", "Denied")
        result = await turn.call("exec_bash", approval_id=_APPROVAL, **args)
        assert result.failure.details["code"] == "target_rejected"
        assert turn.targets.execute.await_args.args[2]["timeout_seconds"] == 411
        turn.targets.resolve.side_effect = ValidationError("target_rejected", "Denied")
        assert not (await turn.call("exec_bash", approval_id=_APPROVAL)).ok
        assert turn.record.state == "rejected"
        turn.assert_no_local()

    asyncio.run(run())


@pytest.mark.parametrize("cpu", [True, False])
def test_processes_restore_stored_approvals_and_honor_explicit_routes(cpu):
    async def run():
        turn = Turn(cpu=cpu)
        args = {"approval_id": _APPROVAL, "request_id": "approved"}
        first = await turn.call("exec_bash", **args)
        assert first.output["state"] == "succeeded"
        assert first.output["environment"] == "pytorch" and first.output["target"] == "h100"
        assert (await turn.call("exec_bash", **args)).output["handle"] == first.output["handle"]
        turn.targets.resolve.assert_awaited_once()
        explicit = await turn.call(
            "exec_bash", **_ROUTE, argv=_ARGV, environment="scratch",
            request_id="argv",
        )
        assert explicit.output["state"] == "succeeded" and explicit.output["environment"] == "scratch"
        assert turn.targets.execute.await_count == 2
        turn.assert_no_local()
        local = await turn.call("exec_bash", script="ls", request_id="local")
        assert local.output["environment"] == ("scratch" if cpu else "pytorch")
        if cpu:
            turn.cpu.run_process.assert_awaited_once()
        else:
            turn.gpu.run_process.assert_awaited_once()
        assert turn.events == [("exec_bash", "private arguments")] * 4

    asyncio.run(run())


def test_session_required_and_failures_never_change_route_or_cross_revoke_grants():
    async def run():
        turn = Turn()
        turn.gpu.run.side_effect = ProviderError("gpu_unavailable", "Grant expired")
        failed = await turn.call("exec_python", script="pass", environment="pytorch")
        assert failed.failure.details["code"] == "gpu_unavailable"
        turn.cpu.run.assert_not_awaited()
        turn.targets.execute.assert_not_awaited()
        turn.cpu.run.return_value = {**_DONE, "workspace_reset": True}
        assert (await turn.call("exec_python", script="pass")).ok
        turn.gpu.release.assert_not_awaited()
        turn.ctx.session = None
        assert not (await turn.call("execution_environments")).ok
        assert not (await turn.call("exec_bash", approval_id=_APPROVAL)).ok
        assert not (await turn.call("exec_python", script="pass", environment="pytorch")).ok
        assert not (await turn.call("exec_python", script="pass")).ok
        turn.targets.resolve.assert_not_awaited()
        turn.gpu.run.assert_awaited_once()
        turn.cpu.run.assert_awaited_once()

    asyncio.run(run())


def test_managed_gpu_argv_uses_literal_job_and_journals_final_output():
    async def scenario():
        turn = Turn()
        started = await turn.call(
            "exec_bash", environment="pytorch", argv=_ARGV, request_id="gpu", artifacts=["result"],
        )
        assert started.output["state"] == "succeeded"
        assert started.output["events"][0] == {"stream": "stdout", "text": "ok"}
        turn.gpu.run_process.assert_awaited_once()
        owner, language, source, timeout, artifacts, _, stop = turn.gpu.run_process.await_args.args
        assert owner == turn.ctx.execution_owner and language == "argv"
        assert json.loads(source) == _ARGV and timeout == 300 and artifacts == ("result",)
        assert not stop.is_set()
        assert turn.record.request["tool"] == "exec_bash" and turn.record.request["interpreter"] == "argv"
        assert turn.record.request["script_sha256"] == digest(_ARGV)
        turn.gpu.run.assert_not_awaited()
        turn.cpu.run_argv.assert_not_awaited()
        turn.targets.execute.assert_not_awaited()
        turn.store.start.assert_not_awaited()
        turn.store.reserve_process.assert_awaited_once()

    asyncio.run(scenario())
