# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the bundled static inspection helper via ordinary skill and execution calls."""

import asyncio
import hashlib
import json
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from khai.core.contracts.scope import AccessScope, SessionKey
from khai.core.contracts.tools import ToolCall
from khai.harness.skills import SKILL_LOAD, load_skills
from khai.harness.tools.dispatcher import DispatchContext, ToolDispatcher
from khai.harness.tools.registry import ToolContext, ToolRegistry
from khai.harness.tools.sandbox import command_preview, execution_bindings


def inspect(sandbox, arguments, *, gpu=None, store=None, events=None, legacy=False):
    skills = load_skills(names=("run-code",))
    bindings = (*execution_bindings(sandbox, gpu, managed=True, provenance=store), skills.binding())
    assert "inspect_reference" not in {binding.ref.name for binding in bindings}
    dispatcher = ToolDispatcher(ToolRegistry(bindings))
    session = SessionKey(scope=AccessScope(user_id="user", workspace_id="ws"), session_id="session")
    events = [] if events is None else events
    context = DispatchContext(
        allowed_tools=tuple(tool.ref for tool in bindings), tool_timeout_seconds=10,
        tool_context=ToolContext(
            owner="other", session=session, allowed_skills=("run-code",),
            on_tool=lambda tool, summary: events.append((tool, summary)),
            on_tool_activity=lambda call, result: events.append(command_preview(call, result)),
        ),
    )

    async def scenario():
        for path in (None, "compare/SKILL.md", "compare/reference.py"):
            args = {"name": "run-code"}
            if path:
                args["file"] = path
            call = ToolCall(call_id=str(path), name=SKILL_LOAD, arguments=args)
            result = await dispatcher.invoke(call, context)
            assert result.ok
        source = result.output["content"]
        script = f"{source}\nprobe({ascii(arguments)})\n"
        launch = {"script": script, "timeout_seconds": 30}
        if gpu is not None:
            launch["environment"] = "pytorch"
        if legacy:
            launch["script"] = f"exec python3 -I -B -u - <<'KHAI_REFERENCE'\n{script}KHAI_REFERENCE\n"
        name = "exec_bash" if legacy else "exec_python"
        return await dispatcher.invoke(ToolCall(call_id="c", name=name, arguments=launch), context)

    return asyncio.run(scenario())


@pytest.fixture
def sandbox(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    async def run(owner, interpreter, script, timeout):
        assert timeout == 30
        if interpreter == "bash":
            command = ["bash", "-s", "--"]
        else:
            assert interpreter == "python"
            command = [sys.executable, "-I", "-B", "-"] if provider.isolated else [sys.executable, "-"]
        result = await asyncio.to_thread(
            subprocess.run, command, cwd=scratch, input=script, text=True, capture_output=True,
            timeout=5, env={
                "PATH": os.defpath, "HOME": str(scratch), "KHAI_INPUTS_JSON": json.dumps([str(inputs)]),
            },
        )
        return {
            "exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr,
            "cleanup": "confirmed",
        }

    provider = SimpleNamespace(
        writable=(), run=AsyncMock(side_effect=run), run_process=AsyncMock(),
        isolated=True, describe=lambda _: {},
    )
    return provider


def test_probe_shows_selected_evidence_but_keeps_paths_and_source_out_of_history(tmp_path, sandbox):
    inputs = tmp_path / "inputs"
    (inputs / "sub").mkdir()
    name = "sub/private '$(touch unexpected)'.json"
    config = b'{"dtype":"float32","train":{"precision":"fp16"},"evaluate":{"batch_size":16},"key":"PRIVATE"}'
    (inputs / name).write_bytes(config)
    script = b"raise RuntimeError('PRIVATE')\nfor item in rows: model.predict(item)\n"
    (inputs / "private.py").write_bytes(script)
    events = []
    store = SimpleNamespace(start=AsyncMock(), finish=AsyncMock())
    result = inspect(sandbox, {"files": [name, "private.py"], "input_index": 0}, store=store, events=events)
    assert result.ok and result.output["exit_code"] == 0 and not result.output["stderr"]
    config_report, code = json.loads(result.output["stdout"])["files"]
    assert config_report["observations"][-1] == {"key": "evaluate.batch_size", "value": 16}
    assert code["observations"] == [{"line": 2, "hint": "predict(loop item)"}]
    assert not (tmp_path / "scratch" / "unexpected").exists()
    session, record = store.finish.await_args.args
    assert record.state == "succeeded" and record.request["tool"] == "exec_python"
    submitted = sandbox.run.await_args.args[2]
    assert record.request["script_sha256"] == hashlib.sha256(submitted.encode()).hexdigest()
    assert config_report["sha256"] == hashlib.sha256(config).hexdigest()
    assert code["sha256"] == hashlib.sha256(script).hexdigest()
    assert "reference_sha256" not in record.result
    assert "script_reported" not in record.result and "float32" not in str(record)
    assert sandbox.run.await_args.args[0] == ToolContext(owner="s", session=session).execution_owner
    assert ("exec_python", "private arguments") in events
    assert events[-1]["provenance_id"] == record.record_id
    for secret in ("PRIVATE", "private.py", "unexpected"):
        assert secret not in str((events, result, record))


@pytest.mark.parametrize("args", [
    {}, {"files": ["valid.py"]}, {"input_index": 0, "modules": ["json"]},
    {"modules": ["json"], "files": []}, {"input_index": 0, "files": ["file.py"], "modules": []},
    {"files": ["../private.py"], "input_index": 0}, {"files": ["/etc/data.json"], "input_index": 0},
    {"files": ["a/b.txt"], "input_index": 0}, {"files": ["a.py"], "input_index": -1},
    {"modules": ["a..b"]}, {"modules": ["a; echo oops"]}, {"modules": ["a"], "script": "print('oops')"},
    {"modules": ["a", "b", "c", "d"], "files": ["a.py"], "input_index": 0},
    {"modules": ["a"], "environment": "pytorch"}, {"files": ["a.py"], "input_index": False},
    {"modules": [None]}, {"files": "test.py", "input_index": 0}, {"modules": ["a" * 257]},
    {"files": ["a/./b.json"], "input_index": 0}, {"files": ["a\\b.py"], "input_index": 0},
])
def test_invalid_arguments_fail_inside_the_helper_without_exposing_inputs(args, sandbox):
    result = inspect(sandbox, args)
    assert result.ok and result.output["exit_code"] != 0
    assert not result.output["stdout"]
    assert result.output["stderr"].strip() == (
        "Invalid reference request. Select one to four granted files or installed modules."
    )


def test_links_missing_grants_and_invalid_inputs_are_explicit(tmp_path, sandbox):
    root = tmp_path / "inputs"
    (tmp_path / "outside.py").write_text("dtype='float32'")
    (root / "link").symlink_to(tmp_path)
    (root / "link.py").symlink_to(tmp_path / "outside.py")
    (root / "invalid.py").write_text("PRIVATE syntax error!")
    (root / "big.json").write_bytes(b" " * (1024 * 1024 + 1))
    files = ["link/outside.py", "link.py", "invalid.py", "big.json"]
    result = inspect(sandbox, {"input_index": 0, "files": files})
    reports = json.loads(result.output["stdout"])["files"]
    assert [item["status"] for item in reports] == ["unavailable", "unavailable", "invalid", "too_large"]
    assert "PRIVATE" not in str(result) and "outside" not in str(result)
    missing = inspect(sandbox, {"input_index": 1, "files": ["big.json"]})
    assert json.loads(missing.output["stdout"])["files"] == [{"status": "unavailable"}]


def test_probe_ignores_scratch_code_and_locates_installed_sources(tmp_path, sandbox):
    scratch = tmp_path / "scratch"
    (scratch / "json.py").write_text("raise RuntimeError('shadow module')")
    startup = scratch / ".local" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    site = startup / "site-packages"
    site.mkdir(parents=True)
    (site / "attack.pth").write_text("import sys; print('startup hook')\n")
    result = inspect(sandbox, {"modules": ["json.decoder", "nonexistent_example.package"]})
    installed, absent = json.loads(result.output["stdout"])["modules"]
    assert installed["status"] == "inspected" and len(installed["sha256"]) == 64
    assert absent == {"status": "unavailable"}
    assert result.output["stderr"] == ""


def test_truncation_is_per_source_and_visible(tmp_path, sandbox):
    (tmp_path / "inputs" / "many.py").write_text("torch.backends.cuda.matmul.allow_tf32 = True\n" * 60)
    result = inspect(sandbox, {"input_index": 0, "files": ["many.py"] * 4})
    assert len(result.output["stdout"]) < 8192
    for report in json.loads(result.output["stdout"])["files"]:
        assert report["truncated"] and report["observations"]


def test_gpu_inspection_never_falls_back_or_retries_uncertain_cleanup(sandbox):
    gpu = SimpleNamespace(run=AsyncMock(return_value={"cleanup": "uncertain"}), describe=lambda _: {})
    result = inspect(sandbox, {"modules": ["example"]}, gpu=gpu)
    assert not result.ok and result.failure.details["outcome"] == "unknown"
    gpu.run.assert_awaited_once()
    assert gpu.run.await_args.args[3:5] == (30, ())
    sandbox.run.assert_not_awaited()


def test_unisolated_python_refuses_before_importing_scratch_and_bash_can_isolate(tmp_path, sandbox):
    sandbox.isolated = False
    (tmp_path / "scratch" / "ast.py").write_text("raise RuntimeError('shadow module')")
    refused = inspect(sandbox, {"modules": ["json"]})
    assert refused.ok and refused.output["exit_code"] != 0 and not refused.output["stdout"]
    assert "python3 -I" in refused.output["stderr"] and "shadow module" not in refused.output["stderr"]
    result = inspect(sandbox, {"modules": ["json"]}, legacy=True)
    assert result.ok and result.output["exit_code"] == 0 and not result.output["stderr"]
    assert json.loads(result.output["stdout"])["modules"][0]["status"] == "inspected"


def test_script_cannot_inject_reference_metadata_into_provenance(sandbox):
    fake = {"files": [{"status": "inspected", "sha256": "a" * 64}], "modules": []}
    sandbox.run.side_effect = None
    sandbox.run.return_value = {"stdout": json.dumps(fake), "exit_code": 0, "cleanup": "confirmed"}
    store = SimpleNamespace(start=AsyncMock(), finish=AsyncMock())
    assert inspect(sandbox, {"modules": ["json"]}, store=store).ok
    record = store.finish.await_args.args[1]
    assert "reference_sha256" not in record.result and "a" * 64 not in str(record)
