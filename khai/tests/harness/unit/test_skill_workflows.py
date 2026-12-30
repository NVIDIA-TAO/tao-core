# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile real skill bundles without scheduling work or executing any partner code."""

import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml
from test_skills import load, write_skill
from test_target_tools import SESSION

from khai.core.contracts.targets import DEFAULT_TIMEOUT, MAX_FILES, MAX_TIMEOUT
from khai.core.contracts.tools import ToolFailure
from khai.core.errors import ValidationError
from khai.core.validation import digest
from khai.harness.skill_workflows import MAX_STEPS, compile_workflows
from khai.harness.skills import load_skills
from khai.harness.tools.registry import ToolContext
from khai.harness.tools.sandbox import execution_bindings
from khai.harness.tools.skill_workflows import workflow_binding
from khai.harness.workflow.skills import SkillFolders


def card(name="clean"):
    return {
        "apiVersion": "khai.skill/v1", "name": name,
        "task": {"type": "openshell", "interpreter": "argv", "argv": ["normalize", "$HOME", "a b"]},
        "inputs": {"source": "data/source.txt"}, "outputs": {"cleaned": "cleaned.txt"},
    }


def step(identifier="clean"):
    return {"id": identifier, "uses": "pipeline/clean", "inputs": {"source": "${inputs.raw}"}}


def workflow():
    return {
        "apiVersion": "khai.workflow/v1", "kind": "Workflow", "metadata": {"name": "pipeline"},
        "inputs": ["raw"], "steps": [step()],
    }


def install(root, *, operation=None, definition=None, allow=None):
    front = None
    if allow is not None:
        front = f"name: pipeline\ndescription: Normalize\nmetadata:\n  khai-files: {allow}\n"
    folder = write_skill(root, "pipeline", front=front, files={
        "execution.yml": yaml.safe_dump(workflow() if definition is None else definition),
    })
    write_skill(folder, "clean", files={
        "command.yml": yaml.safe_dump(card() if operation is None else operation),
    })
    return folder


def invalid(root):
    with pytest.raises(ValidationError) as failure:
        compile_workflows(load_skills(root))
    assert failure.value.code == "invalid_skill"
    return str(failure.value)


def test_reuse_nested_and_top_level_cards_and_bind_only_prior_artifacts(tmp_path):
    builtins, extra = tmp_path / "builtins", tmp_path / "partners"
    shared = write_skill(builtins, "shared")
    write_skill(shared, "clean", files={"command.yml": yaml.safe_dump(card())})
    publish = {
        **card("publish"), "timeout_seconds": 20,
        "task": {"type": "openshell", "interpreter": "python", "script": "raise RuntimeError('job')"},
        "outputs": {"report": "z.json", "result": "a.txt"},
    }
    write_skill(extra, "publish", files={"command.yml": yaml.safe_dump(publish)})
    spec = workflow()
    spec["steps"] = [
        {**step(), "uses": "shared/clean"},
        {"id": "summary", "uses": "publish", "inputs": {"source": "${steps.clean.outputs.cleaned}"}},
    ]
    install(extra, definition=spec)
    catalog = compile_workflows(load_skills(builtins, extra=(extra,)))
    assert set(catalog) == {"pipeline"}
    compiled = catalog["pipeline"]
    assert compiled.roots == {"pipeline", "shared", "publish"}
    assert set(compiled.cards) == {"shared/clean", "publish"}
    state = {"target": "thor", "environment": "deploy", "inputs": {"raw": "a" * 64}, "completed": []}
    command = compiled.command(state)
    assert command == {
        "target": "thor", "environment": "deploy", "interpreter": "argv",
        "argv": ["normalize", "$HOME", "a b"], "inputs": {"data/source.txt": "a" * 64},
        "artifacts": ["cleaned.txt"], "timeout_seconds": DEFAULT_TIMEOUT,
    }
    command["argv"].append("unexpected")
    assert compiled.command(state)["argv"] == ["normalize", "$HOME", "a b"]
    state["completed"].append({"step": "clean", "outputs": {"cleaned": "b" * 64}})
    assert compiled.command(state) == {
        "target": "thor", "environment": "deploy", "interpreter": "python",
        "script": "raise RuntimeError('job')", "inputs": {"data/source.txt": "b" * 64},
        "artifacts": ["a.txt", "z.json"], "timeout_seconds": 20,
    }


def test_fingerprint_tracks_execution_changes_and_ignores_unrelated_cards(tmp_path):
    folder = install(tmp_path, allow="execution.yml clean/SKILL.md clean/command.yml")

    def fingerprint():
        return compile_workflows(load_skills(tmp_path))["pipeline"].fingerprint

    first = fingerprint()
    write_skill(tmp_path, "other", files={"command.yml": yaml.safe_dump(card("other"))})
    (folder / "execution.yml").write_text(yaml.safe_dump(workflow(), sort_keys=False))
    assert fingerprint() == first
    (folder / "clean/command.yml").write_text(yaml.safe_dump({**card(), "timeout_seconds": 12}))
    second = fingerprint()
    assert second != first
    (folder / "execution.yml").write_text(yaml.safe_dump({**workflow(), "steps": [step("new-id")]}))
    assert fingerprint() not in (first, second)


@pytest.mark.parametrize("allow", ["execution.yml clean/SKILL.md", "execution.yml clean/command.yml"])
def test_file_allowlist_cannot_be_bypassed_to_resolve_a_step(tmp_path, allow):
    install(tmp_path, allow=allow)
    invalid(tmp_path)


def test_private_workflow_file_is_never_compiled(tmp_path):
    install(tmp_path, allow="clean/SKILL.md clean/command.yml")
    assert compile_workflows(load_skills(tmp_path)) == {}


@pytest.mark.parametrize("path", ["missing/command.yml", "inner/deeper/command.yml"])
def test_operation_must_have_a_matching_direct_child_guide(tmp_path, path):
    folder = write_skill(tmp_path, "workflow")
    if path.startswith("inner/"):
        write_skill(write_skill(folder, "inner"), "deeper")
    (folder / path).parent.mkdir(parents=True, exist_ok=True)
    (folder / path).write_text(yaml.safe_dump(card(Path(path).parent.name)))
    assert path in invalid(tmp_path)


@pytest.mark.parametrize("path", ["execution.yml", "clean/command.yml"])
@pytest.mark.parametrize("text", [
    "name: one\nname: private-value",
    "name: &a private-value\nother: *a",
    "data: &recursive [*recursive]",
    "name: private-value\n---\nname: second",
    "true: private-value",
    "!!python/object/apply:os.system ['private-value']",
    "!!bool private-value", "!!timestamp private-value", "!!int ''",
    "name: [private-value", "name: private-value\nsettings: {k: 1, k: 2}",
])
def test_malformed_yaml_fails_closed_without_exposing_values(tmp_path, path, text):
    folder = install(tmp_path)
    (folder / path).write_text(text)
    message = invalid(tmp_path)
    assert path in message and "private-value" not in message


@pytest.mark.parametrize("changes", [
    {"apiVersion": "khai.workflow/v2"}, {"kind": "Pipeline"}, {"metadata": {"name": "alias"}},
    {"metadata": {"name": "pipeline", "target": "thor"}}, {"unexpected": True},
    {"inputs": ["raw", "raw"]}, {"inputs": ["raw", "Invalid"]},
    {"inputs": ["raw", *(f"x{i}" for i in range(MAX_FILES))]},
    {"steps": []}, {"steps": [step("same"), step("same")]},
    {"steps": [step(f"x{i}") for i in range(MAX_STEPS + 1)]},
    {"steps": [{**step(), "retry": 1}]}, {"steps": [step("a" * 65)]},
    {"steps": [{**step(), "uses": "../pipeline/clean"}]},
    {"steps": [{**step(), "uses": "pipeline/unknown"}]},
    {"steps": [{**step(), "inputs": {}}]},
    {"steps": [{**step(), "inputs": {"source": "${inputs.raw}", "other": "${inputs.raw}"}}]},
])
def test_invalid_workflows(tmp_path, changes):
    install(tmp_path, definition={**workflow(), **changes})
    assert "execution.yml" in invalid(tmp_path)


@pytest.mark.parametrize("source", [
    "${inputs.missing}", "file:///model.onnx", "a" * 64, "x${inputs.raw}",
    "${steps.first.outputs.cleaned}", "${steps.second.outputs.cleaned}", "${steps.unknown.outputs.cleaned}",
])
def test_reject_missing_self_referencing_and_cyclic_step_inputs(tmp_path, source):
    first, second = step("first"), step("second")
    first["inputs"]["source"] = source
    second["inputs"]["source"] = "${steps.first.outputs.cleaned}"
    install(tmp_path, definition={**workflow(), "steps": [first, second]})
    assert "execution.yml" in invalid(tmp_path)


def test_reject_reference_to_missing_output_of_an_earlier_step(tmp_path):
    second = step("second")
    second["inputs"]["source"] = "${steps.first.outputs.unknown}"
    install(tmp_path, definition={**workflow(), "steps": [step("first"), second]})
    assert "execution.yml" in invalid(tmp_path)


@pytest.mark.parametrize("changes", [
    {"apiVersion": "khai.skill/v2"}, {"name": "other"}, {"retry": {"max_attempts": 2}},
    {"timeout_seconds": True}, {"timeout_seconds": "10"}, {"timeout_seconds": 0},
    {"timeout_seconds": MAX_TIMEOUT + 1},
    {"outputs": {f"f{i}": f"out{i}" for i in range(MAX_FILES + 1)}},
    {"inputs": {"src": "a", "source": "a"}},
    {"outputs": {"one": "path", "two": "path/nested"}},
    {"outputs": {"a_bad_label": "out.txt"}},
])
def test_invalid_operation_cards_fail_before_step_resolution(tmp_path, changes):
    install(tmp_path, operation={**card(), **changes})
    assert "clean/command.yml" in invalid(tmp_path)


@pytest.mark.parametrize("field", ["inputs", "outputs"])
@pytest.mark.parametrize("path", ["", ".", "..", "../a", "/absolute", "a/../b", "a//b", "a\\b", "a" * 256])
def test_operation_paths_are_safe_and_relative(tmp_path, field, path):
    install(tmp_path, operation={**card(), field: {"source": path}})
    assert "clean/command.yml" in invalid(tmp_path)


@pytest.mark.parametrize("program", [
    {"type": "docker", "interpreter": "argv", "argv": ["ls"]},
    {"interpreter": "shell", "script": "true"},
    {"interpreter": "argv", "argv": []}, {"interpreter": "argv", "argv": [" "]},
    {"interpreter": "argv", "argv": ["ls", 12]}, {"interpreter": "argv", "argv": ["ls"] * 1025},
    {"interpreter": "argv", "argv": ["ls", "a\0b"]},
    {"interpreter": "argv", "argv": ["ls"], "script": None},
    {"interpreter": "argv", "argv": ["ls"], "script": "ls"},
    {"interpreter": "python", "argv": ["ls"]}, {"interpreter": "python", "script": "   "},
    {"interpreter": "bash", "script": "date", "argv": None},
    {"interpreter": "bash", "script": "date", "target": "h100"},
])
def test_only_one_literal_openshell_program_is_accepted(tmp_path, program):
    operation = {**card(), "task": {"type": "openshell", **program}}
    install(tmp_path, operation=operation)
    assert "clean/command.yml" in invalid(tmp_path)


def test_accept_upper_bounds_and_bash_source(tmp_path):
    operation = {
        **card(), "task": {"type": "openshell", "interpreter": "bash", "script": "echo ok"},
        "timeout_seconds": MAX_TIMEOUT, "outputs": {f"f{i}": f"out{i}" for i in range(MAX_FILES)},
    }
    spec = {**workflow(), "steps": [step(f"s{i}") for i in range(MAX_STEPS)]}
    install(tmp_path, operation=operation, definition=spec)
    compiled = compile_workflows(load_skills(tmp_path))["pipeline"]
    assert len(compiled.definition.steps) == MAX_STEPS
    command = compiled.command({"target": "cpu", "environment": "base", "inputs": {"raw": "a" * 64},
                                "completed": []})
    assert command["interpreter"] == "bash" and command["script"] == "echo ok"
    assert command["timeout_seconds"] == MAX_TIMEOUT and len(command["artifacts"]) == MAX_FILES


@pytest.mark.parametrize("replacement", [
    "interpreter: bash\n  interpreter: argv",
    "interpreter: !!str argv",
    "interpreter: argv\n  argv: [second, command]",
])
def test_ambiguous_otherwise_valid_nested_command_has_no_last_key_wins(tmp_path, replacement):
    folder = install(tmp_path)
    path = folder / "clean/command.yml"
    changed = path.read_text().replace("interpreter: argv", replacement)
    # A permissive parser would accept this as ordinary argv.
    assert yaml.safe_load(changed)["task"]["interpreter"] == "argv"
    path.write_text(changed)
    assert "clean/command.yml" in invalid(tmp_path)


def test_valid_alias_cannot_hide_duplicate_argv_items(tmp_path):
    folder = install(tmp_path)
    path = folder / "clean/command.yml"
    text = path.read_text().replace("- $HOME\n  - a b", "- &arg first\n  - *arg")
    assert yaml.safe_load(text)["task"]["argv"] == ["normalize", "first", "first"]
    path.write_text(text)
    assert "clean/command.yml" in invalid(tmp_path)


def test_invalid_unreferenced_top_level_card_still_blocks_startup(tmp_path):
    install(tmp_path)
    write_skill(tmp_path, "print", files={"command.yml": yaml.safe_dump(card("wrong-name"))})
    assert "print/command.yml" in invalid(tmp_path)


def test_workflow_with_no_artifacts_compiles_to_an_explicit_empty_manifest(tmp_path):
    spec = {**workflow(), "inputs": [], "steps": [{**step(), "inputs": {}}]}
    install(tmp_path, operation={**card(), "inputs": {}, "outputs": {}}, definition=spec)
    compiled = compile_workflows(load_skills(tmp_path))["pipeline"]
    command = compiled.command({"target": "cpu", "environment": "base", "inputs": {}, "completed": []})
    assert command["inputs"] == {} and command["artifacts"] == []


@pytest.mark.parametrize("interpreter, filename, source", [
    ("python", "split.py", "raise RuntimeError('never run é')\r\n"),
    ("bash", "do_work.sh", "printf '%s' '$HOME'"),
])
def test_sibling_source_is_frozen_into_the_exact_reviewed_command(tmp_path, interpreter, filename, source):
    task = {"type": "openshell", "interpreter": interpreter, "script_file": filename}
    folder = install(tmp_path, operation={**card(), "task": task})
    (folder / filename).write_text("wrong folder")
    script = folder / "clean" / filename
    script.write_bytes(source.encode())
    bundle = load_skills(tmp_path)
    script.write_text("changed after loading")
    frozen = compile_workflows(bundle)["pipeline"]
    current = compile_workflows(load_skills(tmp_path))["pipeline"]
    assert current.fingerprint != frozen.fingerprint
    state = {"target": "cpu", "environment": "base", "inputs": {"raw": "a" * 64}, "completed": []}
    command = frozen.command(state)
    assert command["script"] == source and command["interpreter"] == interpreter
    assert "script_file" not in command and "argv" not in command
    # The equivalent inline command must keep the same fingerprint and wire representation.
    inline = {"type": "openshell", "interpreter": interpreter, "script": source}
    (folder / "clean/command.yml").write_text(yaml.safe_dump({**card(), "task": inline}))
    same = compile_workflows(load_skills(tmp_path))["pipeline"]
    assert same.command(state) == command and same.fingerprint == frozen.fingerprint


def test_top_level_partner_script_resolves_from_its_own_served_files(tmp_path):
    builtins, extra = tmp_path / "builtins", tmp_path / "partners"
    install(builtins, definition={**workflow(), "steps": [{**step(), "uses": "shared"}]})
    task = {"type": "openshell", "interpreter": "python", "script_file": "run.py"}
    write_skill(extra, "shared", files={
        "command.yml": yaml.safe_dump({**card("shared"), "task": task}), "run.py": "print('shared')",
    })
    compiled = compile_workflows(load_skills(builtins, extra=(extra,)))["pipeline"]
    assert compiled.cards["shared"].task.script == "print('shared')"


@pytest.mark.parametrize("source", [None, "", " \n", "print('test')\x00"])
def test_missing_and_invalid_script_content_is_rejected(tmp_path, source):
    task = {"type": "openshell", "interpreter": "python", "script_file": "split.py"}
    folder = install(tmp_path, operation={**card(), "task": task})
    if source is not None:
        (folder / "clean/split.py").write_text(source)
    assert "clean/command.yml" in invalid(tmp_path)


def test_script_file_cannot_read_an_unserved_sibling(tmp_path):
    task = {"type": "openshell", "interpreter": "python", "script_file": "split.py"}
    folder = install(
        tmp_path, operation={**card(), "task": task}, allow="execution.yml clean/SKILL.md clean/command.yml",
    )
    (folder / "clean/split.py").write_text("private-value")
    message = invalid(tmp_path)
    assert "clean/command.yml" in message and "private-value" not in message


@pytest.mark.parametrize("changes", [
    {"script_file": value} for value in (
        None, False, 3, [], {}, "", ".py", ".hidden.py", "run.py\n", "run\x00.py", "run.py ",
        "nested/run.py", "../run.py", "/run.py", r"nested\run.py", "run.txt", "run.sh", "run.PY",
    )
] + [
    {"script": None}, {"script": "pass"}, {"argv": ["echo"]}, {"argv": None},
    {"interpreter": "argv", "argv": ["echo"]}, {"interpreter": "bash"}, {"interpreter": ["python"]},
])
def test_script_file_requires_an_unambiguous_sibling_and_matching_interpreter(tmp_path, changes):
    task = {"type": "openshell", "interpreter": "python", "script_file": "run.py", **changes}
    folder = install(tmp_path, operation={**card(), "task": task})
    for name in ("run.py", "run.PY", "run.sh", "run.txt", "nested/run.py", r"nested\run.py", "run.py\n"):
        path = folder / "clean" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("pass")
    assert "clean/command.yml" in invalid(tmp_path)


def test_partner_legacy_manifest_remains_available_as_reviewed_jobs_only(tmp_path):
    folder = install(tmp_path)
    (folder / "execution.yml").rename(folder / "workflow.yaml")
    (folder / "clean/command.yml").rename(folder / "clean/skill.yaml")
    bundle = load_skills(names=(), extra=(tmp_path,))
    assert bundle.masters() == bundle.of_gears() == ()
    assert set(compile_workflows(bundle)) == {"pipeline"}


@pytest.mark.parametrize("alias", ["workflow.yaml", "clean/skill.yaml"])
def test_partner_cannot_install_both_command_spellings(tmp_path, alias):
    folder = install(tmp_path)
    source = "execution.yml" if alias == "workflow.yaml" else "clean/command.yml"
    (folder / alias).write_text((folder / source).read_text())
    with pytest.raises(ValidationError, match="Invalid"):
        compile_workflows(load_skills(names=(), extra=(tmp_path,)))


def test_untrusted_workflow_cannot_select_host_delivery(tmp_path):
    install(tmp_path, definition={**workflow(), "delivery": "dataset_split"})
    for bundle in (load_skills(tmp_path), load_skills(extra=(tmp_path,))):
        with pytest.raises(ValidationError, match="Invalid workflow"):
            compile_workflows(bundle)


def test_partner_example_uses_the_standard_package_without_a_site_configuration():
    root = Path(__file__).resolve().parents[3] / "examples" / "partner-skills"
    catalog = compile_workflows(load_skills(root))
    assert set(catalog) == {"normalize-data"}
    workflow = catalog["normalize-data"]
    assert [step.id for step in workflow.definition.steps] == ["clean", "count"]
    assert workflow.fingerprint == compile_workflows(load_skills(extra=(root,)))["normalize-data"].fingerprint
    folders = SkillFolders(root)
    assert folders.cards() == folders.masters() == {}


def test_builtin_delivery_cannot_silently_disappear_or_be_attached_to_another_workflow():
    catalog = compile_workflows(load_skills())
    with pytest.raises(ValidationError, match="delivery"):
        workflow_binding(catalog, None, None, ())
    with pytest.raises(ValidationError, match="delivery"):
        workflow_binding(catalog, None, None, (), deliveries={"model-gear": object()})


def test_only_explicitly_standalone_operations_are_advertised(tmp_path):
    folder = install(tmp_path)
    # Hash the original command shape, including its defaults, to protect existing checkpoints.
    original = {**card(), "timeout_seconds": DEFAULT_TIMEOUT, "task": {**card()["task"], "script": None}}
    expected = digest({"workflow": workflow(), "cards": {"pipeline/clean": original}})
    write_skill(folder, "check", files={
        "command.yml": yaml.safe_dump({**card("check"), "standalone": False}),
    })
    assert set(compile_workflows(load_skills(tmp_path))) == {"pipeline"}
    operation = {**card("preview"), "standalone": True, "inputs": {"left": "a", "right": "b"}}
    write_skill(folder, "preview", files={"command.yml": yaml.safe_dump(operation)})
    for bundle in (load_skills(tmp_path), load_skills(names=(), extra=(tmp_path,))):
        catalog = compile_workflows(bundle)
        assert set(catalog) == {"pipeline", "pipeline/preview"}
        assert catalog["pipeline"].fingerprint == expected
        single = catalog["pipeline/preview"]
        assert single.roots == {"pipeline"} and single.definition.metadata.name == "pipeline"
        assert single.definition.delivery is None and single.definition.inputs == ["left", "right"]
        only, = single.definition.steps
        assert only.id == "preview" and only.uses == "pipeline/preview"
        command = single.command({
            "inputs": {"left": "a" * 64, "right": "b" * 64}, "completed": [],
            "target": "cpu", "environment": "base",
        })
        assert command["inputs"] == {"a": "a" * 64, "b": "b" * 64}
        assert command["artifacts"] == ["cleaned.txt"]


@pytest.mark.parametrize("setting", [None, "true", 1, {}, []])
def test_standalone_requires_an_explicit_boolean(tmp_path, setting):
    install(tmp_path, operation={**card(), "standalone": setting})
    assert "clean/command.yml" in invalid(tmp_path)


def test_standalone_cannot_create_a_grant_or_use_legacy_plan_files(tmp_path):
    operation = {**card(), "standalone": True}
    folder = install(tmp_path, operation=operation)
    (folder / "execution.yml").rename(folder / "workflow.yaml")
    for bundle in (load_skills(tmp_path), load_skills(names=(), extra=(tmp_path,))):
        with pytest.raises(ValidationError, match="standalone"):
            compile_workflows(bundle)
    (folder / "workflow.yaml").rename(folder / "execution.yml")
    (folder / "clean/command.yml").rename(folder / "clean/skill.yaml")
    with pytest.raises(ValidationError, match="clean/skill.yaml"):
        compile_workflows(load_skills(names=(), extra=(tmp_path,)))
    write_skill(tmp_path, "other", files={
        "command.yml": yaml.safe_dump({**operation, "name": "other"}),
    })
    assert "other/command.yml" in invalid(tmp_path)


def test_standalone_cannot_bypass_a_delivery_owned_by_another_workflow(tmp_path):
    install(tmp_path, operation={**card(), "standalone": True})
    spec = {**workflow(), "metadata": {"name": "publish"}, "delivery": "local"}
    write_skill(tmp_path, "publish", files={"execution.yml": yaml.safe_dump(spec)})
    with pytest.raises(ValidationError, match="standalone"):
        compile_workflows(replace(load_skills(tmp_path), bundled=True))


def test_standalone_review_requires_the_granted_loaded_master_and_exact_served_prelude(tmp_path):
    task = {"type": "openshell", "interpreter": "python", "script_file": "run.py", "prelude_file": "lib.py"}
    folder = install(tmp_path, operation={**card(), "standalone": True, "task": task})
    (folder / "lib.py").write_text("value = 10")
    (folder / "clean/lib.py").write_text("raise RuntimeError('wrong library')")
    (folder / "clean/run.py").write_text("print(value)")
    bundle = load_skills(tmp_path)
    (folder / "lib.py").write_text("value = 20")
    catalog = compile_workflows(bundle)
    current = compile_workflows(load_skills(tmp_path))
    for name in ("pipeline", "pipeline/clean"):
        assert catalog[name].fingerprint != current[name].fingerprint

    targets = SimpleNamespace(
        registered=True, inventory_sha256="d" * 64, target_profiles={"cpu": ("base",)},
        request=AsyncMock(return_value={"approval_id": "a" * 32, "manifest_sha256": "b" * 64}),
    )
    store = SimpleNamespace(get_workflow=AsyncMock(return_value=None), save_workflow=AsyncMock())
    bindings = execution_bindings(None, targets=targets, provenance=store, managed=True)
    run = workflow_binding(catalog, targets, store, bindings)
    args = {
        "workflow": "pipeline/clean", "request_id": "preview", "inputs": {"source": "f" * 64},
        "target": "cpu", "environment": "base",
    }
    ctx = ToolContext(owner="agent", session=SESSION, allowed_skills=("pipeline",))
    assert isinstance(asyncio.run(run.handler(args, ctx)), ToolFailure)
    assert load(bundle, name="pipeline", turn=ctx).ok
    ctx.allowed_skills = ("pipeline/clean",)
    assert isinstance(asyncio.run(run.handler(args, ctx)), ToolFailure)
    ctx.allowed_skills = ("pipeline",)
    assert isinstance(asyncio.run(run.handler({**args, "inputs": {}}, ctx)), ToolFailure)
    targets.request.assert_not_awaited()
    store.save_workflow.assert_not_awaited()
    result = asyncio.run(run.handler(args, ctx))
    assert result["state"] == "awaiting_approval" and result["step"] == "clean"
    targets.request.assert_awaited_once_with(ctx.execution_owner, "python", {
        "script": "value = 10\nprint(value)", "target": "cpu", "environment": "base",
        "timeout_seconds": DEFAULT_TIMEOUT, "inputs": {"data/source.txt": "f" * 64},
        "artifacts": ["cleaned.txt"],
    })


@pytest.mark.parametrize("changes", [
    {"prelude_file": name} for name in (None, 1, [], "", "../lib.py", "clean/lib.py", "lib.sh", "absent.py")
] + [{"interpreter": "bash", "script_file": "run.sh"}, {"script": "pass"}, {"argv": ["python"]}])
def test_prelude_requires_one_served_root_python_file_and_a_python_sibling(tmp_path, changes):
    task = {
        "type": "openshell", "interpreter": "python", "script_file": "run.py", "prelude_file": "lib.py",
        **changes,
    }
    if "script" in changes or "argv" in changes:
        del task["script_file"]
    folder = install(tmp_path, operation={**card(), "task": task})
    for path in ("lib.py", "lib.sh", "clean/lib.py", "clean/run.py", "clean/run.sh"):
        (folder / path).write_text("pass")
    assert "clean/command.yml" in invalid(tmp_path)


@pytest.mark.parametrize(("library", "script", "serve"), [
    ("", "pass", True), ("pass", "   ", True), ("x\0", "pass", True), ("private-value", "pass", False),
])
def test_invalid_or_hidden_source_cannot_be_masked_by_a_prelude(tmp_path, library, script, serve):
    task = {"type": "openshell", "interpreter": "python", "script_file": "run.py", "prelude_file": "lib.py"}
    allow = None if serve else "execution.yml clean/SKILL.md clean/command.yml clean/run.py"
    folder = install(tmp_path, operation={**card(), "task": task}, allow=allow)
    (folder / "lib.py").write_text(library)
    (folder / "clean/run.py").write_text(script)
    message = invalid(tmp_path)
    assert "clean/command.yml" in message and "private-value" not in message
