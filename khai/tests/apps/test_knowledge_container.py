# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise deployment command boundaries with fake Docker; no daemon or network."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]  # khai/: the folder the Dockerfile and scripts/ live in


def test_openshell_policy_permits_bundled_model_reads_without_writes():
    policy = yaml.safe_load((ROOT / "deploy/openshell/policy.yaml").read_text())
    model = Path("/opt/khai/models/all-MiniLM-L6-v2")
    filesystem = policy["filesystem_policy"]
    assert any(model.is_relative_to(path) for path in filesystem["read_only"])
    assert not any(model.is_relative_to(path) for path in filesystem["read_write"])


def supported_bash():
    candidates = (
        os.environ.get("KHAI_TEST_BASH"),
        shutil.which("bash"),
        "/opt/homebrew/bin/bash",
        "/usr/local/bin/bash",
    )
    for candidate in candidates:
        if not candidate or not Path(candidate).is_file():
            continue
        result = subprocess.run(
            [
                candidate,
                "-c",
                'printf "%s.%s" "${BASH_VERSINFO[0]}" "${BASH_VERSINFO[1]}"',
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        if tuple(map(int, result.stdout.split("."))) >= (4, 3):
            return candidate
    pytest.skip("container settings require Bash >=4.3 (associative arrays and namerefs)")


DOCKER = r"""
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
root = Path(os.environ["FAKE_ROOT"])
state_path = root / "state.json"
state = json.loads(state_path.read_text()) if state_path.exists() else {}
with (root / "calls.jsonl").open("a") as stream:
    stream.write(json.dumps(args) + "\n")
if args[:2] == ["image", "inspect"]:
    print(os.geteuid() or 1000)  # built by this account (build_image.sh: SANDBOX_UID)
elif args[:2] == ["container", "inspect"]:
    if not state.get("container"):
        sys.exit(1)
    if "--format" in args:
        print(state.get("volume", ""))
elif args[:2] == ["volume", "inspect"]:
    sys.exit(0 if state.get("volume") else 1)
elif args[:2] == ["volume", "create"]:
    state["volume"] = args[2]
elif args[0] == "rm":
    state["container"] = False
elif args[0] == "run" and "--rm" in args:
    pass  # a throwaway container: no gateway and no settings
elif args[0] == "run":
    state["container"] = True
    env_file = Path(args[args.index("--env-file") + 1])
    (root / "container.env").write_text(env_file.read_text())
elif args[0] == "exec":
    if not state.get("container"):
        sys.exit(1)
state_path.write_text(json.dumps(state))
"""


@pytest.fixture
def deployment(tmp_path):
    root = tmp_path / "checkout"
    shutil.copytree(ROOT / "scripts", root / "scripts")
    shutil.copy2(ROOT / "Dockerfile", root / "Dockerfile")
    (root / ".env").write_text(
        "KHAI_CONTAINER_NAME=rag-test\n"
        "KHAI_GATEWAY_PORT=8650\n"
        "KHAI_RAG_ENABLED=true\n"
        "KHAI_RAG_COLLECTIONS=cv-docs\n"
        "KHAI_WORKSPACE_ID=review-workspace\n"
    )
    binaries = tmp_path / "bin"
    binaries.mkdir()
    for name in ("dirname", "mktemp", "rm"):
        (binaries / name).symlink_to(shutil.which(name))
    (binaries / "python3").symlink_to(sys.executable)
    docker = binaries / "docker"
    docker.write_text(f"#!{sys.executable}\n{DOCKER}")
    docker.chmod(0o755)
    curl = binaries / "curl"
    curl.write_text("#!/bin/sh\nexit 0\n")
    curl.chmod(0o755)
    environment = {"HOME": str(tmp_path), "PATH": str(binaries), "FAKE_ROOT": str(tmp_path)}

    class Deployment:
        def execute(self, script, *arguments, bash="/bin/bash"):
            return subprocess.run(
                [bash, str(root / "scripts" / script), *arguments],
                env=environment,
                capture_output=True,
                text=True,
                check=False,
                timeout=20,
            )

        def calls(self):
            path = tmp_path / "calls.jsonl"
            return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

        def state(self):
            return json.loads((tmp_path / "state.json").read_text())

    instance = Deployment()
    instance.root = root
    instance.data = tmp_path
    return instance


def model_directory(root):
    model = root / "local model"
    model.mkdir()
    (model / "modules.json").write_text(
        json.dumps([{"path": "", "type": "sentence_transformers.models.Transformer"}])
    )
    for filename in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        (model / filename).write_text("{}")
    (model / "model.safetensors").write_bytes(b"model-fixture")
    return model


def test_default_build_uses_dockerfile_default_target(deployment):
    result = deployment.execute("build_image.sh")
    assert result.returncode == 0, result.stderr
    assert deployment.calls() == [
        [
            "build",
            "--build-arg",
            f"SANDBOX_UID={os.geteuid() or 1000}",  # the image's user runs as this account
            "-t",
            "khai-gateway:v1.0",
            "-f",
            str(deployment.root / "Dockerfile"),
            str(deployment.root),
        ]
    ]


def test_rag_build_uses_explicit_local_context_and_model_identity(deployment):
    model = model_directory(deployment.data)
    result = deployment.execute(
        "build_image.sh",
        "--rag-model-directory",
        str(model),
        "--rag-model-id",
        "custom/reviewed-model",
    )
    assert result.returncode == 0, result.stderr
    command = deployment.calls()[0]
    assert command[:3] == ["build", "--target", "rag"]
    assert command[command.index("--build-context") + 1] == f"khai_embedding_model={model}"
    build_args = [command[index + 1] for index, value in enumerate(command) if value == "--build-arg"]
    assert "RAG_MODEL_ID=custom/reviewed-model" in build_args
    assert "RAG_MODEL_SOURCE=khai_embedding_model" in build_args
    assert not any(value.startswith("RAG_MODEL_REVISION=") for value in build_args)


@pytest.mark.parametrize("fault", ("weights", "symlink", "escape", "missing"))
def test_invalid_model_input_fails_before_docker(deployment, fault):
    model = model_directory(deployment.data)
    if fault == "weights":
        (model / "model.safetensors").unlink()
    elif fault == "symlink":
        (model / "cache-link").symlink_to(model / "config.json")
    elif fault == "escape":
        (model / "modules.json").write_text(json.dumps([{"path": "..", "type": "x.Transformer"}]))
    else:
        model = model / "missing"
    result = deployment.execute("build_image.sh", "--rag-model-directory", str(model))
    assert result.returncode != 0
    assert "invalid local embedding model" in result.stderr
    assert deployment.calls() == []


def test_custom_hub_identity_requires_pinned_revision(deployment):
    result = deployment.execute("build_image.sh", "--rag-model-id", "custom/model")
    assert result.returncode != 0
    assert deployment.calls() == []


def test_without_rag_selects_lightweight_target(deployment):
    result = deployment.execute("build_image.sh", "--without-rag")
    assert result.returncode == 0, result.stderr
    assert deployment.calls()[0][:3] == ["build", "--target", "gateway-lite"]
    assert "--build-context" not in deployment.calls()[0]


def test_custom_hub_model_and_revision_are_passed_as_literal_build_arguments(deployment):
    revision = "abcdef0123" * 4
    model = "custom/$(not-a-shell-command)"
    result = deployment.execute("build_image.sh", "--rag-model-id", model, "--rag-model-revision", revision)
    assert result.returncode == 0, result.stderr
    command = deployment.calls()[0]
    build_args = [command[index + 1] for index, value in enumerate(command) if value == "--build-arg"]
    assert build_args == [
        f"RAG_MODEL_ID={model}",
        f"RAG_MODEL_REVISION={revision}",
        f"SANDBOX_UID={os.geteuid() or 1000}",
    ]
    assert "--build-context" not in command


@pytest.mark.parametrize("revision", ("main", "abcdef0", "g" * 40, "a" * 39, "a" * 41))
def test_unpinned_hub_revision_fails_before_docker(deployment, revision):
    result = deployment.execute("build_image.sh", "--rag-model-revision", revision)
    assert result.returncode != 0
    assert "full 40-character commit SHA" in result.stderr
    assert deployment.calls() == []


@pytest.mark.parametrize(
    "option,value",
    (
        ("--rag-model-id", "custom/model"),
        ("--rag-model-revision", "a" * 40),
        ("--rag-model-directory", "/unused/model"),
    ),
)
def test_without_rag_rejects_model_options_before_docker(deployment, option, value):
    result = deployment.execute("build_image.sh", "--without-rag", option, value)
    assert result.returncode != 0
    assert "cannot be combined" in result.stderr
    assert deployment.calls() == []


def test_local_model_rejects_hub_revision_before_docker(deployment):
    model = model_directory(deployment.data)
    result = deployment.execute(
        "build_image.sh", "--rag-model-directory", str(model), "--rag-model-revision", "a" * 40
    )
    assert result.returncode != 0
    assert "cannot be combined" in result.stderr
    assert deployment.calls() == []


def test_container_replacement_and_delete_keep_the_same_state_volume(deployment):
    bash = supported_bash()
    for _ in range(2):
        result = deployment.execute("container.sh", "run", bash=bash)
        assert result.returncode == 0, result.stderr
    runs = [call for call in deployment.calls() if call[0] == "run"]
    # The first run creates the volume. The second finds it and first gives its files to the image's
    # user, whose uid follows the account that built the image, then runs the gateway.
    assert ["--rm" in run for run in runs] == [False, True, False]
    assert runs[1] == [
        "run", "--rm", "--network", "none", "--user", "0", "--entrypoint", "chown",
        "--mount", "type=volume,src=rag-test-state,dst=/var/lib/khai", "khai-gateway:v1.0",
        "-R", "sandbox:sandbox", "/var/lib/khai",
    ]  # fmt: skip
    for run in (runs[0], runs[2]):
        assert run[run.index("--mount") + 1] == "type=volume,src=rag-test-state,dst=/var/lib/khai"
    settings = (deployment.data / "container.env").read_text()
    assert "KHAI_RAG_DATABASE_PATH=/var/lib/khai/knowledge.db\n" in settings
    assert "KHAI_WORKSPACE_ID=review-workspace\n" in settings
    assert "KHAI_CONTAINER_NAME=" not in settings
    result = deployment.execute("container.sh", "delete", bash=bash)
    assert result.returncode == 0
    assert deployment.state() == {"container": False, "volume": "rag-test-state"}
    assert not any(call[:2] == ["volume", "rm"] for call in deployment.calls())


def test_replacement_refuses_to_discard_unmounted_container_state(deployment):
    bash = supported_bash()
    (deployment.data / "state.json").write_text('{"container": true}')
    result = deployment.execute("container.sh", "run", bash=bash)
    assert result.returncode != 0
    assert "export its state" in result.stderr
    assert not any(call[0] == "rm" for call in deployment.calls())


def test_knowledge_commands_execute_inside_gateway_with_literal_arguments(deployment):
    bash = supported_bash()
    (deployment.data / "state.json").write_text('{"container": true}')
    args = ("query", "--text", "one; $(no-shell-expansion)", "--session-id", "review")
    result = deployment.execute("container.sh", "knowledge", *args, bash=bash)
    assert result.returncode == 0, result.stderr
    assert deployment.calls() == [
        [
            "exec",
            "rag-test",
            "uv",
            "run",
            "--no-sync",
            "khai",
            "knowledge",
            *args,
        ]
    ]


@pytest.mark.parametrize("path", ("/tmp/knowledge.db", "/var/lib/khai/../lost.db"))
def test_container_rejects_database_outside_persisted_directory(deployment, path):
    bash = supported_bash()
    with (deployment.root / ".env").open("a") as stream:
        stream.write(f"KHAI_RAG_DATABASE_PATH={path}\n")
    result = deployment.execute("container.sh", "run", bash=bash)
    assert result.returncode != 0
    assert deployment.calls() == []
