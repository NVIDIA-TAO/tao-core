# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model-build provisioning validates complete pinned snapshots before publication."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
REVISION = "abcdef0123" * 4


@pytest.fixture
def provisioner():
    spec = importlib.util.spec_from_file_location(
        "khai_embedding_build_script", ROOT / "scripts" / "embedding_model.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_model(directory):
    """Mirror the Hub layout, including Normalize's absent stateless directory."""
    directory.mkdir(parents=True)
    modules = [
        {"path": "", "type": "sentence_transformers.models.Transformer"},
        {"path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
        {"path": "2_Normalize", "type": "sentence_transformers.models.Normalize"},
    ]
    (directory / "modules.json").write_text(json.dumps(modules))
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        (directory / name).write_text("{}")
    (directory / "model.safetensors").write_bytes(b"synthetic-weights")
    (directory / "1_Pooling").mkdir()
    (directory / "1_Pooling" / "config.json").write_text("{}")


def test_stateless_normalize_does_not_require_an_exported_directory(provisioner, tmp_path):
    model = tmp_path / "model"
    write_model(model)
    assert not (model / "2_Normalize").exists()
    provisioner.validate_model_directory(model)


@pytest.mark.parametrize("fault", ("pooling", "weights", "tokenizer", "symlink", "escape"))
def test_incomplete_or_escaping_model_is_rejected(provisioner, tmp_path, fault):
    model = tmp_path / "model"
    write_model(model)
    if fault == "pooling":
        (model / "1_Pooling" / "config.json").unlink()
        (model / "1_Pooling").rmdir()
    elif fault == "weights":
        (model / "model.safetensors").unlink()
    elif fault == "tokenizer":
        (model / "tokenizer.json").unlink()
    elif fault == "symlink":
        (model / "cache-link").symlink_to(model / "config.json")
    else:
        modules = json.loads((model / "modules.json").read_text())
        modules[-1]["path"] = "../outside"
        (model / "modules.json").write_text(json.dumps(modules))
    with pytest.raises(ValueError):
        provisioner.validate_model_directory(model)


@pytest.mark.parametrize("existing_empty", (False, True))
def test_download_publishes_complete_pinned_model_and_provenance(
    provisioner, monkeypatch, tmp_path, existing_empty
):
    output = tmp_path / "output"
    if existing_empty:
        output.mkdir()
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        assert not output.exists() or not any(output.iterdir())
        directory = Path(kwargs["local_dir"])
        write_model(directory)
        (directory / ".cache").mkdir()
        (directory / ".cache" / "download-metadata").write_text("unneeded cache")
        (directory / "LICENSE").write_text("fixture license")
        return str(directory)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot_download))
    provisioner.download_model("publisher/model", REVISION.upper(), output)

    assert len(calls) == 1
    call = calls[0]
    assert call["repo_id"] == "publisher/model"
    assert call["revision"] == REVISION
    assert call["token"] is False
    assert "*.safetensors" in call["allow_patterns"]
    assert "*.json" in call["allow_patterns"]
    assert "*.py" not in call["allow_patterns"]
    assert "*.bin" not in call["allow_patterns"]
    assert {"onnx/*", "openvino/*"}.issubset(call["ignore_patterns"])
    assert json.loads((output / "khai-model-source.json").read_text()) == {
        "repo_id": "publisher/model",
        "revision": REVISION,
    }
    assert (output / "LICENSE").read_text() == "fixture license"
    assert not (output / ".cache").exists()
    provisioner.validate_model_directory(output)
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("failure", ("download", "invalid_model"))
def test_failed_download_never_publishes_partial_model(provisioner, monkeypatch, tmp_path, failure):
    output = tmp_path / "output"

    def snapshot_download(**kwargs):
        directory = Path(kwargs["local_dir"])
        write_model(directory)
        if failure == "download":
            raise OSError("download interrupted")
        (directory / "model.safetensors").unlink()

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot_download))
    with pytest.raises((OSError, ValueError)):
        provisioner.download_model("publisher/model", REVISION, output)
    assert not output.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("revision", ("main", "abcdef0", "g" * 40, "a" * 41))
def test_unpinned_download_is_rejected_before_hub_call(provisioner, monkeypatch, tmp_path, revision):
    def unexpected(**kwargs):
        pytest.fail("Hub must not be called for an unpinned revision")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=unexpected))
    with pytest.raises(ValueError, match="full 40-character commit SHA"):
        provisioner.download_model("publisher/model", revision, tmp_path / "output")
    assert list(tmp_path.iterdir()) == []


def test_download_refuses_to_overwrite_existing_model(provisioner, monkeypatch, tmp_path):
    output = tmp_path / "output"
    write_model(output)
    original = (output / "model.safetensors").read_bytes()

    def unexpected(**kwargs):
        pytest.fail("Hub must not be called when output already contains a model")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=unexpected))
    with pytest.raises(ValueError, match="absent or empty"):
        provisioner.download_model("publisher/model", REVISION, output)
    assert (output / "model.safetensors").read_bytes() == original
