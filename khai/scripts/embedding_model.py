#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Provision a self-contained, revision-pinned embedding model during image builds."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory


def validate_model_directory(directory: Path) -> None:
    """Reject incomplete exports, links and module paths outside the supplied directory."""
    root = directory.resolve()
    if not root.is_dir():
        raise ValueError("model directory does not exist")
    if any(path.is_symlink() for path in root.rglob("*")):
        raise ValueError("materialize model symlinks before building the image")
    modules = json.loads((root / "modules.json").read_text())
    if not isinstance(modules, list) or not modules:
        raise ValueError("modules.json must list SentenceTransformer modules")
    transformer_found = False
    for module in modules:
        if not isinstance(module, dict) or not isinstance(module.get("path"), str):
            raise ValueError("modules.json must contain module objects with string paths")
        if not isinstance(module.get("type"), str):
            raise ValueError("modules.json must contain module types")
        path = root / module["path"]
        if not path.resolve().is_relative_to(root):
            raise ValueError("module paths must stay inside the model directory")
        # Normalize has no parameters/config; Hub snapshots cannot contain its empty directory.
        if not path.is_dir() and module["type"] != "sentence_transformers.models.Normalize":
            raise ValueError("model module directory is missing")
        if module["type"].endswith(".Transformer"):
            transformer_found = True
            for filename in ("config.json", "tokenizer_config.json"):
                if not (path / filename).is_file():
                    raise ValueError(f"Transformer {filename} is missing")
            if not any(
                (path / name).is_file() for name in ("tokenizer.json", "vocab.txt", "tokenizer.model")
            ):
                raise ValueError("tokenizer files are missing")
            if not list(path.glob("*.safetensors")):
                raise ValueError("safetensors model weights are required")
    if not transformer_found:
        raise ValueError("a local Transformer module is required")


def download_model(repo_id: str, revision: str, output_directory: Path) -> None:
    """Download a public Hub snapshot; publish only a complete local model export.

    Hub dependencies already belong to the locked rag-local extra. No account
    token or model-supplied Python code is needed for the bundled CPU model.
    """
    if re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None:
        raise ValueError("model revision must be a full 40-character commit SHA")
    if output_directory.exists() and (not output_directory.is_dir() or any(output_directory.iterdir())):
        raise ValueError("model output directory must be absent or empty")

    from huggingface_hub import snapshot_download

    output_directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".embedding-download-", dir=output_directory.parent) as temporary:
        downloaded = Path(temporary) / "model"
        snapshot_download(
            repo_id=repo_id,
            revision=revision.lower(),
            local_dir=downloaded,
            token=False,
            max_workers=4,
            allow_patterns=[
                "*.json",
                "*.safetensors",
                "*.txt",
                "*.model",
                "*.tiktoken",
                "README.md",
                "LICENSE*",
                "NOTICE*",
            ],
            ignore_patterns=["onnx/*", "openvino/*"],
        )
        validate_model_directory(downloaded)
        # Hub download metadata is not part of the model and is unnecessary offline.
        if (downloaded / ".cache").exists():
            shutil.rmtree(downloaded / ".cache")
        (downloaded / "khai-model-source.json").write_text(
            json.dumps({"repo_id": repo_id, "revision": revision.lower()}, indent=2) + "\n"
        )
        if output_directory.exists():
            output_directory.rmdir()
        downloaded.rename(output_directory)


def main() -> int:
    """Validate a local export or acquire a pinned public model for a Docker build."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("directory", type=Path)
    download = commands.add_parser("download")
    download.add_argument("--model-id", required=True)
    download.add_argument("--revision", required=True)
    download.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "validate":
            validate_model_directory(args.directory)
        else:
            download_model(args.model_id, args.revision, args.output_directory)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"error: invalid local embedding model: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
