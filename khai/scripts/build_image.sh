#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build the gateway image used by both the OpenShell sandbox and the plain Docker container.
#
#   scripts/build_image.sh
#   scripts/build_image.sh --rag-model-directory /path/to/exported/model
#
# The build context is this folder: the image installs the khai package from it (see the
# Dockerfile and pyproject.toml).

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

usage() {
  info "Usage: $0 [--rag-model-directory DIR [--rag-model-id MODEL]]"
  info "  Default: gateway without document retrieval dependencies or model files."
  info "  RAG: bundle a locally provisioned SentenceTransformer model, without downloading it."
}

validate_model_directory() {
  require_command python3
  python3 - "$1" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
try:
    if not root.is_dir():
        raise ValueError("model directory does not exist")
    # Cache snapshots often link outside the supplied directory. Require a self-contained
    # export so Docker copies exactly the bytes later hashed by the embedding provider.
    if any(path.is_symlink() for path in root.rglob("*")):
        raise ValueError("materialize model symlinks before building the image")
    modules = json.loads((root / "modules.json").read_text())
    if not isinstance(modules, list) or not modules:
        raise ValueError("modules.json must list SentenceTransformer modules")
    for module in modules:
        if not isinstance(module, dict) or not isinstance(module.get("path"), str):
            raise ValueError("modules.json must contain module objects with string paths")
        if not isinstance(module.get("type"), str):
            raise ValueError("modules.json must contain module types")
        path = root / module["path"]
        if not path.resolve().is_relative_to(root) or not path.is_dir():
            raise ValueError("module paths must stay inside the model directory")
        if module.get("type", "").endswith(".Transformer"):
            if not (path / "config.json").is_file():
                raise ValueError("Transformer config.json is missing")
            if not (path / "tokenizer_config.json").is_file():
                raise ValueError("tokenizer_config.json is missing")
            if not any((path / name).is_file() for name in ("tokenizer.json", "vocab.txt", "tokenizer.model")):
                raise ValueError("tokenizer files are missing")
            if not list(path.glob("*.safetensors")):
                raise ValueError("safetensors model weights are required")
    if not any(module.get("type", "").endswith(".Transformer") for module in modules):
        raise ValueError("a local Transformer module is required")
except (OSError, ValueError, TypeError, KeyError) as error:
    print(f"error: invalid local embedding model: {error}", file=sys.stderr)
    sys.exit(1)
PY
}

main() {
  local model_directory="" model_id="sentence-transformers/all-MiniLM-L6-v2"
  local model_id_set=false
  while [ $# -gt 0 ]; do
    case "$1" in
      --rag-model-directory)
        [ $# -ge 2 ] && [ -n "$2" ] || fail "--rag-model-directory needs a directory"
        model_directory=$2; shift 2 ;;
      --rag-model-id)
        [ $# -ge 2 ] && [ -n "$2" ] || fail "--rag-model-id needs a model identity"
        model_id=$2; model_id_set=true; shift 2 ;;
      -h | --help) usage; return 0 ;;
      *) usage >&2; fail "unknown build option: $1" ;;
    esac
  done
  if [ "$model_id_set" = true ] && [ -z "$model_directory" ]; then
    fail "--rag-model-id requires --rag-model-directory"
  fi
  if [ -n "$model_directory" ]; then
    validate_model_directory "$model_directory"
    model_directory=$(cd -- "$model_directory" && pwd)
  fi
  require_command docker
  info "Building $IMAGE_TAG..."
  if [ -n "$model_directory" ]; then
    docker build --target rag \
      --build-context "khai_embedding_model=$model_directory" \
      --build-arg "RAG_MODEL_ID=$model_id" \
      -t "$IMAGE_TAG" -f "$ROOT_DIR/Dockerfile" "$ROOT_DIR"
  else
    docker build -t "$IMAGE_TAG" -f "$ROOT_DIR/Dockerfile" "$ROOT_DIR"
  fi
}

main "$@"
