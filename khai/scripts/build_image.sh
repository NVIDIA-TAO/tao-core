#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build the gateway image used by both the OpenShell sandbox and the plain Docker container.
#
#   scripts/build_image.sh
#   scripts/build_image.sh --rag-model-directory /path/to/exported/model
#
# The build context is this folder: the image installs the khai package from it (see the
# Dockerfile and pyproject.toml). The image's user, sandbox, gets this account's uid (SANDBOX_UID,
# lib/common.sh GATEWAY_UID), so build it as the account that runs scripts/sandbox.sh or
# scripts/container.sh; they refuse an image built for another uid.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

usage() {
  info "Usage: $0 [--without-rag | --rag-model-directory DIR [--rag-model-id MODEL] | --rag-model-id MODEL --rag-model-revision SHA]"
  info "  Default: download and bundle the pinned public Hugging Face CPU embedding model."
  info "  Local: bundle a complete model directory instead of downloading from Hugging Face."
  info "  --without-rag: build the lightweight gateway without RAG dependencies or weights."
}

main() {
  local model_directory="" model_id="ibm-granite/granite-embedding-english-r2" model_revision=""
  local model_id_set=false without_rag=false
  local -a build_args=(build)
  while [ $# -gt 0 ]; do
    case "$1" in
      --rag-model-directory)
        [ $# -ge 2 ] && [ -n "$2" ] || fail "--rag-model-directory needs a directory"
        model_directory=$2; shift 2 ;;
      --rag-model-id)
        [ $# -ge 2 ] && [ -n "$2" ] || fail "--rag-model-id needs a model identity"
        model_id=$2; model_id_set=true; shift 2 ;;
      --rag-model-revision)
        [ $# -ge 2 ] && [ -n "$2" ] || fail "--rag-model-revision needs a full commit SHA"
        model_revision=$2; shift 2 ;;
      --without-rag) without_rag=true; shift ;;
      -h | --help) usage; return 0 ;;
      *) usage >&2; fail "unknown build option: $1" ;;
    esac
  done
  if [ "$without_rag" = true ]; then
    if [ -n "$model_directory" ] || [ "$model_id_set" = true ] || [ -n "$model_revision" ]; then
      fail "--without-rag cannot be combined with model options"
    fi
    build_args+=(--target gateway-lite)
  elif [ -n "$model_directory" ]; then
    [ -z "$model_revision" ] || fail "a local model directory cannot be combined with --rag-model-revision"
    require_command python3
    python3 "$SCRIPTS_DIR/embedding_model.py" validate "$model_directory"
    model_directory=$(cd -- "$model_directory" && pwd)
    build_args+=(--target rag --build-context "khai_embedding_model=$model_directory"
      --build-arg "RAG_MODEL_SOURCE=khai_embedding_model" --build-arg "RAG_MODEL_ID=$model_id")
  else
    if [ "$model_id_set" = true ] && [ -z "$model_revision" ]; then
      fail "--rag-model-id requires --rag-model-revision for a Hugging Face download"
    fi
    if [ -n "$model_revision" ]; then
      [[ "$model_revision" =~ ^[0-9a-fA-F]{40}$ ]] || fail "--rag-model-revision must be a full 40-character commit SHA"
      build_args+=(--build-arg "RAG_MODEL_ID=$model_id" --build-arg "RAG_MODEL_REVISION=$model_revision")
    fi
  fi
  require_command docker
  info "Building $IMAGE_TAG (the gateway runs as uid $GATEWAY_UID)..."
  docker "${build_args[@]}" --build-arg "SANDBOX_UID=$GATEWAY_UID" -t "$IMAGE_TAG" -f "$ROOT_DIR/Dockerfile" "$ROOT_DIR"
}

main "$@"
