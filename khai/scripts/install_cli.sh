#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Install the khai CLI on this machine, into the repository's .venv, from the locked dependencies.
#
#   scripts/install_cli.sh
#
# The CLI talks to the gateway on 127.0.0.1:KHAI_GATEWAY_PORT, which it reads from .env. The
# `apps` extra is the CLI's and gateway's own dependency set.
# --inexact keeps packages that are not in the lock file, such as test tools a developer
# installed into the same .venv.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

main() {
  command -v uv >/dev/null 2>&1 \
    || fail "'uv' is required to install the CLI; see https://docs.astral.sh/uv/ to install it"
  info "Installing the khai CLI into $ROOT_DIR/.venv..."
  (cd "$ROOT_DIR" && uv sync --locked --inexact --extra apps)
  info "Installed: $ROOT_DIR/.venv/bin/khai"
}

main "$@"
