#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# First-time setup of the KHAI gateway on this machine. Run it from a fresh clone:
#
#   ./onboarding.sh
#
# It asks whether to run the gateway in an NVIDIA OpenShell sandbox or in a plain Docker
# container, installs OpenShell if you want it to, writes .env from your answers, builds the
# gateway image, starts the gateway and installs the khai CLI here. Each step is a script in
# scripts/ that can also be run on its own later, for example to restart or reconfigure.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/scripts/lib/common.sh"

print_welcome() {
  info "KHAI gateway onboarding"
  info "Answers in [brackets] are defaults; press Enter to accept them."
}

check_docker() {
  require_command docker
  docker info >/dev/null 2>&1 \
    || fail "Docker is not reachable for $(id -un); start it and allow this account to use it"
}

choose_deploy_mode() {
  step "Where should the gateway run?"
  info "An OpenShell sandbox restricts the gateway's files and network to deploy/openshell/policy.yaml."
  info "A plain Docker container shares this machine's network."
  if confirm "Run the gateway in an OpenShell sandbox?" y; then
    DEPLOY_MODE=openshell
  else
    DEPLOY_MODE=docker
  fi
  info "Using $DEPLOY_MODE."
}

ensure_openshell() {
  step "OpenShell"
  if command -v openshell >/dev/null 2>&1; then
    info "Found $(openshell --version 2>/dev/null || printf 'openshell')."
    return 0
  fi
  info "OpenShell is not installed."
  info "The installer downloads a pinned release, checks its checksum and installs it with sudo."
  confirm "Install OpenShell now?" y \
    || fail "the sandbox needs OpenShell; install it or run ./onboarding.sh again and choose Docker"
  "$SCRIPTS_DIR/install_openshell.sh"
}

configure() {
  step "Settings"
  "$SCRIPTS_DIR/configure_env.sh" "$DEPLOY_MODE"
}

build_image() {
  step "Gateway image"
  "$SCRIPTS_DIR/build_image.sh"
}

start_gateway() {
  step "Starting the gateway"
  if [ "$DEPLOY_MODE" = openshell ]; then
    "$SCRIPTS_DIR/sandbox.sh" create
  else
    "$SCRIPTS_DIR/container.sh" run
  fi
}

install_cli() {
  step "khai CLI"
  if confirm "Install the khai CLI on this machine (uv sync into .venv)?" y; then
    "$SCRIPTS_DIR/install_cli.sh"
  else
    info "Skipped; run scripts/install_cli.sh later to install it."
  fi
}

print_next_steps() {
  local manage=scripts/container.sh
  load_settings
  if [ "$DEPLOY_MODE" = openshell ]; then
    manage=scripts/sandbox.sh
  fi
  step "Done"
  info "Chat:        .venv/bin/khai session new"
  info "Manage:      $manage status|stop|start|delete"
  info "GPU workers: set KHAI_HOST=<this machine's address> and" \
    "KHAI_HOST_PORT=$(setting KHAI_WORKER_LISTENER_PORT) on each worker (see README, Worker listener)."
  info "Smoke test:  .venv/bin/khai smoke-test gpu \\"
  info "               --s3-endpoint <url> --s3-bucket <bucket> --s3-access-key-id <id> --s3-secret-access-key <key>"
  if [ "$DEPLOY_MODE" = openshell ]; then
    info "             The sandbox policy must allow the S3 endpoint first (see README)."
  fi
}

main() {
  print_welcome
  check_docker
  choose_deploy_mode
  if [ "$DEPLOY_MODE" = openshell ]; then
    ensure_openshell
  fi
  configure
  build_image
  start_gateway
  install_cli
  print_next_steps
}

main "$@"
