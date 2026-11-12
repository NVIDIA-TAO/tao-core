#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Install NVIDIA OpenShell on this machine, for the gateway sandbox that scripts/sandbox.sh manages.
#
#   scripts/install_openshell.sh
#
# It downloads OpenShell's own install.sh from a pinned release tag, checks its SHA-256 and runs
# it. That installer verifies the release package against the release's checksum file, installs it
# with sudo (the Debian or RPM package on Linux, Homebrew on Apple Silicon macOS) and starts the
# local OpenShell gateway as a user service on https://127.0.0.1:17670.
#
# Docker must already be installed and usable by this account without sudo; it is checked, not
# installed. On Linux the gateway is pinned to the Docker compute driver through
# ~/.config/openshell/gateway.env instead of auto-detection. Re-running with the pinned version
# already installed only restarts the gateway service and checks that it is connected.
#
# To move to another release, set both variables (or update the defaults below together):
#   OPENSHELL_VERSION=v0.1.7 OPENSHELL_INSTALLER_SHA256=<sha256 of that tag's install.sh> \
#     scripts/install_openshell.sh

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

OPENSHELL_VERSION=${OPENSHELL_VERSION:-v0.1.6}
# SHA-256 of install.sh at the tag above.
OPENSHELL_INSTALLER_SHA256=${OPENSHELL_INSTALLER_SHA256:-04c1a437d4a4fc11930d75a336fc4f52bf0c95251e8469c306e407e203769ae7}
INSTALLER_URL="https://raw.githubusercontent.com/NVIDIA/OpenShell/${OPENSHELL_VERSION}/install.sh"
GATEWAY_CONNECT_SECONDS=30

sha256_of() {
  local digest
  if command -v sha256sum >/dev/null 2>&1; then
    read -r digest _ < <(sha256sum "$1")
  else
    read -r digest _ < <(shasum -a 256 "$1")
  fi
  printf '%s' "$digest"
}

# The installed release, e.g. "0.1.6", or nothing when OpenShell is not installed. The version
# is the last word of `openshell --version`.
installed_version() {
  local words
  command -v openshell >/dev/null 2>&1 || return 0
  read -r -a words < <(openshell --version 2>/dev/null) || return 0
  [ "${#words[@]}" -gt 0 ] || return 0
  printf '%s' "${words[-1]#v}"
}

# Pin the Docker compute driver in the file the gateway's user service reads, unless a driver
# is already chosen there. Auto-detection silently depends on what the service can reach.
pin_docker_driver() {
  local config_dir=${XDG_CONFIG_HOME:-$HOME/.config}/openshell
  local gateway_env=$config_dir/gateway.env
  if grep -q '^OPENSHELL_COMPUTE_DRIVER=' "$gateway_env" 2>/dev/null; then
    return 0
  fi
  mkdir -p "$config_dir"
  printf 'OPENSHELL_COMPUTE_DRIVER=docker\n' >>"$gateway_env"
  info "Pinned the Docker compute driver in $gateway_env"
}

# The supplementary group IDs of process $1, from the Groups: line of its status file.
process_groups() {
  local label rest groups=""
  while read -r label rest; do
    if [ "$label" = "Groups:" ]; then
      groups=$rest
    fi
  done <"/proc/$1/status"
  printf '%s' "$groups"
}

# The gateway runs as a systemd user service with the user manager's groups. A manager that
# started before this account joined the docker group, and lingering keeps it running, cannot
# reach the Docker socket even though this shell can.
require_user_manager_docker_group() {
  local docker_gid manager
  IFS=: read -r _ _ docker_gid _ < <(getent group docker) || return 0
  manager=$(pgrep -u "$(id -u)" -x systemd | head -n 1) || return 0
  if [ -z "$docker_gid" ] || [ -z "$manager" ]; then
    return 0
  fi
  case " $(process_groups "$manager") " in
    *" $docker_gid "*) return 0 ;;
  esac
  fail "your systemd user manager lacks the docker group, so the OpenShell gateway service" \
    "cannot reach Docker. Restart it with 'sudo systemctl restart user@$(id -u).service'" \
    "(this restarts your user services), then run this script again"
}

restart_gateway_service() {
  info "Restarting the OpenShell gateway service..."
  systemctl --user restart openshell-gateway
  for _ in $(seq "$GATEWAY_CONNECT_SECONDS"); do
    if openshell status 2>&1 | grep -q "Version:"; then
      info "The OpenShell gateway is connected."
      return 0
    fi
    sleep 1
  done
  fail "the OpenShell gateway did not connect; see 'systemctl --user status openshell-gateway'"
}

check_prerequisites() {
  require_command curl
  require_command docker
  if ! command -v sha256sum >/dev/null 2>&1; then
    require_command shasum
  fi
  docker info >/dev/null 2>&1 \
    || fail "Docker is not reachable for $(id -un); start it and allow this account to use it"
  if [ "$(uname -s)" = Linux ]; then
    pin_docker_driver
    require_user_manager_docker_group
  fi
}

download_and_run_installer() {
  local installer actual
  INSTALLER_DIR=$(mktemp -d)
  trap 'rm -rf "$INSTALLER_DIR"' EXIT
  installer="$INSTALLER_DIR/install.sh"

  info "Downloading the OpenShell $OPENSHELL_VERSION installer..."
  curl -fLsS --retry 3 --max-redirs 5 -o "$installer" "$INSTALLER_URL"
  actual=$(sha256_of "$installer")
  if [ "$actual" != "$OPENSHELL_INSTALLER_SHA256" ]; then
    fail "install.sh checksum mismatch for $OPENSHELL_VERSION (got $actual); not running it"
  fi

  info "Installing OpenShell $OPENSHELL_VERSION (sudo installs the package)..."
  OPENSHELL_VERSION="$OPENSHELL_VERSION" sh "$installer"
}

main() {
  local wanted=${OPENSHELL_VERSION#v} installed
  check_prerequisites
  if [ "$(installed_version)" = "$wanted" ]; then
    info "OpenShell $wanted is already installed."
    if [ "$(uname -s)" = Linux ]; then
      restart_gateway_service
    fi
    return 0
  fi
  download_and_run_installer
  installed=$(installed_version)
  if [ "$installed" != "$wanted" ]; then
    fail "expected OpenShell $wanted after installing, found '${installed:-none}'"
  fi
  info "OpenShell $installed is installed."
}

main "$@"
