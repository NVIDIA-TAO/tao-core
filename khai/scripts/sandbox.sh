#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Manage the gateway's NVIDIA OpenShell sandbox, configured by .env.
#
#   scripts/sandbox.sh create|start|stop|status|delete
#
# The sandbox runs the image from scripts/build_image.sh. Two forwards connect it to this
# machine: the gateway on 127.0.0.1:KHAI_GATEWAY_PORT, for the khai CLI, and the worker listener
# on KHAI_WORKER_LISTENER_ADDRESS:KHAI_WORKER_LISTENER_PORT, for GPU workers. Inside the sandbox
# the listener binds 0.0.0.0, because the forward is its only way in and a host address such as
# 10.0.0.5 does not exist there.
#
# KHAI_SANDBOX_MOUNTS (optional): comma-separated absolute host folders bind-mounted into the
# sandbox at the same path (append :ro for read-only), for gear-session Jobs on a worker of this machine, where
# the gateway and the worker must see the same folders. It needs the OpenShell gateway to allow
# host bind mounts (README, "Gear-session Jobs under OpenShell") and the sandbox policy to allow
# the folders.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

SANDBOX_LISTENER_ADDRESS=0.0.0.0

usage() {
  info "Usage: $0 create|start|stop|status|delete"
  info "  create   create the sandbox from the built image (replaces an existing one and its database)"
  info "  start    start the stopped sandbox and restore both port forwards"
  info "  stop     remove the port forwards and stop the sandbox (its database is kept)"
  info "  status   show the sandbox phase and the port forwards"
  info "  delete   delete the sandbox and its database"
}

read_sandbox_settings() {
  load_settings
  SANDBOX_NAME=$(setting KHAI_SANDBOX_NAME)
  POLICY_FILE=$(repository_path "$(setting KHAI_SANDBOX_POLICY_FILE)")
  GATEWAY_PORT=$(setting KHAI_GATEWAY_PORT)
  LISTENER_ADDRESS=$(setting KHAI_WORKER_LISTENER_ADDRESS)
  LISTENER_PORT=$(setting KHAI_WORKER_LISTENER_PORT)
}

sandbox_exists() {
  openshell sandbox get "$SANDBOX_NAME" >/dev/null 2>&1
}

# The background forward keeps whatever output it inherits open, which would hang a caller that
# pipes this script's output; detach it and report failures by exit status instead.
forward_port() {
  if ! openshell forward start "$1" "$SANDBOX_NAME" -d </dev/null >/dev/null 2>&1; then
    fail "could not forward $1; run 'openshell forward start $1 $SANDBOX_NAME' to see why"
  fi
}

start_forwards() {
  forward_port "127.0.0.1:$GATEWAY_PORT"
  forward_port "$LISTENER_ADDRESS:$LISTENER_PORT"
}

stop_forwards() {
  local port
  for port in "$GATEWAY_PORT" "$LISTENER_PORT"; do
    openshell forward stop "$port" "$SANDBOX_NAME" >/dev/null 2>&1 || true
  done
}

delete_sandbox() {
  stop_forwards
  openshell sandbox delete "$SANDBOX_NAME"
}

# mount_args ARRAY: append --driver-config-json binding each KHAI_SANDBOX_MOUNTS folder at its
# own path; nothing when the setting is empty.
mount_args() {
  local -n arguments=$1
  local entry path read_only mounts="" entries=()
  IFS=, read -r -a entries <<<"${SETTINGS[KHAI_SANDBOX_MOUNTS]:-}"
  for entry in "${entries[@]}"; do
    [ -n "$entry" ] || continue
    path=${entry%:ro}
    read_only=false
    [ "$path" = "$entry" ] || read_only=true
    case "$path" in
      /*) ;;
      *) fail "KHAI_SANDBOX_MOUNTS: $path is not an absolute host path" ;;
    esac
    case "$path" in
      *[\"\\]*) fail "KHAI_SANDBOX_MOUNTS: $path contains a quote or backslash" ;;
    esac
    mounts+="${mounts:+,}{\"type\":\"bind\",\"source\":\"$path\",\"target\":\"$path\",\"read_only\":$read_only}"
  done
  if [ -n "$mounts" ]; then
    arguments+=(--driver-config-json "{\"docker\":{\"mounts\":[$mounts]}}")
  fi
}

cmd_create() {
  local env_arguments=() mount_arguments=()
  require_image
  [ -f "$POLICY_FILE" ] || fail "policy file $POLICY_FILE not found"
  if sandbox_exists; then
    info "Replacing the existing sandbox $SANDBOX_NAME (its database is lost)."
    delete_sandbox
  fi
  SETTINGS[KHAI_WORKER_LISTENER_ADDRESS]=$SANDBOX_LISTENER_ADDRESS
  gateway_env_args env_arguments
  mount_args mount_arguments
  openshell sandbox create \
    --name "$SANDBOX_NAME" \
    --from "$IMAGE_TAG" \
    --policy "$POLICY_FILE" \
    "${mount_arguments[@]}" \
    "${env_arguments[@]}" \
    --detach \
    -- uv run --no-sync khai gateway serve
  start_forwards
  wait_for_gateway "$GATEWAY_PORT"
}

cmd_start() {
  openshell sandbox start "$SANDBOX_NAME"
  # `sandbox start` does not restore the forwards; the gateway restarts as the main process.
  stop_forwards
  start_forwards
  wait_for_gateway "$GATEWAY_PORT"
}

cmd_stop() {
  stop_forwards
  openshell sandbox stop "$SANDBOX_NAME"
}

cmd_status() {
  openshell sandbox get "$SANDBOX_NAME" | grep -E "Name:|Phase:|Exit Code:|Ready:" || true
  openshell forward list
}

main() {
  if [ $# -ne 1 ]; then
    usage >&2
    exit 2
  fi
  case "$1" in
    help | -h | --help)
      usage
      return 0
      ;;
    create | start | stop | status | delete) ;;
    *)
      usage >&2
      exit 2
      ;;
  esac
  require_command openshell
  read_sandbox_settings
  case "$1" in
    create) cmd_create ;;
    start) cmd_start ;;
    stop) cmd_stop ;;
    status) cmd_status ;;
    delete) delete_sandbox ;;
  esac
}

main "$@"
