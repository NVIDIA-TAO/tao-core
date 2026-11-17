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
# KHAI_WORK_DIR, the gateway's working folder, is created (lib/common.sh, prepare_work_dir) and
# bind-mounted read-write into the sandbox at the same path, so the gateway and a worker of this
# machine see the same files. The sandbox gets the policy file with that folder added to its
# writable paths and the folder's group as the gateway's group (a temporary copy; the file itself
# is not changed). KHAI_SANDBOX_MOUNTS (optional): more comma-separated absolute host folders mounted
# at the same path (append :ro for read-only); the policy must allow them. Host folders need the
# OpenShell gateway to allow host bind mounts (README, "Gear-session Jobs under OpenShell").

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
  WORK_DIR=${SETTINGS[KHAI_WORK_DIR]:-}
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

# mount_args ARRAY: append --driver-config-json binding the working folder (read-write) and each
# KHAI_SANDBOX_MOUNTS folder at its own path; nothing when there are none.
mount_args() {
  local -n arguments=$1
  local entry path read_only mounts="" entries=()
  if [ -n "$WORK_DIR" ]; then
    mounts="{\"type\":\"bind\",\"source\":\"$WORK_DIR\",\"target\":\"$WORK_DIR\",\"read_only\":false}"
  fi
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
    [ "$path" != "$WORK_DIR" ] || continue  # mounted read-write already
    mounts+="${mounts:+,}{\"type\":\"bind\",\"source\":\"$path\",\"target\":\"$path\",\"read_only\":$read_only}"
  done
  if [ -n "$mounts" ]; then
    arguments+=(--driver-config-json "{\"docker\":{\"mounts\":[$mounts]}}")
  fi
}

cmd_create() {
  local env_arguments=() mount_arguments=() policy=$POLICY_FILE
  require_image
  [ -f "$POLICY_FILE" ] || fail "policy file $POLICY_FILE not found"
  if [ -n "$WORK_DIR" ]; then
    check_work_dir "$WORK_DIR"
    prepare_work_dir "$WORK_DIR"
    RENDERED_POLICY=$(mktemp)
    trap 'rm -f "$RENDERED_POLICY"' EXIT
    render_policy "$POLICY_FILE" "$RENDERED_POLICY" "$WORK_DIR" "$(id -g)"
    policy=$RENDERED_POLICY
  fi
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
    --policy "$policy" \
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
