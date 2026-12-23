#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Manage the gateway's NVIDIA OpenShell sandbox, configured by .env.
#
#   scripts/sandbox.sh create|start|stop|status|logs|delete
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
# is not changed). The gateway runs as the image's user, whose uid is this account's
# (scripts/build_image.sh), so it can change the files this account puts in the folder and this
# account the files it writes. KHAI_SANDBOX_MOUNTS (optional): more comma-separated absolute host folders mounted
# at the same path (append :ro for read-only); the policy must allow them. Host folders need the
# OpenShell gateway to allow host bind mounts (README, "Gear-session Jobs under OpenShell").
#
# OpenShell keeps none of the gateway's output, so with a working folder the gateway also writes it
# to a log per start in KHAI_WORK_DIR/logs/gateway (lib/common.sh, gateway_script). When the gateway
# exits or does not answer, create and start print the sandbox's state and the end of that log.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

usage() {
  info "Usage: $0 create|start|stop|status|delete"
  info "  create   create the sandbox from the built image (replaces an existing one and its database)"
  info "  start    start the stopped sandbox and restore both port forwards"
  info "  stop     remove the port forwards and stop the sandbox (its database is kept)"
  info "  status   show the sandbox phase and the port forwards"
  info "  logs     follow the gateway's newest log (KHAI_WORK_DIR/logs/gateway)"
  info "  delete   delete the sandbox and its database"
}

read_sandbox_settings() {
  load_settings
  SANDBOX_NAME=$(setting KHAI_SANDBOX_NAME)
  POLICY_FILE=$(repository_path "$(setting KHAI_SANDBOX_POLICY_FILE)")
  GATEWAY_PORT=$(setting KHAI_GATEWAY_PORT)
  LISTENER_ADDRESS=$(setting KHAI_WORKER_LISTENER_ADDRESS)
  LISTENER_PORT=$(setting KHAI_WORKER_LISTENER_PORT)
  WORK_DIR=$(env_of SETTING_ KHAI_WORK_DIR)
  LOG_DIR=""
  [ -z "$WORK_DIR" ] || LOG_DIR=$(gateway_log_dir "$WORK_DIR")
  STARTED=""
}

sandbox_exists() {
  openshell sandbox get "$SANDBOX_NAME" >/dev/null 2>&1
}

# gateway_args ARRAY: append the sandbox's command: the gateway, with a log per start when there
# is a working folder.
gateway_args() {
  local _gateway_script
  if [ -n "$LOG_DIR" ]; then
    _gateway_script=$(gateway_script)
    array_append "$1" bash -c "$_gateway_script" khai-gateway "$LOG_DIR"
  else
    array_append "$1" uv run --no-sync khai gateway serve
  fi
}

# Whether the gateway has exited: OpenShell then puts the sandbox in phase Error.
gateway_exited() {
  [[ $(openshell sandbox get "$SANDBOX_NAME" 2>/dev/null) == *"Phase: Error"* ]]
}

# Why the gateway does not answer: the sandbox's state and the end of the gateway's log of this start.
report_gateway() {
  local log
  info "Sandbox $SANDBOX_NAME:"
  openshell sandbox get "$SANDBOX_NAME" 2>/dev/null | grep -E "Phase:|Exit Code:|Ready:" || true
  log=$(newest_gateway_log "$LOG_DIR" "$STARTED")
  if [ -n "$log" ]; then
    show_gateway_log "$log"
  elif [ -n "$LOG_DIR" ]; then
    info "The gateway wrote no log in $LOG_DIR (README, \"When the gateway does not start\")."
  else
    info "Without KHAI_WORK_DIR the gateway's output is not kept (README, \"When the gateway does not start\")."
  fi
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
  if [[ $LISTENER_ADDRESS == *:* ]]; then
    forward_port "[$LISTENER_ADDRESS]:$LISTENER_PORT"
  else
    forward_port "$LISTENER_ADDRESS:$LISTENER_PORT"
  fi
}

stop_forwards() {
  local port active=$WORK_DIR/.gateway-address.env
  local ports=("$GATEWAY_PORT" "$LISTENER_PORT")
  if [ -n "$WORK_DIR" ] && [ -r "$active" ]; then
    read_env_file "$active" PREVIOUS_
    for port in "$(env_of PREVIOUS_ KHAI_GATEWAY_PORT)" "$(env_of PREVIOUS_ KHAI_WORKER_LISTENER_PORT)"; do
      [[ $port =~ ^[0-9]{1,5}$ ]] && ports+=("$port")
    done
  fi
  for port in "${ports[@]}"; do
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
  local entry path read_only mounts="" entries=()
  if [ -n "$WORK_DIR" ]; then
    mounts="{\"type\":\"bind\",\"source\":\"$WORK_DIR\",\"target\":\"$WORK_DIR\",\"read_only\":false}"
  fi
  IFS=, read -r -a entries <<<"$(env_of SETTING_ KHAI_SANDBOX_MOUNTS)"
  if [ -n "$(env_of SETTING_ KHAI_MODEL_CREDENTIALS_FILE)" ] && [ -z "$WORK_DIR" ]; then
    [ -r "$(env_of SETTING_ KHAI_MODEL_CREDENTIALS_FILE)" ] || fail "inference credentials unavailable; supply them again before starting"
    entries+=("$(env_of SETTING_ KHAI_MODEL_CREDENTIALS_FILE):ro")
  fi
  for entry in ${entries[@]+"${entries[@]}"}; do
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
    array_append "$1" --driver-config-json "{\"docker\":{\"mounts\":[$mounts]}}"
  fi
}

cmd_create() {
  local env_arguments=() mount_arguments=() gateway_arguments=() policy=$POLICY_FILE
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
  prepare_gateway_credentials
  gateway_env_args env_arguments
  mount_args mount_arguments
  gateway_args gateway_arguments
  if sandbox_exists; then
    info "Replacing the existing sandbox $SANDBOX_NAME (its database is lost)."
    delete_sandbox
  fi
  STARTED=$(utc_now)
  openshell sandbox create \
    --name "$SANDBOX_NAME" \
    --from "$IMAGE_TAG" \
    --policy "$policy" \
    ${mount_arguments[@]+"${mount_arguments[@]}"} \
    ${env_arguments[@]+"${env_arguments[@]}"} \
    --detach \
    -- "${gateway_arguments[@]}"
  start_forwards
  wait_for_gateway "$GATEWAY_PORT" gateway_exited report_gateway
}

cmd_start() {
  STARTED=$(utc_now)
  stop_forwards
  openshell sandbox start "$SANDBOX_NAME"
  # The sandbox starts the gateway again; restore its forwards with the saved ports.
  start_forwards
  wait_for_gateway "$GATEWAY_PORT" gateway_exited report_gateway
}

# Follow the gateway's newest log.
cmd_logs() {
  local log
  [ -n "$LOG_DIR" ] || fail "without KHAI_WORK_DIR the gateway's output is not kept in a log"
  log=$(newest_gateway_log "$LOG_DIR")
  [ -n "$log" ] || fail "no gateway log in $LOG_DIR yet"
  info "Following $log; Ctrl-C stops following, not the gateway."
  exec tail -n 100 -f "$log"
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
    create | start | stop | status | logs | delete) ;;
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
    logs) cmd_logs ;;
    delete) delete_sandbox ;;
  esac
}

main "$@"
