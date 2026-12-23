#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Manage the gateway's plain Docker container, configured by .env.
#
#   scripts/container.sh run|start|stop|status|logs|delete
#   scripts/container.sh knowledge <knowledge command arguments>
#
# The container runs the image from scripts/build_image.sh on the host network: the gateway
# listens on this machine's 127.0.0.1:KHAI_GATEWAY_PORT, for the khai CLI, and the worker
# listener on KHAI_WORKER_LISTENER_ADDRESS:KHAI_WORKER_LISTENER_PORT, for GPU workers. The
# databases live in a named volume: replacement and delete preserve their state, and run gives the
# volume's files to the image's user, whose uid follows the account that built the image. KHAI_WORK_DIR, the
# gateway's working folder, is created (lib/common.sh, prepare_work_dir) and bind-mounted read-write
# at the same path, with the gateway in the folder's group, so a worker of this machine shares it.
#
# With a working folder the gateway also writes its output to a log per start in
# KHAI_WORK_DIR/logs/gateway (lib/common.sh, gateway_script); `docker logs` keeps it as well. When the
# gateway exits or does not answer, run and start print the container's state and its last output.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

usage() {
  info "Usage: $0 run|start|stop|status|logs|delete|knowledge [arguments...]"
  info "  run      start a new container from the built image (preserves its named state volume)"
  info "  start    start the stopped container"
  info "  stop     stop the container (its database is kept)"
  info "  status   show the container state"
  info "  logs     follow the gateway output, including the GPU smoke test steps"
  info "  delete   delete the container; keep its named state volume"
  info "  knowledge run a knowledge CLI command inside the running container with its settings"
}

read_container_settings() {
  load_settings
  CONTAINER_NAME=$(setting KHAI_CONTAINER_NAME)
  GATEWAY_PORT=$(setting KHAI_GATEWAY_PORT)
  WORK_DIR=$(env_of SETTING_ KHAI_WORK_DIR)
  LOG_DIR=""
  [ -z "$WORK_DIR" ] || LOG_DIR=$(gateway_log_dir "$WORK_DIR")
  STARTED=""
  STATE_VOLUME=$(env_of SETTING_ KHAI_CONTAINER_STATE_VOLUME)
  STATE_VOLUME=${STATE_VOLUME:-${CONTAINER_NAME}-state}
  [[ "$STATE_VOLUME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || fail "invalid KHAI_CONTAINER_STATE_VOLUME"
  # Keep the gateway and knowledge CLI on the same persisted database locations.
  [ -n "$(env_of SETTING_ KHAI_DATABASE_PATH)" ] ||
    env_put SETTING_ KHAI_DATABASE_PATH /var/lib/khai/khai.db
  [ -n "$(env_of SETTING_ KHAI_RAG_DATABASE_PATH)" ] ||
    env_put SETTING_ KHAI_RAG_DATABASE_PATH /var/lib/khai/knowledge.db
  local key path
  for key in KHAI_DATABASE_PATH KHAI_RAG_DATABASE_PATH; do
    path=$(env_of SETTING_ "$key")
    case "$path" in
      /var/lib/khai/*) ;;
      *) fail "$key must be inside /var/lib/khai for container state persistence" ;;
    esac
    case "/${path#/}/" in
      */../* | */./*) fail "$key must not contain dot path segments" ;;
    esac
  done
}

container_exists() {
  docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1
}

# The container's state, for example "exited (exit code 1)"; nothing when there is no container.
container_state() {
  docker container inspect --format '{{.State.Status}} (exit code {{.State.ExitCode}})' "$CONTAINER_NAME" \
    2>/dev/null || true
}

# Whether the gateway has exited: its container then stopped.
gateway_exited() {
  case "$(container_state)" in
    exited* | dead*) return 0 ;;
  esac
  return 1
}

# Why the gateway does not answer: the container's state and the gateway's last output, from its
# log of this start or, without one, from Docker.
report_gateway() {
  local log line
  info "Container $CONTAINER_NAME: $(container_state)"
  log=$(newest_gateway_log "$LOG_DIR" "$STARTED")
  if [ -n "$log" ]; then
    show_gateway_log "$log"
  else
    info "The gateway's last output (docker logs $CONTAINER_NAME):"
    while IFS= read -r line || [ -n "$line" ]; do
      info "  $line"
    done < <(docker logs --tail 20 "$CONTAINER_NAME" 2>&1)
  fi
}

cmd_run() {
  local work_arguments=() image_arguments=("$IMAGE_TAG")
  require_image
  if [ -n "$WORK_DIR" ]; then
    check_work_dir "$WORK_DIR"
    prepare_work_dir "$WORK_DIR"
    work_arguments=(--mount "type=bind,src=$WORK_DIR,dst=$WORK_DIR" --group-add "$(id -g)")
    image_arguments=(--entrypoint bash "$IMAGE_TAG" -c "$(gateway_script)" khai-gateway "$LOG_DIR")
  fi
  prepare_gateway_credentials
  local keys
  keys=$(env_of SETTING_ KHAI_MODEL_CREDENTIALS_FILE)
  if [ -n "$keys" ] && [ -z "$WORK_DIR" ]; then
    [ -r "$keys" ] || fail "inference credentials unavailable; supply them again before starting"
    work_arguments+=(--mount "type=bind,src=$keys,dst=$keys,readonly")
  fi
  # Refuse to replace a container whose state lived only in its writable layer. An
  # operator must export that state before explicitly deleting the old container.
  if container_exists; then
    local mounted_volume
    mounted_volume=$(docker container inspect --format '{{range .Mounts}}{{if eq .Destination "/var/lib/khai"}}{{.Name}}{{end}}{{end}}' "$CONTAINER_NAME")
    [ "$mounted_volume" = "$STATE_VOLUME" ] || fail "existing container does not use state volume $STATE_VOLUME; export its state before deleting it"
    info "Replacing $CONTAINER_NAME; preserving state volume $STATE_VOLUME."
    docker rm -f "$CONTAINER_NAME" >/dev/null
  fi
  if docker volume inspect "$STATE_VOLUME" >/dev/null 2>&1; then
    # The volume's files keep the owner they had under the image that created them; give them to this
    # image's user, whose uid is the account that built the image (build_image.sh).
    docker run --rm --network none --user 0 --entrypoint chown \
      --mount "type=volume,src=$STATE_VOLUME,dst=/var/lib/khai" "$IMAGE_TAG" -R sandbox:sandbox /var/lib/khai \
      || fail "cannot give the state volume $STATE_VOLUME to the image's user"
  else
    docker volume create "$STATE_VOLUME" >/dev/null
  fi
  # Use a short-lived private env file for deployment settings. The bootstrap credentials travel in the shared workspace.
  GATEWAY_ENV_FILE=$(mktemp)
  trap 'rm -f "$GATEWAY_ENV_FILE"' EXIT
  write_gateway_env_file "$GATEWAY_ENV_FILE"
  STARTED=$(utc_now)
  docker run --detach --name "$CONTAINER_NAME" --network host \
    --mount "type=volume,src=$STATE_VOLUME,dst=/var/lib/khai" \
    ${work_arguments[@]+"${work_arguments[@]}"} \
    --env-file "$GATEWAY_ENV_FILE" "${image_arguments[@]}"
  rm -f "$GATEWAY_ENV_FILE"
  wait_for_gateway "$GATEWAY_PORT" gateway_exited report_gateway
}

cmd_start() {
  STARTED=$(utc_now)
  docker start "$CONTAINER_NAME" >/dev/null
  wait_for_gateway "$GATEWAY_PORT" gateway_exited report_gateway
}

cmd_status() {
  docker ps --all --filter "name=^${CONTAINER_NAME}\$" --format "{{.Names}}  {{.Status}}  {{.Image}}"
}

main() {
  if [ $# -lt 1 ]; then
    usage >&2
    exit 2
  fi
  case "$1" in
    help | -h | --help)
      usage
      return 0
      ;;
    knowledge) [ $# -ge 2 ] || { usage >&2; exit 2; } ;;
    run | start | stop | status | logs | delete)
      [ $# -eq 1 ] || { usage >&2; exit 2; } ;;
    *)
      usage >&2
      exit 2
      ;;
  esac
  require_command docker
  read_container_settings
  case "$1" in
    run) cmd_run ;;
    start) cmd_start ;;
    stop) docker stop "$CONTAINER_NAME" ;;
    status) cmd_status ;;
    logs) docker logs --follow "$CONTAINER_NAME" ;;
    delete) docker rm -f "$CONTAINER_NAME" ;;
    knowledge)
      shift
      docker exec "$CONTAINER_NAME" uv run --no-sync khai knowledge "$@"
      ;;
  esac
}

main "$@"
