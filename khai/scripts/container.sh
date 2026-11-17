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
# databases live in a named volume: replacement and delete preserve their state. KHAI_WORK_DIR, the
# gateway's working folder, is created (lib/common.sh, prepare_work_dir) and bind-mounted read-write
# at the same path, with the gateway in the folder's group, so a worker of this machine shares it.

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
  WORK_DIR=${SETTINGS[KHAI_WORK_DIR]:-}
  STATE_VOLUME=${SETTINGS[KHAI_CONTAINER_STATE_VOLUME]:-${CONTAINER_NAME}-state}
  [[ "$STATE_VOLUME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || fail "invalid KHAI_CONTAINER_STATE_VOLUME"
  # Keep the gateway and knowledge CLI on the same persisted database locations.
  SETTINGS[KHAI_DATABASE_PATH]=${SETTINGS[KHAI_DATABASE_PATH]:-/var/lib/khai/khai.db}
  SETTINGS[KHAI_RAG_DATABASE_PATH]=${SETTINGS[KHAI_RAG_DATABASE_PATH]:-/var/lib/khai/knowledge.db}
  local key path
  for key in KHAI_DATABASE_PATH KHAI_RAG_DATABASE_PATH; do
    path=${SETTINGS[$key]}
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

cmd_run() {
  local work_arguments=()
  require_image
  if [ -n "$WORK_DIR" ]; then
    check_work_dir "$WORK_DIR"
    prepare_work_dir "$WORK_DIR"
    work_arguments=(--mount "type=bind,src=$WORK_DIR,dst=$WORK_DIR" --group-add "$(id -g)")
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
  docker volume inspect "$STATE_VOLUME" >/dev/null 2>&1 || docker volume create "$STATE_VOLUME" >/dev/null
  # The settings include the model key, so they go through a private file rather than the
  # command line, and the file is removed as soon as Docker has read it.
  GATEWAY_ENV_FILE=$(mktemp)
  trap 'rm -f "$GATEWAY_ENV_FILE"' EXIT
  write_gateway_env_file "$GATEWAY_ENV_FILE"
  docker run --detach --name "$CONTAINER_NAME" --network host \
    --mount "type=volume,src=$STATE_VOLUME,dst=/var/lib/khai" \
    "${work_arguments[@]}" \
    --env-file "$GATEWAY_ENV_FILE" "$IMAGE_TAG"
  rm -f "$GATEWAY_ENV_FILE"
  wait_for_gateway "$GATEWAY_PORT"
}

cmd_start() {
  docker start "$CONTAINER_NAME" >/dev/null
  wait_for_gateway "$GATEWAY_PORT"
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
