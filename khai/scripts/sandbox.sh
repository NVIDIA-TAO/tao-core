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
# KHAI_WORK_DIR is bind-mounted read-write into the gateway at the same path. CPU sessions and
# OpenShell GPU script grants use an owner-only directory shared with the CLI. Other modes
# prepare the shared worker layout
# (lib/common.sh, prepare_work_dir). The sandbox gets the policy file with that folder added to its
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
  WORK_DIR=${SETTINGS[KHAI_WORK_DIR]:-}
  LOG_DIR=""
  [ -z "$WORK_DIR" ] || LOG_DIR=$(gateway_log_dir "$WORK_DIR")
  STARTED=""
}

sandbox_exists() {
  openshell sandbox get "$SANDBOX_NAME" >/dev/null 2>&1
}

# The gateway imports its initial settings from .env and subsequently prefers config.yaml.
# Never silently replace an explicit request for an isolated worker with a different mode.
check_worker_mode() {
  local mode=${SETTINGS[KHAI_EXECUTION_MODE]:-} workspace=${SETTINGS[KHAI_CPU_WORKSPACE]:-} key
  local kind field
  WORKER_MODE=""
  PRIVATE_WORKSPACE=false
  PRIVATE_CV=false
  if [[ ${mode,,} =~ ^[[:space:]]*openshell[[:space:]]*$ ]]; then
    kind=EXECUTION
    WORKER_MODE=openshell
  elif [[ ${mode,,} =~ ^[[:space:]]*openshell-(cpu|gpu|targets)[[:space:]]*$ ]]; then
    kind=${BASH_REMATCH[1]^^}
    WORKER_MODE=openshell-${kind,,}
  fi
  if [[ ${ENV_EXECUTION_MODE,,} =~ ^[[:space:]]*(openshell(-(cpu|gpu|targets))?)[[:space:]]*$ && ${BASH_REMATCH[1]} != "$WORKER_MODE" ]]; then
    fail "set KHAI_EXECUTION_MODE=${BASH_REMATCH[1]} in the existing workspace config.yaml"
  fi
  if [[ ${workspace,,} =~ ^[[:space:]]*session[[:space:]]*$ ]]; then
    PRIVATE_WORKSPACE=true
    [ -n "$WORK_DIR" ] || fail "CPU sessions require a private KHAI_WORK_DIR"
  elif [[ ${ENV_CPU_WORKSPACE,,} =~ ^[[:space:]]*session[[:space:]]*$ ]]; then
    fail "set KHAI_CPU_WORKSPACE=session in the existing workspace config.yaml"
  elif [[ -n $workspace && ! ${workspace,,} =~ ^[[:space:]]*disposable[[:space:]]*$ ]]; then
    fail "KHAI_CPU_WORKSPACE must be session or disposable"
  fi
  if [[ -n $workspace && $WORKER_MODE != openshell-cpu ]]; then
    fail "set KHAI_EXECUTION_MODE=openshell-cpu in the existing workspace config.yaml"
  fi
  local transport=${SETTINGS[KHAI_WORKER_TRANSPORT]-}
  if [ -n "$ENV_WORKER_TRANSPORT" ] && [[ ${ENV_WORKER_TRANSPORT,,} != "${transport,,}" ]]; then
    fail "KHAI_WORKER_TRANSPORT differs from the existing workspace config.yaml"
  fi
  if [ -z "$WORKER_MODE" ]; then
    [[ ! -v SETTINGS[KHAI_WORKER_TRANSPORT] || ${transport,,} == ws ]] || fail "the Docker worker listener supports only ws"
    return 0
  fi
  [ "${SETTINGS[KHAI_DEPLOY_MODE]:-}" = openshell ] || fail "$WORKER_MODE requires KHAI_DEPLOY_MODE=openshell"
  if [ "$WORKER_MODE" = openshell-targets ]; then kind=TARGET; fi
  # An explicit trusted-network choice is required. Never retry TLS errors over ws.
  key=KHAI_${kind}_TLS_CA
  if [[ ! -v SETTINGS[KHAI_WORKER_TRANSPORT] && -z ${SETTINGS[$key]:-} ]]; then
    fail "Set KHAI_WORKER_TRANSPORT=ws on a trusted network or configure mutual TLS with $key"
  fi
  if [[ ! -v SETTINGS[KHAI_WORKER_TRANSPORT] || ${transport,,} =~ ^[[:space:]]*mtls[[:space:]]*$ ]]; then
    WORKER_TRANSPORT=mtls
    for field in TLS_CA TLS_CERT TLS_KEY; do
      key=KHAI_${kind}_$field
      [[ ${SETTINGS[$key]:-} == /* ]] || fail "$key must be an absolute gateway file path"
    done
  elif [[ ${transport,,} =~ ^[[:space:]]*ws[[:space:]]*$ ]]; then
    WORKER_TRANSPORT=ws
    for key in "${!SETTINGS[@]}"; do
      case "$key" in
        KHAI_CPU_TLS_*|KHAI_GPU_TLS_*|KHAI_EXECUTION_TLS_*|KHAI_TARGET_TLS_*|KHAI_WORKER_TLS_*|KHAI_CPU_WORKER_SHA256|KHAI_GPU_WORKER_SHA256)
          [ -z "${SETTINGS[$key]}" ] || fail "$key conflicts with KHAI_WORKER_TRANSPORT=ws" ;;
      esac
    done
    info "Worker WebSockets are unencrypted and unauthenticated. Use a trusted network only."
  else
    fail "KHAI_WORKER_TRANSPORT must be ws or mtls"
  fi
  if [ "$WORKER_MODE" = openshell ]; then
    check_unified_settings
    return 0
  fi
  if [ "$WORKER_MODE" = openshell-targets ]; then
    check_target_settings
    return 0
  fi
  for field in WORKER_ID TARGET_ID WORKER_SHA256; do
    if [[ $field == WORKER_SHA256 && $WORKER_TRANSPORT == ws ]]; then continue; fi
    key=KHAI_${kind}_$field
    [ -n "${SETTINGS[$key]:-}" ] || fail "$key is required for $WORKER_MODE"
  done
  if [ "$WORKER_MODE" = openshell-cpu ]; then
    [ -n "${SETTINGS[KHAI_CPU_IMAGE]:-}" ] || fail "KHAI_CPU_IMAGE is required for openshell-cpu"
  else
    for key in "${!SETTINGS[@]}"; do
      if [[ $key == KHAI_CPU_* && -n ${SETTINGS[$key]} ]]; then fail "$key conflicts with openshell-gpu"; fi
    done
    check_gpu_settings
  fi
}

# Validate unified placement before replacing a running gateway. Pass only
# enrollment settings, never model credentials or the contents of key files.
check_unified_settings() {
  local key python cv=${SETTINGS[KHAI_CV_ENABLED]:-true} listener=${SETTINGS[KHAI_WORKER_LISTENER_ENABLED]:-true}
  local args=()
  [[ ${listener,,} == true ]] || fail "openshell requires KHAI_WORKER_LISTENER_ENABLED=true"
  [[ ${cv,,} == true || ${cv,,} == false ]] || fail "set KHAI_CV_ENABLED to true or false"
  [ -n "$WORK_DIR" ] || fail "openshell requires KHAI_WORK_DIR"
  check_work_dir "$WORK_DIR"
  PRIVATE_WORKSPACE=true
  if [[ ${cv,,} == true ]]; then PRIVATE_CV=true; fi
  for key in "${!SETTINGS[@]}"; do
    case "$key" in
      KHAI_CPU_*|KHAI_GPU_WORKER_*|KHAI_GPU_TLS_*|KHAI_GPU_TARGET_ID|KHAI_GPU_MAP|KHAI_TARGET_TLS_*|KHAI_EXECUTION_TARGET_ROOT|KHAI_EXECUTION_CGROUP_PARENT)
        [ -z "${SETTINGS[$key]}" ] || fail "$key conflicts with unified openshell execution" ;;
      KHAI_WORKER_TRANSPORT|KHAI_EXECUTION_MODE|KHAI_EXECUTION_ROOT|KHAI_EXECUTION_TLS_CA|KHAI_EXECUTION_TLS_CERT|KHAI_EXECUTION_TLS_KEY|KHAI_EXECUTION_GPU_ROOT|KHAI_EXECUTION_GPU_IMAGE)
        args+=("$key=${SETTINGS[$key]}") ;;
    esac
  done
  for python in "$ROOT_DIR/.venv/bin/python" python3; do
    command -v "$python" >/dev/null 2>&1 || continue
    (cd "$ROOT_DIR/.." && "$python" -B - "$WORK_DIR" "$PRIVATE_CV" "${args[@]}" <<'PY'
import sys
from pathlib import Path

from khai.apps.config.execution import ExecutionSettings
from khai.core.errors import ValidationError
from khai.integrations.sandbox.worker_inventory import load_inventory

try:
    settings = ExecutionSettings.from_environment(dict(arg.split("=", 1) for arg in sys.argv[3:]))
    training = sys.argv[2] == "true"
    settings.check_workspace(Path(sys.argv[1]), training=training)
    inventory = load_inventory(settings.unified.root)
    for member in inventory.members:
        settings.unified.check_pin(member.certificate_sha256)
    inventory.check_routes(pytorch=settings.gpu_root is not None, training=training)
except ValidationError as error:
    sys.exit(error.info.message)
PY
    ) || fail "check unified OpenShell settings and KHAI_EXECUTION_ROOT/workers.json"
    return 0
  done
  fail "openshell requires Python on the launcher host"
}

# Validate the same inventory the gateway will load before replacing a running sandbox.
check_target_settings() {
  local key python root=${SETTINGS[KHAI_EXECUTION_TARGET_ROOT]:-}
  local cv=${SETTINGS[KHAI_CV_ENABLED]:-true} listener=${SETTINGS[KHAI_WORKER_LISTENER_ENABLED]:-true}
  [[ ${listener,,} == true ]] || fail "openshell-targets requires KHAI_WORKER_LISTENER_ENABLED=true"
  [[ ${cv,,} == false ]] || fail "openshell-targets requires KHAI_CV_ENABLED=false"
  for key in "${!SETTINGS[@]}"; do
    case "$key" in
      KHAI_CPU_*|KHAI_GPU_*|KHAI_EXECUTION_GPU_*|KHAI_EXECUTION_CGROUP_PARENT)
        [ -z "${SETTINGS[$key]}" ] || fail "$key conflicts with openshell-targets" ;;
    esac
  done
  [ -n "$WORK_DIR" ] || fail "openshell-targets requires KHAI_WORK_DIR"
  check_work_dir "$WORK_DIR"
  PRIVATE_WORKSPACE=true
  for python in "$ROOT_DIR/.venv/bin/python" python3; do
    command -v "$python" >/dev/null 2>&1 || continue
    (cd "$ROOT_DIR/.." && "$python" -B - "$WORK_DIR" "$root" "$WORKER_TRANSPORT" <<'PY'
import sys
from pathlib import Path

from khai.apps.config.execution import WorkerChannel
from khai.core.errors import ValidationError
from khai.integrations.sandbox.target_config import workers

work, root = map(Path, sys.argv[1:3])
try:
    channel = WorkerChannel(transport=sys.argv[3])
    if work not in root.parents:
        sys.exit(1)
    for worker in workers(root).values():
        if worker.target_id is None:
            sys.exit(1)
        channel.check_pin(worker.certificate_sha256)
except ValidationError as error:
    sys.exit(error.info.message)
PY
    ) || fail "check the private v3 inventory under KHAI_EXECUTION_TARGET_ROOT inside KHAI_WORK_DIR"
    return 0
  done
  fail "openshell-targets requires Python on the launcher host"
}

# Validate enrollment before replacing a running sandbox. Only paths to TLS files
# belong in the settings. The gateway validates the enrollment again at startup.
check_gpu_settings() {
  local root=${SETTINGS[KHAI_EXECUTION_GPU_ROOT]:-} image=${SETTINGS[KHAI_EXECUTION_GPU_IMAGE]:-} python
  local cv=${SETTINGS[KHAI_CV_ENABLED]:-true} listener=${SETTINGS[KHAI_WORKER_LISTENER_ENABLED]:-true}
  [ -n "$WORK_DIR" ] || fail "openshell-gpu requires KHAI_WORK_DIR"
  check_work_dir "$WORK_DIR"
  if [[ $WORKER_TRANSPORT == mtls ]]; then
    [[ ${SETTINGS[KHAI_GPU_WORKER_SHA256]} =~ ^[0-9a-f]{64}$ ]] || fail "invalid KHAI_GPU_WORKER_SHA256"
  fi
  [[ ${listener,,} != false ]] || fail "openshell-gpu requires KHAI_WORKER_LISTENER_ENABLED=true"
  [[ ${cv,,} == false ]] || fail "openshell-gpu requires KHAI_CV_ENABLED=false; use unified openshell for CV workflows"
  [[ -n $root && $image =~ ^.+@sha256:[0-9a-f]{64}$ ]] || fail "set both KHAI_EXECUTION_GPU_ROOT and a pinned KHAI_EXECUTION_GPU_IMAGE"
  PRIVATE_WORKSPACE=true
  for python in "$ROOT_DIR/.venv/bin/python" python3; do
    command -v "$python" >/dev/null 2>&1 || continue
    "$python" - "$WORK_DIR" "$root" "${SETTINGS[KHAI_GPU_MAP]:-}" <<'PY' || fail "check KHAI_GPU_MAP and use a KHAI_EXECUTION_GPU_ROOT inside KHAI_WORK_DIR"
import json, re, sys
from pathlib import Path

work, root, devices = sys.argv[1:]
try:
    if root and (".." in Path(root).parts or not Path(root).is_absolute()
                 or Path(work).resolve() not in Path(root).resolve().parents):
        sys.exit(1)
    pairs = json.loads(devices, object_pairs_hook=tuple)
    if not isinstance(pairs, tuple) or not 1 <= len(pairs) <= 64 or len(dict(pairs)) != len(pairs):
        sys.exit(1)
    for index, uuid in pairs:
        if not re.fullmatch(r"0|[1-9][0-9]{0,9}", index) or not re.fullmatch(
            r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid
        ):
            sys.exit(1)
    if len(pairs) != len({uuid.lower() for _, uuid in pairs}):
        sys.exit(1)
except (OSError, RuntimeError, TypeError, ValueError):
    sys.exit(1)
PY
    return 0
  done
  fail "openshell-gpu requires Python on the launcher host"
}

# Only the CLI and the gateway account may write session grants. Do not change
# ownership or permissions on an existing working folder.
private_gateway_directory() {
  local action=$1 python
  check_work_dir "$WORK_DIR"
  for python in "$ROOT_DIR/.venv/bin/python" python3; do
    command -v "$python" >/dev/null 2>&1 || continue
    "$python" - "$action" "$WORK_DIR" "$GATEWAY_UID" "$PRIVATE_CV" <<'PY' || fail "$WORKER_MODE requires a private (0700) KHAI_WORK_DIR owned by the non-root gateway account"
import os, stat, sys
from pathlib import Path

action, work, uid, cv = sys.argv[1:]

def descend(parent, part):
    if action == "create":
        try:
            os.mkdir(part, mode=0o700, dir_fd=parent)
        except FileExistsError:
            pass
    child = os.open(part, flags, dir_fd=parent)
    os.close(parent)
    return child

try:
    if os.geteuid() != int(uid) or ".." in Path(work).parts:
        sys.exit(1)
    os.umask(0o077)
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_PATH
    fd = os.open("/", flags)
    for part in Path(work).parts[1:]:
        fd = descend(fd, part)
    info = os.fstat(fd)
    if info.st_uid != int(uid) or stat.S_IMODE(info.st_mode) != 0o700:
        sys.exit(1)
    paths = [("logs", "gateway")]
    if cv == "true" and action == "create":
        paths.extend([("data",), ("models",)])
    for parts in paths:
        current = os.dup(fd)
        for part in parts:
            current = descend(current, part)
            info = os.fstat(current)
            if info.st_uid != int(uid) or info.st_mode & 0o022:
                sys.exit(1)
        os.close(current)
    os.close(fd)
except OSError:
    sys.exit(1)
PY
    if [[ $action == create && $PRIVATE_CV == true ]]; then
      [ ! -L "$WORK_DIR/site.json" ] || fail "site.json must not be a link"
    fi
    return 0
  done
  fail "$WORKER_MODE requires Python on the launcher host"
}

# Render the gateway's private copy or verify the effective policy supplied on stdin.
# Never print the source policy or parse diagnostics, which may include credentials.
worker_gateway_policy() {
  local python
  for python in "$ROOT_DIR/.venv/bin/python" python3; do
    if "$python" -c 'import yaml' </dev/null >/dev/null 2>&1; then
      "$python" -c '
import sys, yaml
try:
    action, work, group = sys.argv[1:]
    policy = yaml.safe_load(sys.stdin)
    if action == "render":
        policy.setdefault("landlock", {})["compatibility"] = "hard_requirement"
        if work:
            writable = policy["filesystem_policy"]["read_write"]
            if not isinstance(writable, list):
                raise ValueError()
            if work not in writable:
                writable.append(work)
            policy["process"]["run_as_group"] = group
        yaml.safe_dump(policy, sys.stdout, sort_keys=False)
    elif policy["landlock"]["compatibility"] != "hard_requirement":
        sys.exit(1)
except (AttributeError, KeyError, TypeError, ValueError, yaml.YAMLError):
    sys.exit(1)' "$1" "$WORK_DIR" "$(id -g)" 2>/dev/null
      return
    fi
  done
  fail "$WORKER_MODE requires Python with PyYAML on the launcher host"
}

verify_worker_gateway_policy() {
  [ -n "$WORKER_MODE" ] || return 0
  if ! openshell sandbox get "$SANDBOX_NAME" --policy-only 2>/dev/null | worker_gateway_policy verify; then
    if [ "$1" = create ]; then openshell sandbox stop "$SANDBOX_NAME" >/dev/null 2>&1 || true; fi
    fail "cannot verify OpenShell landlock.compatibility=hard_requirement for $WORKER_MODE"
  fi
}

# gateway_args ARRAY: append the sandbox's command: the gateway, with a log per start when there
# is a working folder.
gateway_args() {
  local -n arguments=$1
  if [ -n "$LOG_DIR" ]; then
    arguments+=(bash -c "$(gateway_script)" khai-gateway "$LOG_DIR")
  else
    arguments+=(uv run --no-sync khai gateway serve)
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
    local -A previous=()
    read_env_file "$active" previous
    for port in "${previous[KHAI_GATEWAY_PORT]:-}" "${previous[KHAI_WORKER_LISTENER_PORT]:-}"; do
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
  local -n arguments=$1
  local entry path read_only mounts="" entries=()
  if [ -n "$WORK_DIR" ]; then
    mounts="{\"type\":\"bind\",\"source\":\"$WORK_DIR\",\"target\":\"$WORK_DIR\",\"read_only\":false}"
  fi
  IFS=, read -r -a entries <<<"${SETTINGS[KHAI_SANDBOX_MOUNTS]:-}"
  if [ -n "${SETTINGS[KHAI_MODEL_CREDENTIALS_FILE]:-}" ] && [ -z "$WORK_DIR" ]; then
    [ -r "${SETTINGS[KHAI_MODEL_CREDENTIALS_FILE]}" ] || fail "inference credentials unavailable; supply them again before starting"
    entries+=("${SETTINGS[KHAI_MODEL_CREDENTIALS_FILE]}:ro")
  fi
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
  local env_arguments=() mount_arguments=() gateway_arguments=() policy=$POLICY_FILE
  check_worker_mode
  require_image
  [ -f "$POLICY_FILE" ] || fail "policy file $POLICY_FILE not found"
  if [ "$PRIVATE_WORKSPACE" = true ]; then
    private_gateway_directory create
  elif [ -n "$WORK_DIR" ]; then
    check_work_dir "$WORK_DIR"
    prepare_work_dir "$WORK_DIR"
  fi
  if [ -n "$WORK_DIR" ] || [ -n "$WORKER_MODE" ]; then
    RENDERED_POLICY=$(mktemp)
    trap 'rm -f "$RENDERED_POLICY"' EXIT
    if [ -n "$WORKER_MODE" ]; then
      worker_gateway_policy render <"$POLICY_FILE" >"$RENDERED_POLICY" || fail "cannot render the $WORKER_MODE gateway policy"
    else
      render_policy "$POLICY_FILE" "$RENDERED_POLICY" "$WORK_DIR" "$(id -g)"
    fi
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
    "${mount_arguments[@]}" \
    "${env_arguments[@]}" \
    --detach \
    -- "${gateway_arguments[@]}"
  verify_worker_gateway_policy create
  start_forwards
  wait_for_gateway "$GATEWAY_PORT" gateway_exited report_gateway
}

cmd_start() {
  check_worker_mode
  if [ "$PRIVATE_WORKSPACE" = true ]; then private_gateway_directory start; fi
  verify_worker_gateway_policy start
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
