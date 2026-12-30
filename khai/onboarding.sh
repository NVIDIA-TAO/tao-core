#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# First-time setup of the KHAI gateway on this machine. Run it from a fresh clone:
#
#   ./onboarding.sh
#
# The gateway runs directly on the host as a systemd user service, in an NVIDIA OpenShell
# sandbox or in a plain Docker container. All three read the settings collected in .env.
#
# OpenShell mounts a host folder into a sandbox only when its gateway's config switches host bind
# mounts on; OpenShell calls that an unsafe operator override, because every sandbox of that
# gateway may then mount host folders, so onboarding asks first.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/scripts/lib/common.sh"

OPENSHELL_CONFIG_DIR="$HOME/.config/openshell"
CLI_COMMAND=khai

print_welcome() {
  info "KHAI gateway onboarding"
  if [ ! -f "$ENV_FILE" ]; then
    info "Answers in [brackets] are defaults; press Enter to accept them."
  fi
}

check_docker() {
  require_command docker
  docker info >/dev/null 2>&1 \
    || fail "Docker is not reachable for $(id -un); start it and allow this account to use it"
}

choose_deploy_mode() {
  local answer default=host current=
  if [ -f "$ENV_FILE" ]; then
    load_settings
    default=${SETTINGS[KHAI_DEPLOY_MODE]:-host}
    current=${SETTINGS[KHAI_DEPLOY_MODE]:-}
  fi
  step "Where should the gateway run?"
  info "Host runs the gateway directly as your Linux account's systemd user service."
  info "An OpenShell sandbox restricts the gateway's files and network to deploy/openshell/policy.yaml."
  info "A plain Docker container shares this machine's network."
  while true; do
    ask answer "Gateway deployment (host, openshell, docker)" "$default" "$current"
    case "${answer,,}" in
      host) DEPLOY_MODE=host; break ;;
      openshell|y|yes) DEPLOY_MODE=openshell; break ;;
      docker|n|no) DEPLOY_MODE=docker; break ;;
      *) warn "Choose host, openshell or docker." ;;
    esac
  done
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
  if [ "$LOCAL_WORKER" = y ]; then
    "$SCRIPTS_DIR/configure_env.sh" "$DEPLOY_MODE" "$WORKER_ROOT/data"
  else
    "$SCRIPTS_DIR/configure_env.sh" "$DEPLOY_MODE"
  fi
}

# The config file the OpenShell gateway reads (OPENSHELL_GATEWAY_CONFIG in its gateway.env), or nothing.
openshell_gateway_config() {
  local line value=""
  [ -f "$OPENSHELL_CONFIG_DIR/gateway.env" ] || return 0
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in
      OPENSHELL_GATEWAY_CONFIG=*) value=$(strip_quotes "${line#OPENSHELL_GATEWAY_CONFIG=}") ;;
    esac
  done <"$OPENSHELL_CONFIG_DIR/gateway.env"
  printf '%s' "$value"
}

bind_mounts_enabled() {
  local config
  config=$(openshell_gateway_config)
  [ -n "$config" ] && [ -f "$config" ] \
    && grep -Eq '^[[:space:]]*allow_driver_config[[:space:]]*=[[:space:]]*true' "$config" \
    && grep -Eq '^[[:space:]]*enable_bind_mounts[[:space:]]*=[[:space:]]*true' "$config"
}

# The sandbox mounts the working folder, so the OpenShell gateway must allow host bind mounts. When it
# does not, write the README's gateway config (only where none exists) and restart the gateway, after
# asking; an existing config is left for you to change.
ensure_bind_mounts() {
  local config="$OPENSHELL_CONFIG_DIR/gateway.toml" existing
  step "OpenShell host folders"
  if bind_mounts_enabled; then
    info "The OpenShell gateway lets sandboxes mount host folders."
    return 0
  fi
  info "The sandbox mounts the working folder from this machine. The OpenShell gateway allows that only"
  info "with host bind mounts switched on, which OpenShell calls an unsafe operator override: every"
  info "sandbox of this OpenShell gateway may then mount host folders."
  existing=$(openshell_gateway_config)
  if [ -n "$existing" ] || [ -e "$config" ]; then
    fail "the OpenShell gateway has its own config (${existing:-$config}): set allow_driver_config = true" \
      "and enable_bind_mounts = true in it (README, Gear-session Jobs under OpenShell), restart it and" \
      "run ./onboarding.sh again"
  fi
  confirm "Switch host bind mounts on and restart the OpenShell gateway?" y \
    || fail "the sandbox cannot mount the working folder without host bind mounts; run ./onboarding.sh" \
      "again to switch them on"
  mkdir -p "$OPENSHELL_CONFIG_DIR"
  cat >"$config" <<'EOF'
[openshell]
version = 2

[openshell.gateway]
compute_driver = "docker"

[openshell.drivers.docker]
socket_path = "/var/run/docker.sock"
allow_driver_config = true
enable_bind_mounts = true

[openshell.drivers.docker.resource_admission]
enabled = false
EOF
  printf 'OPENSHELL_GATEWAY_CONFIG=%s\n' "$config" >>"$OPENSHELL_CONFIG_DIR/gateway.env"
  info "Wrote $config and named it in $OPENSHELL_CONFIG_DIR/gateway.env."
  restart_gateway_service
}

build_image() {
  step "Gateway image"
  "$SCRIPTS_DIR/build_image.sh"
}

start_gateway() {
  step "Starting the gateway"
  case "$DEPLOY_MODE" in
    host) "$SCRIPTS_DIR/host.sh" ;;
    openshell) "$SCRIPTS_DIR/sandbox.sh" create ;;
    docker) "$SCRIPTS_DIR/container.sh" run ;;
  esac
}

install_cli() {
  local -a knowledge=()
  # A host gateway runs from .venv, so it needs the CPU knowledge base there too.
  [ "$DEPLOY_MODE" != host ] || knowledge=(--with-rag)
  step "khai CLI"
  if confirm "Install the khai CLI on this machine (into .venv, and the khai command into ~/.local/bin)?" y; then
    "$SCRIPTS_DIR/install_cli.sh" "${knowledge[@]}"
  elif [ "$DEPLOY_MODE" = host ]; then
    "$SCRIPTS_DIR/install_cli.sh" --venv-only "${knowledge[@]}"
    CLI_COMMAND=.venv/bin/khai
  else
    info "Skipped; run scripts/install_cli.sh later to install it."
  fi
}

# A host gateway's embedding model: the knowledge pack's model at its pinned revision, downloaded once into
# the working folder (the images bundle the same files). The gateway installs the pack's collections into
# its knowledge database when it starts, so the knowledge base needs nothing else.
ensure_knowledge_model() {
  local directory
  load_settings
  directory=${SETTINGS[KHAI_RAG_MODEL_DIRECTORY]:-}
  [ -f "$KNOWLEDGE_PACK_ENV" ] && [ "${SETTINGS[KHAI_RAG_ENABLED]:-false}" = true ] && [ -n "$directory" ] \
    || return 0
  step "Knowledge base"
  if [ -f "$directory/khai-model-source.json" ]; then
    info "Embedding model: $directory"
    return 0
  fi
  info "Downloading the knowledge base's embedding model $(pack_value MODEL_ID) (about 300 MB, once) to $directory..."
  "$ROOT_DIR/.venv/bin/python" "$SCRIPTS_DIR/embedding_model.py" download --model-id "$(pack_value MODEL_ID)" \
    --revision "$(pack_value MODEL_REVISION)" --output-directory "$directory" \
    || fail "the embedding model could not be downloaded (HTTPS_PROXY is used when set); run ./onboarding.sh" \
      "again, or put the model files in $directory"
}

# Where a worker on this machine is installed: its working directory (KHAI_TARGET_ROOT), holding its
# environment, state, worker.json and service, and data/, the only folder its containers may mount.
WORKER_ROOT=${KHAI_WORKER_ROOT:-$HOME/khai-worker}
SETUP_WORKER="$ROOT_DIR/integrations/compute/scripts/setup_worker.sh"
LOCAL_WORKER=n  # y: a GPU worker is installed on this machine

# The address a worker on this machine dials: the listener's own, or loopback when it binds every
# interface (the sandbox forward or the host-network container listens there too).
local_listener_host() {
  local address
  address=$(setting KHAI_WORKER_LISTENER_ADDRESS)
  case "$address" in
    0.0.0.0) address=127.0.0.1 ;;
    ::) address=::1 ;;
  esac
  printf '%s' "$address"
}

# The address a worker on another machine dials: the listener's own, else this machine's first
# address (hostname -I), else a placeholder to fill in.
remote_listener_host() {
  local address
  address=$(setting KHAI_WORKER_LISTENER_ADDRESS)
  if [ "$address" = 0.0.0.0 ]; then
    address=""
    if command -v hostname >/dev/null 2>&1; then
      address=$(hostname -I 2>/dev/null | { read -r first _ || true; printf '%s' "${first:-}"; })
    fi
    [ -n "$address" ] || address='<address of this machine>'
  fi
  printf '%s' "$address"
}

# Whether the worker channel is encrypted.
channel_encrypted() {
  [ -n "${SETTINGS[KHAI_WORKER_LISTENER_CERTIFICATE]:-}" ]
}

# On an encrypted channel the worker needs the certificate that signed the gateway's: from KHAI_HOST_CA_FILE,
# or the copy that an earlier setup made. With KHAI_HOST_CERTIFICATE_NAME this machine trusts it already.
require_host_certificate() {
  if [ -n "${KHAI_HOST_CA_FILE:-}${KHAI_HOST_CERTIFICATE_NAME:-}" ] || [ -f "$WORKER_ROOT/host-ca.pem" ]; then return 0; fi
  fail "the worker channel is encrypted, so the worker on this machine needs the certificate that signed the" \
    "gateway's: run ./onboarding.sh again with KHAI_HOST_CA_FILE=<certificate>"
}

# Whether a GPU worker runs on this machine too. Then the gateway's working folder is the worker's
# data folder (WORKER_ROOT/data). The host gateway accesses it directly; image-based gateways
# mount it at the same path.
choose_worker() {
  local problem
  step "GPU worker"
  info "A GPU worker on this machine is installed into $WORKER_ROOT; the gateway then works in its"
  info "data folder, $WORKER_ROOT/data, so the gateway and the worker share files directly."
  if confirm "Install a GPU worker on this machine (needs Ubuntu, Docker and passwordless sudo)?" y; then
    problem=$(work_dir_problem "$WORKER_ROOT/data")
    [ -z "$problem" ] || fail "the worker's data folder $WORKER_ROOT/data is $problem; set KHAI_WORKER_ROOT elsewhere"
    LOCAL_WORKER=y
  fi
}

# Install the worker on this machine (setup_worker.sh), its KHAI_HOST and KHAI_HOST_PORT the gateway's
# worker listener. Image-based gateways start after worker setup claims the root. The host
# gateway claims the root separately so its listener is ready before the worker registers.
install_worker() {
  local encrypted=false
  load_settings
  step "Installing the GPU worker"
  if channel_encrypted; then
    encrypted=true
    require_host_certificate
  fi
  KHAI_TARGET_ROOT="$WORKER_ROOT" KHAI_HOST="$(local_listener_host)" \
    KHAI_HOST_PORT="$(setting KHAI_WORKER_LISTENER_PORT)" KHAI_HOST_TLS="$encrypted" bash "$SETUP_WORKER" \
    || fail "the worker setup stopped (its KHAI_SETUP_ERROR code is above; log: $WORKER_ROOT/setup.log)." \
      "Fix the cause and run ./onboarding.sh again."
  info "The worker is installed in $WORKER_ROOT and registers with the gateway once it runs."
}

print_next_steps() {
  local manage=scripts/container.sh work_dir port listener
  load_settings
  if [ "$DEPLOY_MODE" = openshell ]; then
    manage=scripts/sandbox.sh
  fi
  work_dir=$(setting KHAI_WORK_DIR)
  port=$(setting KHAI_WORKER_LISTENER_PORT)
  listener=$(setting KHAI_WORKER_LISTENER_ADDRESS)
  step "Done"
  if [ "$CLI_COMMAND" = .venv/bin/khai ]; then info "From $ROOT_DIR:"; fi
  info "Chat:        $CLI_COMMAND session new"
  if [ "$DEPLOY_MODE" = host ]; then
    info "Manage:      systemctl --user status|stop|start|restart khai-gateway.service"
    info "Logs:        journalctl --user -u khai-gateway.service -f"
  else
    info "Manage:      $manage status|logs|stop|start|delete"
    info "Logs:        $(gateway_log_dir "$work_dir")/, one per gateway start; '$manage logs' follows it."
  fi
  info "Working folder: $work_dir (see README, Working folder)."
  info "Use /model to view or change inference profiles, /ngc_api and /hugging_face for registry credentials, and /system for gateway settings."
  if [ "$LOCAL_WORKER" = y ]; then
    info "GPU worker:  installed in $WORKER_ROOT, sharing $work_dir with the gateway."
  else
    info "GPU worker on another machine: clone this repository there and run, from the root of the clone:"
    if channel_encrypted; then
      info "  KHAI_TARGET_ROOT=\$HOME/khai-worker KHAI_HOST=$(remote_listener_host) KHAI_HOST_PORT=$port" \
        "KHAI_HOST_TLS=true KHAI_HOST_CA_FILE=<certificate>" \
        "bash khai/integrations/compute/scripts/setup_worker.sh"
      info "  The worker checks the gateway with a copy of the certificate that signed the gateway's."
    else
      info "  KHAI_TARGET_ROOT=\$HOME/khai-worker KHAI_HOST=$(remote_listener_host) KHAI_HOST_PORT=$port" \
        "bash khai/integrations/compute/scripts/setup_worker.sh"
    fi
    info "  Every machine that reaches port $port can register as a worker: use it on a trusted network only."
    info "  It shares no folder with the gateway: the gateway sends it the files of a plan."
    info "  For large data S3 is faster: write transfers_url into site.json in the working folder (README, A GPU worker on another machine)."
    if [ "$listener" = 127.0.0.1 ]; then
      warn "the worker listener accepts this machine only (KHAI_WORKER_LISTENER_ADDRESS=127.0.0.1)"
    fi
  fi
  info "Workers:     $CLI_COMMAND worker list   (which are registered, and which have to be upgraded)"
  info "Smoke test:  $CLI_COMMAND smoke-test gpu \\"
  info "               --s3-endpoint <url> --s3-bucket <bucket> --s3-access-key-id <id> --s3-secret-access-key <key>"
  if [ "$DEPLOY_MODE" = openshell ]; then
    info "             The sandbox policy must allow the S3 endpoint first (see README)."
  fi
}

main() {
  print_welcome
  choose_deploy_mode
  if [ "$DEPLOY_MODE" != host ]; then
    check_docker
  fi
  if [ "$DEPLOY_MODE" = openshell ]; then
    ensure_openshell
  fi
  choose_worker
  configure
  if [ "$DEPLOY_MODE" = openshell ]; then
    ensure_bind_mounts
  fi
  if [ "$DEPLOY_MODE" = host ]; then
    install_cli
    ensure_knowledge_model
    if [ "$LOCAL_WORKER" = y ]; then
      # Claim the empty root before the gateway creates data/. Start the worker only after
      # this gateway owns its ports so it cannot register with a neighbour's listener.
      "$ROOT_DIR/.venv/bin/python" "${SETUP_WORKER%.sh}.py" --claim-root "$WORKER_ROOT"
    fi
    start_gateway
    if [ "$LOCAL_WORKER" = y ]; then install_worker; fi
  else
    if [ "$LOCAL_WORKER" = y ]; then install_worker; fi
    build_image
    start_gateway
    install_cli
  fi
  print_next_steps
}

main "$@"
