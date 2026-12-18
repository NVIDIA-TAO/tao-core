#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Install or restart the gateway as this account's systemd user service.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

unit=khai-gateway.service
unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
require_command systemctl
require_command ss
require_command curl
[ -x "$ROOT_DIR/.venv/bin/khai" ] || fail "install the host runtime with scripts/install_cli.sh --venv-only"
load_settings
work_dir=$(setting KHAI_WORK_DIR)
port=$(setting KHAI_GATEWAY_PORT)
listener_port=$(setting KHAI_WORKER_LISTENER_PORT)
listener_enabled=${SETTINGS[KHAI_WORKER_LISTENER_ENABLED]:-true}
unset_settings=()
for key in "${!SETTINGS[@]}"; do
  is_model_key "$key" "${SETTINGS[KHAI_LLM_API_KEY_ENV]:-KHAI_LLM_API_KEY}" || unset_settings+=("$key")
  [[ $key =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || fail "invalid setting name in $ENV_FILE"
done
check_work_dir "$work_dir"
prepare_work_dir "$work_dir"

# WorkingDirectory takes a literal path. Only percent specifiers need escaping. A trailing
# slash also preserves a final space or backslash. ExecStart then needs no checkout path.
[[ $ROOT_DIR != *[[:cntrl:]]* ]] || fail "systemd needs a checkout path without control characters"
mkdir -p "$unit_dir"
staged=$(mktemp "$unit_dir/.khai-gateway.XXXXXX")
trap 'rm -f "$staged"' EXIT
cat >"$staged" <<EOF
[Unit]
Description=KHAI gateway

[Service]
Type=exec
WorkingDirectory=${ROOT_DIR//%/%%}/
Environment=KHAI_ENV_FILE=.env
# The launcher's bootstrap settings take precedence over values inherited by the user manager.
UnsetEnvironment=KHAI_GATEWAY_HOST KHAI_WORKER_LISTENER_ENABLED ${unset_settings[*]}
ExecStart=/usr/bin/env .venv/bin/khai gateway serve
Restart=on-failure
RestartSec=5
UMask=0077

[Install]
WantedBy=default.target
EOF
mv -f "$staged" "$unit_dir/$unit"
systemctl --user daemon-reload
systemctl --user restart "$unit" || fail "could not start $unit; see journalctl --user -u $unit"

# Another account's gateway can answer the same HTTP probe while ours is still starting.
# Check that both listening sockets belong to our unit's main process before reporting ready.
owns_socket() {
  local sockets
  sockets=$(ss -H -ltnp "sport = :$1") || return 1
  [[ $sockets == *"pid=$pid,"* ]]
}

# An opt-in host sandbox may need to pull its image, run the gateway probe and confirm deletion.
attempts=60
execution_mode=${SETTINGS[KHAI_EXECUTION_MODE]:-auto}
if [[ ${execution_mode,,} = scratch ]]; then attempts=180; fi
for ((attempt = 0; attempt < attempts; attempt++)); do
  systemctl --user is-active --quiet "$unit" || break
  pid=$(systemctl --user show -p MainPID --value "$unit")
  if [[ $pid =~ ^[1-9][0-9]*$ ]] && owns_socket "$port"; then
    case "${listener_enabled,,}:$listener_port" in
      0:*|false:*|no:*|off:*|*:0) ;;  # disabled, or an explicitly requested ephemeral port
      *) owns_socket "$listener_port" || break ;;
    esac
    if curl -fsS --max-time 2 "http://127.0.0.1:$port/v1/user" >/dev/null 2>&1; then
      systemctl --user enable "$unit"
      info "Your gateway answers at http://127.0.0.1:$port."
      exit 0
    fi
  fi
  sleep 1
done
systemctl --user stop "$unit"
fail "$unit did not start on your chosen ports. Check that both ports are free and see journalctl --user -u $unit"
