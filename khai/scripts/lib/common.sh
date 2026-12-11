# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Shared helpers for onboarding.sh and the scripts in scripts/. Source it from bash; it only
# defines paths and functions.

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SCRIPTS_DIR="$ROOT_DIR/scripts"
ENV_FILE="$ROOT_DIR/.env"
ENV_TEMPLATE="$ROOT_DIR/.env.example"
IMAGE_TAG="khai-gateway:v1.0"

# Settings in .env that configure these scripts rather than the gateway. They are not passed
# into the container or the sandbox.
DEPLOY_SETTING_PREFIXES=(KHAI_DEPLOY_ KHAI_SANDBOX_ KHAI_CONTAINER_)

# --- messages ---------------------------------------------------------------------------------

info() {
  printf '%s\n' "$*"
}

step() {
  printf '\n==> %s\n' "$*"
}

warn() {
  printf 'warning: %s\n' "$*" >&2
}

fail() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

require_command() {
  command -v "$1" >/dev/null 2>&1 || fail "'$1' is required but not installed"
}

# --- prompts ----------------------------------------------------------------------------------
# Each prompt reads one line from standard input; running out of input is an error, so a
# script fed from a file or pipe stops instead of looping.

# The prompt helpers store answers with `printf -v NAME`, so their own locals carry a prefix that
# no caller uses; a local with the caller's name would receive the answer instead.

# ask NAME QUESTION DEFAULT [CURRENT]: mark a saved value when Enter will keep it.
ask() {
  local _prompt_reply _prompt_hint=
  if [ -n "${4:-}" ] && [ "$4" = "$3" ]; then _prompt_hint=" (skip to keep the current value)"; fi
  read -r -p "$2 [$3]$_prompt_hint: " _prompt_reply || fail "no answer for: $2"
  printf -v "$1" '%s' "${_prompt_reply:-$3}"
}

# ask_secret NAME QUESTION CURRENT [KEEP]: never print the credential, including in the hint.
ask_secret() {
  local _prompt_reply _prompt_hint=""
  if [ "${4:-}" = keep ]; then
    _prompt_hint=" (skip to keep the current value)"
  fi
  read -r -s -p "$2$_prompt_hint: " _prompt_reply || fail "no answer for: $2"
  printf '\n' >&2
  printf -v "$1" '%s' "${_prompt_reply:-$3}"
}

# confirm QUESTION DEFAULT [KEEP]: succeed for yes. DEFAULT is y or n.
confirm() {
  local _prompt_reply _prompt_choices="[y/N]"
  if [ "$2" = y ]; then
    _prompt_choices="[Y/n]"
  fi
  if [ "${3:-}" = keep ]; then
    _prompt_choices="[$2] (skip to keep the current value):"
  fi
  read -r -p "$1 $_prompt_choices " _prompt_reply || fail "no answer for: $1"
  case "${_prompt_reply:-$2}" in
    [Yy] | [Yy][Ee][Ss]) return 0 ;;
    *) return 1 ;;
  esac
}

# --- .env -------------------------------------------------------------------------------------

# Remove one pair of matching surrounding quotes.
strip_quotes() {
  local value=$1
  case "$value" in
    \"*\") value=${value#\"}; value=${value%\"} ;;
    \'*\') value=${value#\'}; value=${value%\'} ;;
  esac
  printf '%s' "$value"
}

# env_value VALUE: the value of a KEY=VALUE line as the gateway's own .env parser reads it
# (apps/config/dotenv.py): trimmed, then without one pair of matching surrounding quotes or, when
# not quoted, without a trailing comment (from the first " #"). The scripts pass these values to the
# gateway, so `KEY=value   # comment` must mean value here too.
env_value() {
  local value=$1
  value=${value#"${value%%[![:space:]]*}"}
  value=${value%"${value##*[![:space:]]}"}
  case "$value" in
    \"*\" | \'*\') strip_quotes "$value" ;;
    *" #"*)
      value=${value%%" #"*}
      printf '%s' "${value%"${value##*[![:space:]]}"}"
      ;;
    *) printf '%s' "$value" ;;
  esac
}

# read_env_file FILE ARRAY: load the KEY=VALUE lines of FILE into the associative ARRAY.
# Blank lines and comments are skipped.
read_env_file() {
  local file=$1 line key
  local -n settings=$2
  while IFS= read -r line || [ -n "$line" ]; do
    line=${line#"${line%%[![:space:]]*}"}
    case "$line" in
      '' | '#'*) continue ;;
    esac
    if [[ $line =~ ^(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)[[:space:]]*= ]]; then
      key=${BASH_REMATCH[2]}
      settings[$key]=$(env_value "${line#*=}")
    else
      fail "invalid setting in $file"
    fi
  done <"$file"
}

# Inference keys are passed by reference. The generated file lives in Linux shared memory.
is_model_key() {
  [[ $1 == HF_TOKEN || $1 == NGC_API_KEY || $1 == KHAI_LLM_API_KEY || $1 == KHAI_DEFT_API_KEY || $1 == KHAI_VLM_API_KEY || $1 == "$2" ]]
}

stage_model_credentials() {
  local -n profile=$1
  local harness_key=${profile[KHAI_LLM_API_KEY_ENV]:-KHAI_LLM_API_KEY} key dir
  [[ $harness_key =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || fail "invalid harness credential variable"
  if [ "$harness_key" != KHAI_LLM_API_KEY ]; then unset 'profile[KHAI_LLM_API_KEY]'; fi
  local names=("$harness_key" KHAI_DEFT_API_KEY KHAI_VLM_API_KEY HF_TOKEN NGC_API_KEY)
  if [ "${2:-}" = gateway ]; then
    local changed=false existing=${profile[KHAI_MODEL_CREDENTIALS_FILE]:-}
    for key in "${names[@]}"; do
      if [[ -v $key ]]; then
        profile[$key]=${!key}
        changed=true
      elif [ -n "${profile[$key]:-}" ]; then
        changed=true
      fi
    done
    [ "$changed" = true ] || return 0
    if [ -n "$existing" ]; then
      [ -r "$existing" ] || fail "inference credentials unavailable; supply them again before starting"
      local -A saved_keys=()
      read_env_file "$existing" saved_keys
      for key in "${names[@]}"; do
        if [[ ! -v profile[$key] && -v saved_keys[$key] ]]; then profile[$key]=${saved_keys[$key]}; fi
      done
    fi
    profile[KHAI_MODEL_CREDENTIALS_FILE]=
  fi
  local has_key=false
  for key in "${names[@]}"; do
    if [[ ${profile[$key]:-} == *[[:cntrl:]]* ]]; then fail "invalid control character in inference credential"; fi
    if [ -n "${profile[$key]:-}" ]; then has_key=true; fi
  done
  [ "$has_key" = true ] || return 0
  local temp_root=${TMPDIR:-/tmp}
  if [ -d /dev/shm ] && [ -w /dev/shm ]; then temp_root=/dev/shm; fi
  dir=$(mktemp -d "$temp_root/khai-model-keys.XXXXXXXX")
  (
    umask 077
    for key in "${names[@]}"; do
      [ -z "${profile[$key]:-}" ] || printf '%s="%s"\n' "$key" "${profile[$key]}"
    done >"$dir/credentials"
  )
  profile[KHAI_MODEL_CREDENTIALS_FILE]=$dir/credentials
  for key in "${names[@]}"; do unset 'profile[$key]'; done
}

# The container keeps its workspace mount across reboots. An ephemeral credential-file
# mount would prevent even a migrated gateway from starting after the host clears /dev/shm.
prepare_gateway_credentials() {
  stage_model_credentials SETTINGS gateway
  local source=${SETTINGS[KHAI_MODEL_CREDENTIALS_FILE]:-} work=${SETTINGS[KHAI_WORK_DIR]:-} staged
  if [ -z "$source" ] || [ -z "$work" ]; then return; fi
  staged=$(mktemp "$work/.bootstrap-credentials.XXXXXXXX")
  if ! cat "$source" >"$staged"; then
    rm -f "$staged"
    fail "could not stage gateway credentials"
  fi
  if [[ $EUID = 0 && $GATEWAY_UID != 0 ]]; then chown "$GATEWAY_UID" "$staged"; fi
  mv -f "$staged" "$work/.gateway-bootstrap.env"
  SETTINGS[KHAI_MODEL_CREDENTIALS_FILE]=$work/.gateway-bootstrap.env
}

# Read launcher ports or onboarding defaults from the same YAML as the gateway.
# The installed CLI and gateway image both include PyYAML. Hosts with a system copy can use it too.
workspace_settings() {
  local script python
  script='
import ipaddress, sys, yaml
try:
    section = sys.argv[1]
    settings = yaml.safe_load(sys.stdin).get(section, {})
    if not isinstance(settings, dict) or any(type(v) not in (str, bool, int, float) for v in settings.values()):
        raise ValueError()
    if section == "userconfig":
        keys = ("KHAI_LLM_BASE_URL", "KHAI_LLM_MODEL", "KHAI_DEFT_BASE_URL", "KHAI_DEFT_MODEL")
        for key in ("KHAI_LLM_API_KEY", "KHAI_DEFT_API_KEY", "NGC_API_KEY", "HF_TOKEN"):
            if key in settings:
                present = settings[key] != ""
                print(f"{key}={present}")
    else:
        keys = ("KHAI_GATEWAY_PORT", "KHAI_WORKER_LISTENER_ADDRESS", "KHAI_WORKER_LISTENER_PORT")
    for key in keys:
        if key not in settings:
            continue
        value = str(settings[key])
        if value and not value.isprintable():
            raise ValueError()
        if key.endswith("_PORT") and (not value.isdecimal() or not 0 <= int(value) <= 65535):
            raise ValueError()
        if key == "KHAI_WORKER_LISTENER_ADDRESS":
            ipaddress.ip_address(value)
        print(f"{key}={value}")
except (AttributeError, ValueError, TypeError, yaml.YAMLError):
    sys.exit(1)'
  for python in "$ROOT_DIR/.venv/bin/python" python3; do
    if "$python" -c 'import yaml' </dev/null >/dev/null 2>&1; then
      "$python" -c "$script" "$1"
      return
    fi
  done
  docker run --rm -i --network none --entrypoint python "$IMAGE_TAG" -c "$script" "$1"
}

# Load .env into the global associative array SETTINGS.
load_settings() {
  [ -f "$ENV_FILE" ] || fail "$ENV_FILE not found; run ./onboarding.sh first"
  declare -gA SETTINGS=()
  read_env_file "$ENV_FILE" SETTINGS
  local config=${SETTINGS[KHAI_WORK_DIR]:-}/config.yaml
  if [ -f "$config" ]; then
    local network key value
    network=$(workspace_settings systemconfig <"$config") || fail "cannot read network settings from $config"
    while IFS='=' read -r key value; do
      case "$key" in
        KHAI_GATEWAY_PORT|KHAI_WORKER_LISTENER_ADDRESS|KHAI_WORKER_LISTENER_PORT) SETTINGS[$key]=$value ;;
      esac
    done <<<"$network"
  fi
  if [ -f "${SETTINGS[KHAI_WORK_DIR]:-}/config.yaml" ] && [ ! -r "${SETTINGS[KHAI_MODEL_CREDENTIALS_FILE]:-}" ]; then
    SETTINGS[KHAI_MODEL_CREDENTIALS_FILE]=
  fi
}

# setting KEY: print a required value from SETTINGS.
setting() {
  [ -n "${SETTINGS[$1]:-}" ] || fail "$1 is not set in $ENV_FILE; run ./onboarding.sh again"
  printf '%s' "${SETTINGS[$1]}"
}

# A relative path in .env is relative to this folder (khai/).
repository_path() {
  case "$1" in
    /*) printf '%s' "$1" ;;
    *) printf '%s' "$ROOT_DIR/$1" ;;
  esac
}

# --- knowledge pack ---------------------------------------------------------------------------
# The knowledge pack shipped in this checkout: the gateway installs its collections into its knowledge
# database when it starts. pack.env holds what onboarding needs from its pack.json (both written by
# scripts/build_knowledge_pack.py). The images bundle the pack's embedding model at
# IMAGE_KNOWLEDGE_MODEL_DIR (Dockerfile); a host gateway reads it from the working folder, where
# onboarding downloads it.
KNOWLEDGE_PACK_ENV="$ROOT_DIR/apps/knowledge_pack/pack.env"
IMAGE_KNOWLEDGE_MODEL_DIR=/opt/khai/models/granite-embedding-english-r2

# pack_value KEY: COLLECTIONS, TOOL_MIN_SIMILARITY, MODEL_ID or MODEL_REVISION of the shipped pack.
pack_value() {
  local -A pack=()
  read_env_file "$KNOWLEDGE_PACK_ENV" pack
  printf '%s' "${pack[$1]:-}"
}

# host_knowledge_model_dir WORK_DIR: where a host gateway keeps the pack's embedding model.
host_knowledge_model_dir() {
  local model
  model=$(pack_value MODEL_ID)
  printf '%s/knowledge/models/%s' "$1" "${model##*/}"
}

# --- working folder ---------------------------------------------------------------------------
# KHAI_WORK_DIR: the gateway's working folder on this machine. sandbox.sh and container.sh mount it
# read-write at the same path, and a worker on this machine shares it (it is that worker's
# KHAI_TARGET_ROOT/data, the only folder the worker lets its containers mount), so a
# path in it names the same files for the gateway, the worker and the GPU containers. The built-in
# khai-cv config's relative paths (site.json, the loop database, the gear folders) resolve against it.

# The uid of the gateway image's user (Dockerfile: useradd --uid SANDBOX_UID sandbox): build_image.sh
# builds the image with this account's uid, and the GPU containers run as it too (site.json
# container_user). This account, a worker of this machine, the gateway and the containers then write
# the working folder as one account, so each can change what the others wrote whatever its mode
# (khai writes some files 0600, SQLite its databases 0644). Root builds uid 1000: OpenShell does not
# run sandboxes as root.
GATEWAY_UID=$EUID
[ "$GATEWAY_UID" != 0 ] || GATEWAY_UID=1000
# The image label that records that uid (Dockerfile).
SANDBOX_UID_LABEL=com.nvidia.khai.sandbox-uid

default_work_dir() {
  printf '%s' "$HOME/.khai/working_directory"
}

# work_dir_problem PATH: why PATH cannot be the working folder; nothing when it can. The mount
# settings split on commas and colons, and the gateway must not get write access to this checkout.
work_dir_problem() {
  local checkout
  checkout=$(dirname "$ROOT_DIR")
  case "$1" in
    /*) ;;
    *) printf 'not an absolute path'; return 0 ;;
  esac
  case "$1" in
    *[\"\\,:]*) printf 'a path with a quote, backslash, comma or colon'; return 0 ;;
  esac
  case "$checkout/" in
    "${1%/}/"*) printf 'a folder holding this checkout (%s)' "$checkout" ;;
  esac
}

# check_work_dir PATH: fail unless PATH can be the working folder.
check_work_dir() {
  local problem
  problem=$(work_dir_problem "$1")
  [ -z "$problem" ] || fail "KHAI_WORK_DIR $1 is $problem"
}

# prepare_work_dir FOLDER: create the working folder, its stores (data/, models/), the gateway's
# log folder (logs/gateway/) and its knowledge base folder (knowledge/), owned by this account's group, group-writable and setgid, so this
# account, a local worker, the gateway and the GPU containers (GATEWAY_UID with that group) share
# them; write site.json when the folder has none.
prepare_work_dir() {
  local folder=$1 group child
  group=$(id -g)
  for child in "$folder" "$folder/data" "$folder/models" "$folder/logs" "$(gateway_log_dir "$folder")" \
    "$folder/knowledge"; do
    mkdir -p "$child" || fail "cannot create $child"
    if [ -O "$child" ]; then
      { chgrp "$group" "$child" && chmod u+rwx,g+rwxs "$child"; } \
        || fail "cannot give group $group write access to $child"
    elif [ ! -w "$child" ]; then
      fail "$child belongs to another account and this account cannot write it"
    fi
  done
  [ -e "$folder/site.json" ] || write_site_file "$folder/site.json" "$group"
}

# write_site_file FILE GROUP: the working folder's first site.json: the stores in data/ and models/
# and the GPU containers as GATEWAY_UID with GROUP. The models are khai's built-in model
# configurations, not the site's; the model sources' keys are the gateway's (.env: NGC_API_KEY,
# HF_TOKEN).
write_site_file() {
  cat >"$1" <<EOF || fail "cannot write $1"
{
  "stores": {
    "data": {"backend": "local", "root": "data"},
    "models": {"backend": "local", "root": "models"}
  },
  "data_gear": {"execution": {"container_user": "$GATEWAY_UID:$2"}}
}
EOF
  info "Wrote $1 (README, Working folder)."
}

# render_policy SOURCE DEST FOLDER GROUP: the OpenShell policy SOURCE with FOLDER added to
# filesystem_policy.read_write (unless listed there) and process.run_as_group set to GROUP, so the
# sandboxed gateway can write the working folder.
render_policy() {
  awk -v folder="$3" -v group="$4" '
    FNR == NR {
      entry = $0
      sub(/[ \t]+#.*$/, "", entry)
      sub(/[ \t]+$/, "", entry)
      if (entry == "    - " folder) listed = 1
      next
    }
    /^[^ #]/ { section = $1 }
    section == "process:" && /^  run_as_group:/ {
      print "  run_as_group: \"" group "\"   # the group of the working folder (KHAI_WORK_DIR)"
      grouped = 1
      next
    }
    { print }
    section == "filesystem_policy:" && /^  read_write:/ {
      writable = 1
      if (!listed) print "    - " folder "   # the working folder (KHAI_WORK_DIR), shared with this machine"
    }
    END { if (!writable || !grouped) exit 3 }
  ' "$1" "$1" >"$2" \
    || fail "$1 has no filesystem_policy.read_write list or process.run_as_group; add $3 and group $4 yourself"
}

is_deploy_setting() {
  [ "$1" != KHAI_DEPLOY_MODE ] || return 1
  local prefix
  for prefix in "${DEPLOY_SETTING_PREFIXES[@]}"; do
    if [[ $1 == "$prefix"* ]]; then
      return 0
    fi
  done
  return 1
}

# gateway_env_args ARRAY: append `--env KEY=VALUE` for every gateway setting in SETTINGS.
gateway_env_args() {
  local key
  local -n arguments=$1
  for key in "${!SETTINGS[@]}"; do
    if ! is_deploy_setting "$key" && ! is_model_key "$key" "${SETTINGS[KHAI_LLM_API_KEY_ENV]:-KHAI_LLM_API_KEY}"; then
      arguments+=(--env "$key=${SETTINGS[$key]}")
    fi
  done
}

# write_gateway_env_file FILE: write every gateway setting in SETTINGS as unquoted KEY=VALUE
# lines, readable only by this account, in the format `docker run --env-file` expects.
write_gateway_env_file() {
  local key
  (umask 077 && : >"$1")
  for key in "${!SETTINGS[@]}"; do
    if ! is_deploy_setting "$key" && ! is_model_key "$key" "${SETTINGS[KHAI_LLM_API_KEY_ENV]:-KHAI_LLM_API_KEY}"; then
      printf '%s=%s\n' "$key" "${SETTINGS[$key]}" >>"$1"
    fi
  done
}

# --- OpenShell --------------------------------------------------------------------------------

GATEWAY_CONNECT_SECONDS=30

# Restart this account's OpenShell gateway service and wait until the openshell CLI reaches it.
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

# --- gateway ----------------------------------------------------------------------------------

# image_uid: the uid the image runs the gateway as, from its label (Dockerfile, SANDBOX_UID); 1000
# for an image built before the uid followed the account. Fails when there is no image.
image_uid() {
  local uid
  uid=$(docker image inspect --format "{{ index .Config.Labels \"$SANDBOX_UID_LABEL\" }}" "$IMAGE_TAG" 2>/dev/null) \
    || return 1
  case "$uid" in
    '' | '<no value>') uid=1000 ;;
  esac
  printf '%s' "$uid"
}

# require_image: fail unless the image exists and runs the gateway as this account (GATEWAY_UID).
require_image() {
  local uid
  uid=$(image_uid) || fail "image $IMAGE_TAG not found; build it with scripts/build_image.sh"
  [ "$uid" = "$GATEWAY_UID" ] \
    || fail "image $IMAGE_TAG runs the gateway as uid $uid, not as this account (uid $GATEWAY_UID); rebuild it with scripts/build_image.sh"
}

# --- gateway logs -----------------------------------------------------------------------------
# With a working folder, the gateway's output goes to its console, as before, and to a log per
# start: KHAI_WORK_DIR/logs/gateway/<start time, UTC>.log, for example 20261118T081417Z.log. The
# logs are kept until you delete them.

# gateway_log_dir WORK_DIR: the folder of the gateway's logs.
gateway_log_dir() {
  printf '%s/logs/gateway' "$1"
}

# utc_now: the current time in the format of the log names (a bash builtin, no `date`).
utc_now() {
  TZ=UTC0 printf '%(%Y%m%dT%H%M%SZ)T' -1
}

# gateway_script: the script that starts the gateway in the image, run as
# `bash -c "$(gateway_script)" khai-gateway LOG_DIR`. The gateway's output goes to the console and
# to a new log in LOG_DIR named by the start time; TERM and INT are passed on to the gateway, the log
# gets up to 5 seconds to take the last lines, and the script exits with the gateway's status, so
# stopping the gateway and its exit code work as without it. One line, so the command stays one
# line wherever OpenShell or Docker lists it.
gateway_script() {
  local steps=(
    'mkdir -p "$1" 2>/dev/null'
    'exec > >(tee -a "$1/$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1'
    'log_writer=$!'
    'trap "kill -TERM \$gateway 2>/dev/null" TERM INT'
    'uv run --no-sync khai gateway serve & gateway=$!'
    'wait "$gateway"'
    'status=$?'
    'while kill -0 "$gateway" 2>/dev/null; do wait "$gateway"; status=$?; done'
    'exec >&- 2>&-'
    'for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$log_writer" 2>/dev/null || break; sleep 0.5; done'
    'exit "$status"'
  )
  printf '%s; ' "${steps[@]}"
}

# newest_gateway_log LOG_DIR [SINCE]: the newest log in LOG_DIR, when it started at SINCE (utc_now)
# or later; nothing when there is none.
newest_gateway_log() {
  local logs name
  [ -n "$1" ] || return 0
  logs=("$1"/[0-9]*Z.log)
  [ -e "${logs[-1]}" ] || return 0
  name=${logs[-1]##*/}
  [[ ${name%.log} < ${2:-} ]] || printf '%s' "${logs[-1]}"
}

# show_gateway_log LOG: the last lines of the gateway's log LOG and where the whole log is.
show_gateway_log() {
  local line
  info "The gateway's last output ($1):"
  while IFS= read -r line || [ -n "$line" ]; do
    info "  $line"
  done < <(tail -n 20 "$1")
  info "Full log: $1"
}

# wait_for_gateway PORT EXITED REPORT: wait until the gateway answers on loopback, for up to a
# minute. EXITED and REPORT name functions of the calling script: EXITED succeeds once the gateway
# has exited, which ends the wait; REPORT prints why it does not answer (its state and last output),
# which goes to standard error before the script fails.
wait_for_gateway() {
  local url="http://127.0.0.1:$1/v1/user" exited=$2 report=$3
  if ! command -v curl >/dev/null 2>&1; then
    warn "curl is not installed; not waiting for the gateway at $url"
    return 0
  fi
  for _ in {1..60}; do
    if curl -fsS --max-time 2 "$url" >/dev/null 2>&1; then
      info "The gateway answers at http://127.0.0.1:$1"
      return 0
    fi
    if "$exited"; then
      "$report" >&2
      fail "the gateway exited before it answered at $url; its state and last output are above"
    fi
    sleep 1
  done
  "$report" >&2
  fail "the gateway did not answer at $url within a minute; its state and last output are above"
}
