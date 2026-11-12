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

# ask NAME QUESTION DEFAULT: store the answer, or DEFAULT for an empty answer, in variable NAME.
ask() {
  local _prompt_reply
  read -r -p "$2 [$3]: " _prompt_reply || fail "no answer for: $2"
  printf -v "$1" '%s' "${_prompt_reply:-$3}"
}

# ask_secret NAME QUESTION CURRENT: like ask, without echoing; an empty answer keeps CURRENT.
ask_secret() {
  local _prompt_reply _prompt_hint=""
  if [ -n "$3" ]; then
    _prompt_hint=" (Enter keeps the current value)"
  fi
  read -r -s -p "$2$_prompt_hint: " _prompt_reply || fail "no answer for: $2"
  printf '\n' >&2
  printf -v "$1" '%s' "${_prompt_reply:-$3}"
}

# confirm QUESTION DEFAULT: succeed for yes. DEFAULT is y or n.
confirm() {
  local _prompt_reply _prompt_choices="[y/N]"
  if [ "$2" = y ]; then
    _prompt_choices="[Y/n]"
  fi
  read -r -p "$1 $_prompt_choices " _prompt_reply || fail "no answer for: $1"
  case "${_prompt_reply:-$2}" in
    [Yy] | [Yy][Ee][Ss]) return 0 ;;
    *) return 1 ;;
  esac
}

# --- .env -------------------------------------------------------------------------------------

# Remove one pair of matching surrounding quotes, as the gateway's own .env parser does.
strip_quotes() {
  local value=$1
  case "$value" in
    \"*\") value=${value#\"}; value=${value%\"} ;;
    \'*\') value=${value#\'}; value=${value%\'} ;;
  esac
  printf '%s' "$value"
}

# read_env_file FILE ARRAY: load the KEY=VALUE lines of FILE into the associative ARRAY.
# Blank lines and comments are skipped.
read_env_file() {
  local file=$1 line key
  local -n settings=$2
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in
      '' | '#'*) continue ;;
    esac
    line=${line#export }
    key=${line%%=*}
    settings[$key]=$(strip_quotes "${line#*=}")
  done <"$file"
}

# Load .env into the global associative array SETTINGS.
load_settings() {
  [ -f "$ENV_FILE" ] || fail "$ENV_FILE not found; run ./onboarding.sh first"
  declare -gA SETTINGS=()
  read_env_file "$ENV_FILE" SETTINGS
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

is_deploy_setting() {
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
    if ! is_deploy_setting "$key"; then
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
    if ! is_deploy_setting "$key"; then
      printf '%s=%s\n' "$key" "${SETTINGS[$key]}" >>"$1"
    fi
  done
}

# --- gateway ----------------------------------------------------------------------------------

image_exists() {
  docker image inspect "$IMAGE_TAG" >/dev/null 2>&1
}

require_image() {
  image_exists || fail "image $IMAGE_TAG not found; build it with scripts/build_image.sh"
}

# wait_for_gateway PORT: wait until the gateway answers on loopback, for up to a minute.
wait_for_gateway() {
  local url="http://127.0.0.1:$1/v1/user"
  if ! command -v curl >/dev/null 2>&1; then
    warn "curl is not installed; not waiting for the gateway at $url"
    return 0
  fi
  for _ in {1..60}; do
    if curl -fsS --max-time 2 "$url" >/dev/null 2>&1; then
      info "The gateway answers at http://127.0.0.1:$1"
      return 0
    fi
    sleep 1
  done
  fail "the gateway did not answer at $url within a minute; check its output"
}
