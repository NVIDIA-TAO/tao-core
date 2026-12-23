#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Ask for the per-machine gateway settings and write public model settings to .env from .env.example.
#
#   scripts/configure_env.sh openshell|docker|host [WORK_DIR]
#
# WORK_DIR, when given, is the gateway's working folder without asking (onboarding passes the data
# folder of a GPU worker on this machine).
#
# Defaults come from the current workspace, then .env, then .env.example. The plan supervisor and
# gear profile (KHAI_DEFT_*) is not asked: it gets the harness endpoint, model and key. Nor are the
# model sources' keys (NGC_API_KEY, HF_TOKEN): /ngc_api and /hugging_face set them in the KHAI CLI.
# The new .env keeps the template's order and comments, and lines the template does not have are dropped.
# The model token limits are template lines like the others: the current values are kept, else the
# template's are written. An existing .env is first copied to .env.backup-<timestamp>.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

usage() {
  info "Usage: $0 openshell|docker|host [WORK_DIR]"
}

# The value offered for KEY: the current setting, else the template's.
default_for() {
  if env_has CURRENT_ "$1"; then
    env_of CURRENT_ "$1"
  else
    env_of TEMPLATE_ "$1"
  fi
}

# Only public values and credential presence flags cross from config.yaml into the launcher.
load_workspace_defaults() {
  local config=$1/config.yaml fields field key value previous credential
  local harness_key
  harness_key=$(env_of CURRENT_ KHAI_LLM_API_KEY_ENV)
  harness_key=${harness_key:-KHAI_LLM_API_KEY}
  [ -f "$config" ] || return 0
  fields=$(workspace_settings userconfig <"$config") || fail "cannot read onboarding settings from $config"
  while IFS= read -r field; do
    key=${field%%=*}
    value=${field#*=}
    case "$key" in
      KHAI_LLM_API_KEY|NGC_API_KEY|HF_TOKEN)
        env_put WORKSPACE_ "$key" "$value"
        credential=$key
        if [ "$key" = KHAI_LLM_API_KEY ]; then credential=$harness_key; fi
        unset "CURRENT_$credential"
        ;;
      KHAI_LLM_BASE_URL)
        # A bootstrap key for an old endpoint must never be offered for the new one.
        previous=$(env_of CURRENT_ "$key")
        if [ "${previous%/}" != "${value%/}" ]; then unset "CURRENT_$harness_key"; fi
        env_put CURRENT_ "$key" "$value"
        ;;
      KHAI_LLM_MODEL) env_put CURRENT_ "$key" "$value" ;;
    esac
  done <<<"$fields"
}

is_port() {
  [[ $1 =~ ^[0-9]+$ ]] && ((10#$1 >= 1 && 10#$1 <= 65535))
}

# An IPv4 address or anything with a colon (IPv6); the gateway validates it exactly at startup.
is_ip_address() {
  [[ $1 =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ || $1 == *:* ]]
}

# ask_setting KEY QUESTION [CHECK DESCRIPTION]: ask until CHECK accepts the answer.
ask_setting() {
  local key=$1 question=$2 check=${3:-} description=${4:-} answer default
  default=$(default_for "$key")
  if [ -n "$check" ] && ! "$check" "$default"; then default=$(env_of TEMPLATE_ "$key"); fi
  while true; do
    ask answer "$question" "$default" "$(env_of CURRENT_ "$key")"
    if [ -z "$check" ] || "$check" "$answer"; then
      env_put ANSWERS_ "$key" "$answer"
      return 0
    fi
    warn "Enter $description"
  done
}

ask_model_settings() {
  ask_setting KHAI_LLM_BASE_URL "Harness OpenAI-compatible endpoint" is_endpoint "an http(s) URL without credentials, query or fragment"
  ask_setting KHAI_LLM_MODEL "Harness model (Intake and CV agent)" is_nonempty "a model name"

  local key= keep= harness_key previous given
  harness_key=$(default_for KHAI_LLM_API_KEY_ENV)
  harness_key=${harness_key:-KHAI_LLM_API_KEY}
  [[ $harness_key =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || fail "invalid harness credential variable"
  if env_has TEMPLATE_ "$harness_key" || [ "$harness_key" = KHAI_DEFT_API_KEY ] || [ "$harness_key" = KHAI_VLM_API_KEY ]; then
    fail "use a separate environment variable for the harness API key"
  fi
  previous=$(env_of CURRENT_ KHAI_LLM_BASE_URL)
  given=$(env_of ANSWERS_ KHAI_LLM_BASE_URL)
  if [ "${given%/}" = "${previous%/}" ]; then
    keep=keep
    key=$(default_for "$harness_key")
  fi
  ask_secret key "Harness LLM API key" "$key" "$keep"
  env_put ANSWERS_ "$harness_key" "$key"
  env_put ANSWERS_ KHAI_LLM_API_KEY_ENV "$harness_key"
  use_harness_for_deft
  info "The plan supervisor, gear agents and Astra use this model too."
  info "You can change either inference profile any time using /model in the KHAI CLI."
}

# The gateway performs full URL validation at startup.
is_endpoint() {
  [[ $1 =~ ^https?://[^[:space:]?#@/]+(/[^[:space:]?#]*)?$ ]]
}

is_nonempty() {
  [[ $1 == *[![:space:]]* ]]
}

# The plan supervisor, gears and Astra (the DEFT profile) start on the harness endpoint, model and
# key; /model (deft vlm) gives them their own later.
use_harness_for_deft() {
  env_put ANSWERS_ KHAI_DEFT_BASE_URL "$(env_of ANSWERS_ KHAI_LLM_BASE_URL)"
  env_put ANSWERS_ KHAI_DEFT_MODEL "$(env_of ANSWERS_ KHAI_LLM_MODEL)"
  env_put ANSWERS_ KHAI_DEFT_API_KEY "$(env_of ANSWERS_ "$(env_of ANSWERS_ KHAI_LLM_API_KEY_ENV)")"
}

# The model sources' keys, both optional (README, Model sources), are not asked: /ngc_api and
# /hugging_face set them in the KHAI CLI. A key the launcher already has (a legacy .env value, or one an
# earlier onboarding staged that the gateway has not saved yet) is staged again, since the new .env and
# its backup never hold one; a key in the workspace's config.yaml stays there. A download from a source
# that needs a missing key fails with source_key_missing.
keep_model_source_keys() {
  local name value
  for name in NGC_API_KEY HF_TOKEN; do
    value=$(default_for "$name")
    if [ -n "$value" ]; then env_put ANSWERS_ "$name" "$value"; fi
  done
  if [ -z "$(env_of ANSWERS_ NGC_API_KEY)" ] && [ "$(env_of WORKSPACE_ NGC_API_KEY)" != True ]; then
    info "No NGC API key yet: the GPU smoke test and other ngc:// model downloads need one; set it with" \
      "/ngc_api in the KHAI CLI."
  fi
}

# The gateway's working folder (KHAI_WORK_DIR), shared with the sandbox or container and a worker of
# this machine; the current value, else $HOME/.khai/working_directory, is the default.
ask_work_dir() {
  local answer problem default
  default=$(default_for KHAI_WORK_DIR)
  [ -n "$default" ] || default=$(default_work_dir)
  while true; do
    ask answer "Gateway working folder on this machine, shared with the gateway and a local worker (KHAI_WORK_DIR)" "$default" "$(env_of CURRENT_ KHAI_WORK_DIR)"
    [ "$answer" = / ] || answer=${answer%/}
    problem=$(work_dir_problem "$answer")
    if [ -z "$problem" ]; then
      env_put ANSWERS_ KHAI_WORK_DIR "$answer"
      return 0
    fi
    warn "$answer is $problem"
  done
}

ask_sandbox_settings() {
  ask_setting KHAI_SANDBOX_NAME "OpenShell sandbox name (KHAI_SANDBOX_NAME)"
  ask_setting KHAI_SANDBOX_POLICY_FILE "OpenShell policy file (KHAI_SANDBOX_POLICY_FILE)"
  local policy
  policy=$(repository_path "$(env_of ANSWERS_ KHAI_SANDBOX_POLICY_FILE)")
  [ -f "$policy" ] || fail "policy file $policy not found"
}

# The python-style .env parser cuts an unquoted value at " #", so such a value is quoted.
format_value() {
  if [[ $1 == *" #"* ]]; then
    printf '"%s"' "$1"
  else
    printf '%s' "$1"
  fi
}

# The template line for KEY=..., with the answer or the current value in place of its default.
filled_line() {
  local key=${1%%=*} value
  if [[ $key == HF_TOKEN || $key == NGC_API_KEY ]]; then
    value=
  elif env_has ANSWERS_ "$key"; then
    value=$(env_of ANSWERS_ "$key")
  else
    value=$(default_for "$key")
  fi
  printf '%s=%s\n' "$key" "$(format_value "$value")"
}

backup_current_env() {
  local backup
  [ -f "$ENV_FILE" ] || return 0
  backup="$ENV_FILE.backup-$(date +%Y%m%d-%H%M%S)"
  local line name harness_key
  harness_key=$(env_of CURRENT_ KHAI_LLM_API_KEY_ENV)
  harness_key=${harness_key:-KHAI_LLM_API_KEY}
  (umask 077
   while IFS= read -r line || [ -n "$line" ]; do
     name=
     if [[ $line =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)[[:space:]]*= ]]; then
       name=${BASH_REMATCH[2]}
     fi
     if is_model_key "$name" "$harness_key"; then
       printf '%s=\n' "$name"
     else
       printf '%s\n' "$line"
     fi
   done <"$ENV_FILE" >"$backup")
  info "Saved the previous settings to $backup"
}

# Write the new .env through a private temporary file, so a failure never leaves half of it.
write_env() {
  local line staged="$ENV_FILE.new"
  (umask 077 && : >"$staged")
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in
      '' | '#'*) printf '%s\n' "$line" >>"$staged" ;;
      *) filled_line "$line" >>"$staged" ;;
    esac
  done <"$ENV_TEMPLATE"
  backup_current_env
  mv "$staged" "$ENV_FILE"
  info "Wrote $ENV_FILE"
}

main() {
  if [ $# -lt 1 ] || [ $# -gt 2 ] || [[ $1 != openshell && $1 != docker && $1 != host ]]; then
    usage >&2
    exit 2
  fi
  [ -f "$ENV_TEMPLATE" ] || fail "$ENV_TEMPLATE not found"
  read_env_file "$ENV_TEMPLATE" TEMPLATE_
  if [ -f "$ENV_FILE" ]; then
    read_env_file "$ENV_FILE" CURRENT_
    info "Defaults come from your current $ENV_FILE."
  fi
  local keys name
  keys=$(env_of CURRENT_ KHAI_MODEL_CREDENTIALS_FILE)
  if [ -n "$keys" ] && [ -r "$keys" ]; then
    local harness_key
    harness_key=$(env_of CURRENT_ KHAI_LLM_API_KEY_ENV)
    read_env_file "$keys" INJECTED_
    for name in $(env_keys INJECTED_); do
      if is_model_key "$name" "${harness_key:-KHAI_LLM_API_KEY}"; then env_put CURRENT_ "$name" "$(env_of INJECTED_ "$name")"; fi
    done
  fi
  env_put ANSWERS_ KHAI_DEPLOY_MODE "$1"
  local work_dir_default
  work_dir_default=${2:-$(env_of CURRENT_ KHAI_WORK_DIR)}
  load_workspace_defaults "${work_dir_default:-$(default_work_dir)}"

  ask_model_settings
  keep_model_source_keys
  if [ $# -eq 2 ]; then
    check_work_dir "$2"
    env_put ANSWERS_ KHAI_WORK_DIR "$2"
    info "Gateway working folder (KHAI_WORK_DIR): $2, the data folder of the GPU worker on this machine."
  else
    ask_work_dir
  fi
  if [ "$1" = openshell ]; then
    ask_sandbox_settings
  fi
  env_put ANSWERS_ KHAI_MODEL_CREDENTIALS_FILE ""
  stage_model_credentials ANSWERS_
  if [ -f "$(env_of ANSWERS_ KHAI_WORK_DIR)/config.yaml" ]; then
    info "Existing config.yaml settings take precedence. Use /model, /hugging_face, /ngc_api and /system in the CLI to update them."
  fi
  write_env
}

main "$@"
