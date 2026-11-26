#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Ask for the per-machine gateway settings and write .env from .env.example.
#
#   scripts/configure_env.sh openshell|docker|host [WORK_DIR]
#
# WORK_DIR, when given, is the gateway's working folder without asking (onboarding passes the data
# folder of a GPU worker on this machine).
#
# Defaults come from the current .env when there is one, otherwise from .env.example. The new
# .env keeps the template's order and comments, and lines the template does not have are dropped.
# The model token limits are template lines like the others: the current values are kept, else the
# template's are written. An existing .env is first copied to .env.backup-<timestamp>.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

declare -A TEMPLATE=() CURRENT=() ANSWERS=()

usage() {
  info "Usage: $0 openshell|docker|host [WORK_DIR]"
}

# The value offered for KEY: the current .env's, else the template's.
default_for() {
  if [[ -v CURRENT[$1] ]]; then
    printf '%s' "${CURRENT[$1]}"
  else
    printf '%s' "${TEMPLATE[$1]:-}"
  fi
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
  local key=$1 question=$2 check=${3:-} description=${4:-} answer
  while true; do
    ask answer "$question" "$(default_for "$key")"
    if [ -z "$check" ] || "$check" "$answer"; then
      ANSWERS[$key]=$answer
      return 0
    fi
    warn "$answer is not $description"
  done
}

ask_model_settings() {
  local key
  ask_secret key "Model API key (KHAI_LLM_API_KEY)" "$(default_for KHAI_LLM_API_KEY)"
  ANSWERS[KHAI_LLM_API_KEY]=$key
  if [ -z "$key" ]; then
    warn "no API key; chat requests will fail until KHAI_LLM_API_KEY is set in .env"
  fi
  ask_setting KHAI_LLM_MODEL "Model name (KHAI_LLM_MODEL, empty disables chat)"
  ask_setting KHAI_LLM_BASE_URL "OpenAI-compatible endpoint (KHAI_LLM_BASE_URL)"
}

# Empty, or an http(s) URL; the gateway checks it exactly at startup.
is_endpoint_or_empty() {
  [ -z "$1" ] || [[ $1 =~ ^https?://[^[:space:]?#@/]+(/[^[:space:]?#]*)?$ ]]
}

is_nonempty() {
  [ -n "$1" ]
}

no_vlm_endpoint() {
  ANSWERS[KHAI_VLM_BASE_URL]=
  ANSWERS[KHAI_VLM_MODEL]=
  ANSWERS[KHAI_VLM_API_KEY]=
  ANSWERS[KHAI_VLM_ALLOW_HTTP]=false
}

# The gap analysis' own VLM endpoint, optional (README, Gap analysis VLM): an OpenAI-compatible
# endpoint that answers the Responses API with images, its model and its key, which may be empty for
# an endpoint that needs none. Empty (or none, which clears the current one): the gap analysis asks
# the chat model's endpoint. In the chat a plan can ask either; the key goes with the endpoint. Plain
# http:// needs a yes, which sets KHAI_VLM_ALLOW_HTTP.
ask_vlm_settings() {
  local key url current default question plain=n needs_key=y
  if [ -z "${ANSWERS[KHAI_LLM_MODEL]}" ]; then
    no_vlm_endpoint  # without chat no plan is made, so the gap analysis has no endpoint to choose
    return 0
  fi
  current=$(default_for KHAI_VLM_BASE_URL)
  default=$current
  while true; do
    question="Gap analysis VLM endpoint, optional (KHAI_VLM_BASE_URL, empty: the chat model's endpoint)"
    [ -z "$default" ] || question="Gap analysis VLM endpoint (KHAI_VLM_BASE_URL, none: the chat model's endpoint)"
    ask url "$question" "$default"
    [ "$url" != none ] || url=
    if ! is_endpoint_or_empty "$url"; then
      warn "$url is not an http(s):// URL without query or credentials"
      continue
    fi
    [[ $url == http://* ]] || break
    # Plain HTTP once allowed for this same endpoint stays allowed by default.
    plain=n
    [ "$url" != "$current" ] || [ "$(default_for KHAI_VLM_ALLOW_HTTP)" != true ] || plain=y
    confirm "$url is plain HTTP: send the gap analysis' images and key to it unencrypted?" "$plain" && break
    default=
  done
  if [ -z "$url" ]; then
    no_vlm_endpoint
    info "The gap analysis asks the chat model's endpoint (KHAI_LLM_BASE_URL)."
    return 0
  fi
  ANSWERS[KHAI_VLM_BASE_URL]=$url
  if [[ $url == http://* ]]; then
    ANSWERS[KHAI_VLM_ALLOW_HTTP]=true
  else
    ANSWERS[KHAI_VLM_ALLOW_HTTP]=false
  fi
  ask_setting KHAI_VLM_MODEL "VLM model name at that endpoint (KHAI_VLM_MODEL)" is_nonempty "a model name"
  # An endpoint that needed no key before still needs none by default.
  [ "$url" != "$current" ] || [ -n "$(default_for KHAI_VLM_API_KEY)" ] || needs_key=n
  if confirm "Does that endpoint need an API key?" "$needs_key"; then
    ask_secret key "VLM API key (KHAI_VLM_API_KEY)" "$(default_for KHAI_VLM_API_KEY)"
    ANSWERS[KHAI_VLM_API_KEY]=$key
    if [ -z "$key" ]; then
      warn "no KHAI_VLM_API_KEY; the gap analysis asks $url without a key until it is set in .env"
    fi
  else
    ANSWERS[KHAI_VLM_API_KEY]=
    info "No VLM key: the gap analysis asks $url without one."
  fi
}

# The model sources' keys, both optional (README, Model sources): a plan that downloads a teacher from a
# source that needs a missing key fails with source_key_missing when its gear stage starts.
ask_model_source_keys() {
  local key
  ask_secret key "NGC API key for ngc:// models, optional (NGC_API_KEY)" "$(default_for NGC_API_KEY)"
  ANSWERS[NGC_API_KEY]=$key
  if [ -z "$key" ]; then
    warn "no NGC_API_KEY; a plan that downloads a model from NGC (the PAS teacher's checkpoint) fails" \
      "with source_key_missing until it is set in .env"
  fi
  ask_secret key "Hugging Face token for gated or private hf:// models, optional (HF_TOKEN)" \
    "$(default_for HF_TOKEN)"
  ANSWERS[HF_TOKEN]=$key
  if [ -z "$key" ]; then
    info "No HF_TOKEN: public Hugging Face models download without one; a gated or private one fails" \
      "with source_key_missing."
  fi
}

ask_network_settings() {
  ask_setting KHAI_GATEWAY_PORT "Gateway port on 127.0.0.1 (KHAI_GATEWAY_PORT)" is_port "a port number"
  ask_setting KHAI_WORKER_LISTENER_ADDRESS \
    "Worker listener address, 0.0.0.0 for local and remote workers (KHAI_WORKER_LISTENER_ADDRESS)" \
    is_ip_address "an IP address"
  ask_setting KHAI_WORKER_LISTENER_PORT "Worker listener port (KHAI_WORKER_LISTENER_PORT)" \
    is_port "a port number"
  if [ "${ANSWERS[KHAI_GATEWAY_PORT]}" = "${ANSWERS[KHAI_WORKER_LISTENER_PORT]}" ]; then
    fail "the gateway and the worker listener need different ports"
  fi
}

# The gateway's working folder (KHAI_WORK_DIR), shared with the sandbox or container and a worker of
# this machine; the current value, else $HOME/.khai/working_directory, is the default.
ask_work_dir() {
  local answer problem default
  default=$(default_for KHAI_WORK_DIR)
  [ -n "$default" ] || default=$(default_work_dir)
  while true; do
    ask answer "Gateway working folder on this machine, shared with the gateway and a local worker (KHAI_WORK_DIR)" "$default"
    [ "$answer" = / ] || answer=${answer%/}
    problem=$(work_dir_problem "$answer")
    if [ -z "$problem" ]; then
      ANSWERS[KHAI_WORK_DIR]=$answer
      return 0
    fi
    warn "$answer is $problem"
  done
}

ask_sandbox_settings() {
  ask_setting KHAI_SANDBOX_NAME "OpenShell sandbox name (KHAI_SANDBOX_NAME)"
  ask_setting KHAI_SANDBOX_POLICY_FILE "OpenShell policy file (KHAI_SANDBOX_POLICY_FILE)"
  local policy
  policy=$(repository_path "${ANSWERS[KHAI_SANDBOX_POLICY_FILE]}")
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
  if [[ -v ANSWERS[$key] ]]; then
    value=${ANSWERS[$key]}
  else
    value=$(default_for "$key")
  fi
  printf '%s=%s\n' "$key" "$(format_value "$value")"
}

backup_current_env() {
  local backup
  [ -f "$ENV_FILE" ] || return 0
  backup="$ENV_FILE.backup-$(date +%Y%m%d-%H%M%S)"
  cp -p "$ENV_FILE" "$backup"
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
  read_env_file "$ENV_TEMPLATE" TEMPLATE
  if [ -f "$ENV_FILE" ]; then
    read_env_file "$ENV_FILE" CURRENT
    info "Defaults come from your current $ENV_FILE."
  fi
  ANSWERS[KHAI_DEPLOY_MODE]=$1

  ask_model_settings
  ask_vlm_settings
  ask_model_source_keys
  ask_network_settings
  if [ $# -eq 2 ]; then
    check_work_dir "$2"
    ANSWERS[KHAI_WORK_DIR]=$2
    info "Gateway working folder (KHAI_WORK_DIR): $2, the data folder of the GPU worker on this machine."
  else
    ask_work_dir
  fi
  if [ "$1" = openshell ]; then
    ask_sandbox_settings
  fi
  write_env
  info "Model token limits: $(default_for KHAI_LLM_MAX_CONTEXT_TOKENS) context and" \
    "$(default_for KHAI_LLM_MAX_OUTPUT_TOKENS) output tokens; the gateway lowers them to what the" \
    "endpoint reports (README, Model token limits)."
}

main "$@"
