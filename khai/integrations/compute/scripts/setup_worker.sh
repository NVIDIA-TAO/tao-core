# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Target provisioning, run by a person on the worker machine from a checkout
# they cloned themselves:
#
#   git clone <tao-khai url>
#   cd tao-khai
#   export KHAI_TARGET_ROOT=$HOME/khai-worker
#   export KHAI_HOST=<gateway address> KHAI_HOST_PORT=2333
#   bash khai/integrations/compute/scripts/setup_worker.sh
#
# The worker starts every image that the gateway names, and the gateway accepts every worker that reaches its
# port. So connect the two only over a network that you trust.
#
# When the gateway's channel is encrypted:
#
#   export KHAI_HOST_TLS=true
#   export KHAI_HOST_CA_FILE=<the gateway's certificate, or the one that signed it (PEM)>
#   export KHAI_HOST_CERTIFICATE_NAME=<name>      # only when it does not hold the address KHAI_HOST
#
# For an OpenShell CPU worker, also set KHAI_WORKER_RUNTIME=openshell,
# KHAI_WORKER_IMAGE to the approved digest, and KHAI_WORKER_TRANSPORT=ws on a
# trusted network only. This transport has no encryption or peer authentication.
# Existing mTLS installations must keep KHAI_WORKER_TLS_CA, KHAI_WORKER_TLS_CERT
# and KHAI_WORKER_TLS_KEY. Changing transport requires a fresh target root.
# For GPU workers use openshell-gpu, the same transport, and KHAI_WORKER_GPU_MAP
# as a JSON object mapping exact device indices to physical GPU UUIDs. Pair the
# script image with KHAI_WORKER_GPU_ROOT, or set KHAI_WORKER_IMAGES and
# KHAI_WORKER_MOUNT_ROOTS as JSON arrays for managed workloads, or enable both.
# To enable optimization on either profile, set KHAI_WORKER_TARGET_IMAGES to a
# JSON array of 1 to 64 distinct digest-pinned images. A GPU worker can run
# optimization alone with its GPU map and transport. A CPU worker still
# needs KHAI_WORKER_IMAGE. Use a fresh target root when changing this grant.
# For standalone optimization use openshell-target with the same transport,
# KHAI_WORKER_IMAGES (JSON array of approved digests), and an optional
# KHAI_WORKER_GPU_MAP. Leave the map unset for CPU only. No mounts are allowed.
#
# This script fetches nothing. The sources it installs are the checkout it lives
# in (its khai/ folder), so the operator owns cloning and updating. Keep
# package-install diagnostics out of ordinary output.
set -eu
# Everything setup creates is shared with the target root's group and closed to
# other users; the installer and the service it runs inherit this umask.
umask 007

# ---- Installation requirements ----------------------------------------------
# Setup stops with a KHAI_SETUP_ERROR reason code when the machine is outside
# these. Lists are space-separated; Python versions are major.minor, inclusive.
SUPPORTED_OS_ID=ubuntu
SUPPORTED_OS_VERSIONS="22.04 24.04"
SUPPORTED_ARCHITECTURES="amd64 arm64"
MIN_PYTHON_VERSION=3.10
MAX_PYTHON_VERSION=3.12
# Group members may write the root; setgid makes new entries inherit its group.
TARGET_ROOT_MODE=2775

# ---- Operator settings ------------------------------------------------------
KHAI_PYTHON=${KHAI_PYTHON:-python3}
# Required: there is no default target root, so setup never installs somewhere unintended.
KHAI_TARGET_ROOT=${KHAI_TARGET_ROOT:-}

# The khai folder (the project the installer installs) is three levels above this
# script's directory. Resolving it here keeps the installer independent of the
# operator's working directory.
KHAI_SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
KHAI_CHECKOUT=$(CDPATH= cd -- "$KHAI_SCRIPT_DIR/../../.." && pwd)

# ---- Helpers ----------------------------------------------------------------
# Stop with reason code $1. Once the setup log exists, the code and the optional
# detail $2 are also appended to it, so every failure leaves a trace there.
fail() {
    if [ -n "${KHAI_SETUP_LOG:-}" ]; then
        log_line "KHAI_SETUP_ERROR:$1${2:+ ($2)}"
    fi
    printf '%s\n' "KHAI_SETUP_ERROR:$1" >&2
    exit 1
}

# Append one timestamped line to the setup log, ignoring a log that cannot be written.
log_line() {
    printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" 2>/dev/null >> "$KHAI_SETUP_LOG" || :
}

# Succeed when $1 is one of the space-separated words in $2.
in_list() {
    case " $2 " in
        *" $1 "*) return 0 ;;
        *) return 1 ;;
    esac
}

# Succeed when version $1 is the same as or newer than version $2.
version_at_least() {
    oldest=$(printf '%s\n' "$1" "$2" | sort -V | head -n 1)
    [ "$oldest" = "$2" ]
}

# Run a command with all of its output kept in the setup log.
setup_command() {
    "$@" </dev/null >> "$KHAI_SETUP_LOG" 2>&1 || fail dependency_setup_failed
}

install_apt_packages() {
    setup_command sudo -n env DEBIAN_FRONTEND=noninteractive apt-get update
    setup_command sudo -n env DEBIAN_FRONTEND=noninteractive apt-get install -y "$@"
}

check_active_docker_group() {
    docker_gid=$(getent group docker | cut -d: -f3) || return 1
    [ -n "$docker_gid" ] || return 1
    in_list "$docker_gid" "$(id -G)"
}

# ---- Settings ---------------------------------------------------------------
# Fail on missing settings before touching the machine. The remaining worker
# settings are validated by the installer, which owns their defaults.
[ -n "$KHAI_TARGET_ROOT" ] || fail missing_khai_target_root
case $KHAI_TARGET_ROOT in
    /?*) ;;
    *) fail khai_target_root_must_be_absolute ;;
esac
case ${KHAI_WORKER_RUNTIME-docker} in
    docker) ;;
    openshell|openshell-gpu|openshell-target) MIN_PYTHON_VERSION=3.11 ;;
    *) fail invalid_worker_runtime ;;
esac

# ---- Machine ----------------------------------------------------------------
[ "$(id -u)" -ne 0 ] || fail worker_must_use_nonroot_account
[ -r /etc/os-release ] || fail unsupported_target_os
. /etc/os-release
[ "${ID:-}" = "$SUPPORTED_OS_ID" ] || fail unsupported_target_os
in_list "${VERSION_ID:-}" "$SUPPORTED_OS_VERSIONS" || fail unsupported_target_os
[ -d /run/systemd/system ] || fail systemd_required
command -v sudo >/dev/null || fail sudo_required
sudo -n true >/dev/null 2>&1 || fail noninteractive_sudo_required

if command -v dpkg >/dev/null; then
    in_list "$(dpkg --print-architecture)" "$SUPPORTED_ARCHITECTURES" \
        || fail unsupported_target_architecture
fi

# ---- Target root and setup log ----------------------------------------------
# The log is the one diagnostic sink, created before anything can fail inside
# the installer and announced so a caller can report a path without copying
# private diagnostics into errors.
mkdir -p -m "$TARGET_ROOT_MODE" -- "$KHAI_TARGET_ROOT" || fail target_root_unavailable
KHAI_SETUP_LOG="$KHAI_TARGET_ROOT/setup.log"
: >> "$KHAI_SETUP_LOG"
export KHAI_SETUP_LOG
printf '%s\n' "KHAI_SETUP_LOG:$KHAI_SETUP_LOG" >&2
log_line "setup started: KHAI_TARGET_ROOT=$KHAI_TARGET_ROOT, KHAI_PYTHON=$KHAI_PYTHON"

# Direct Docker workers must already have an active Docker group and daemon.
# OpenShell workers need only the service API, checked by the installed SDK.
if [ "${KHAI_WORKER_RUNTIME-docker}" = docker ]; then
    getent group docker >/dev/null || fail docker_group_missing
    check_active_docker_group || fail docker_group_not_active_relogin_required
    systemctl is-active --quiet docker || fail docker_daemon_not_running
fi

# ---- Checkout ---------------------------------------------------------------
# The khai folder must hold the project it installs; a partial copy would
# otherwise fail deep inside pip's resolver.
[ -f "$KHAI_CHECKOUT/pyproject.toml" ] || fail invalid_checkout_sources

# ---- Python -----------------------------------------------------------------
if ! command -v "$KHAI_PYTHON" >/dev/null; then
    [ "$KHAI_PYTHON" = python3 ] || fail configured_python_missing
    install_apt_packages python3 python3-venv
fi

python_path=$(command -v "$KHAI_PYTHON" || printf '%s' "$KHAI_PYTHON")
python_version=$("$KHAI_PYTHON" -c 'import sys; print("%d.%d" % sys.version_info[:2])') \
    || fail unsupported_python_version "$python_path did not report its version"
python_range="Python $MIN_PYTHON_VERSION to $MAX_PYTHON_VERSION is supported; set KHAI_PYTHON to one"
version_at_least "$python_version" "$MIN_PYTHON_VERSION" \
    || fail unsupported_python_version "$python_path is Python $python_version; $python_range"
version_at_least "$MAX_PYTHON_VERSION" "$python_version" \
    || fail unsupported_python_version "$python_path is Python $python_version; $python_range"

if ! "$KHAI_PYTHON" -c 'import ensurepip, venv' >/dev/null 2>&1; then
    [ "$KHAI_PYTHON" = python3 ] || fail configured_python_venv_missing "$python_path cannot import venv"
    install_apt_packages python3-venv
fi

exec "$KHAI_PYTHON" "$KHAI_SCRIPT_DIR/setup_worker.py" "$KHAI_TARGET_ROOT" "$KHAI_PYTHON"
