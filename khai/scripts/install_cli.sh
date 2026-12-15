#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Install the khai CLI on this machine, into the repository's .venv, and a `khai` command that runs
# it from any folder.
#
#   scripts/install_cli.sh          # with uv when it is installed, otherwise with Python and pip
#   scripts/install_cli.sh --pip    # with Python and pip, even when uv is installed
#   scripts/install_cli.sh --venv-only    # install the runtime, skip the command in ~/.local/bin
#   scripts/install_cli.sh --with-rag     # also the CPU knowledge base (`rag-local`: sentence-transformers and
#                                         # CPU-only torch), which a gateway running on the host needs
#
# Both install the `apps` extra, the CLI's and gateway's own dependency set.
# - uv installs the versions locked in uv.lock. --inexact keeps packages that are not in the lock
#   file, such as test tools a developer installed into the same .venv.
# - pip needs Python 3.10 or later. When there is no .venv, python3 (or the interpreter named by
#   PYTHON) creates it; a .venv made by uv gets pip first. pip resolves pyproject.toml's version
#   ranges instead of uv.lock, so the versions can differ from the locked ones.
#
# The `khai` command goes into $XDG_BIN_HOME, else ~/.local/bin. The CLI reads the gateway address
# from .env in the current folder; the command points KHAI_ENV_FILE at this checkout's .env instead,
# unless KHAI_ENV_FILE is already set. A `khai` there that this script did not write is left alone.
# Delete the command to uninstall it.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

VENV_DIR="$ROOT_DIR/.venv"
# Marks a `khai` command written by this script, which may replace it when run again.
COMMAND_MARKER="# Written by khai/scripts/install_cli.sh, which replaces it when run again."

WITH_RAG=false

install_with_uv() {
  local -a extras=(--extra apps)
  [ "$WITH_RAG" = false ] || extras+=(--extra rag-local)
  info "Installing the khai CLI into $VENV_DIR with uv (the versions locked in uv.lock)..."
  (cd "$ROOT_DIR" && uv sync --locked --inexact "${extras[@]}")
}

# require_python PYTHON: fail unless PYTHON is Python 3.10 or later (pyproject.toml's requires-python).
require_python() {
  local version
  version=$("$1" -c 'import sys; print("%d.%d" % sys.version_info[:2]); sys.exit(sys.version_info < (3, 10))') \
    || fail "the CLI needs Python 3.10 or later; $1 is ${version:-not a working Python}" \
      "(set PYTHON to another interpreter, or install uv)"
}

install_with_pip() {
  local python=${PYTHON:-python3} venv_python="$VENV_DIR/bin/python"
  if [ -x "$venv_python" ]; then
    require_python "$venv_python"
  else
    command -v "$python" >/dev/null 2>&1 \
      || fail "$python was not found; the CLI needs Python 3.10 or later (set PYTHON to one) or uv" \
        "(https://docs.astral.sh/uv/)"
    require_python "$python"
    info "Creating $VENV_DIR with $python..."
    "$python" -m venv "$VENV_DIR" \
      || fail "$python could not create $VENV_DIR; on Debian or Ubuntu, install the python3-venv package"
  fi
  # A .venv made by uv has no pip.
  if ! "$venv_python" -m pip --version >/dev/null 2>&1; then
    info "Adding pip to $VENV_DIR..."
    "$venv_python" -m ensurepip --upgrade --default-pip >/dev/null \
      || fail "could not add pip to $VENV_DIR; on Debian or Ubuntu, install the python3-venv package," \
        "or remove $VENV_DIR and run this script again"
  fi
  info "Installing the khai CLI into $VENV_DIR with pip..."
  if [ "$WITH_RAG" = true ]; then
    # pip ignores uv's pytorch-cpu source: take torch from the CPU-only index first, or pip pulls the CUDA build.
    "$venv_python" -m pip install --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cpu
    (cd "$ROOT_DIR" && "$venv_python" -m pip install --disable-pip-version-check -e '.[apps,rag-local]')
  else
    (cd "$ROOT_DIR" && "$venv_python" -m pip install --disable-pip-version-check -e '.[apps]')
  fi
  warn "pip does not follow uv.lock (which CI tests): it resolves pyproject.toml's version ranges," \
    "so the versions can differ from the locked ones"
}

# Write the khai command (see the top of this file), then say whether PATH finds it.
install_command() {
  local folder=${XDG_BIN_HOME:-$HOME/.local/bin} file temporary found
  file="$folder/khai"
  if [ -L "$file" ] || { [ -e "$file" ] && ! grep -qxF "$COMMAND_MARKER" "$file"; }; then
    warn "$file was not written by this script, so it is left as it is; run the CLI as $VENV_DIR/bin/khai"
    return 0
  fi
  mkdir -p "$folder" || fail "cannot create $folder"
  temporary=$(mktemp "$folder/.khai.XXXXXX") || fail "cannot write to $folder"
  cat >"$temporary" <<EOF
#!/usr/bin/env bash
$COMMAND_MARKER
checkout=$(printf '%q' "$ROOT_DIR")
export KHAI_ENV_FILE="\${KHAI_ENV_FILE:-\$checkout/.env}"
exec "\$checkout/.venv/bin/khai" "\$@"
EOF
  chmod 755 "$temporary"
  mv -f "$temporary" "$file"
  found=$(command -v khai || true)
  if [ -n "$found" ] && [ "$found" -ef "$file" ]; then
    info "Installed the khai command: $file (runs the CLI from any folder)"
  elif [ -n "$found" ]; then
    warn "'khai' runs $found, which is ahead of $file on PATH; run $file, or put $folder first on PATH"
  else
    info "Installed the khai command: $file"
    info "$folder is not on PATH yet. Log in again (Ubuntu adds ~/.local/bin to PATH at login once it"
    info "exists), or add this line to your shell profile:"
    info "  export PATH=\"$folder:\$PATH\""
  fi
}

main() {
  local mode=auto venv_only=false argument
  for argument in "$@"; do
    case "$argument" in
      --pip) mode=pip ;;
      --venv-only) venv_only=true ;;
      --with-rag) WITH_RAG=true ;;
      *) fail "usage: scripts/install_cli.sh [--pip] [--venv-only] [--with-rag]" ;;
    esac
  done
  if [ "$mode" = auto ] && command -v uv >/dev/null 2>&1; then
    install_with_uv
  else
    [ "$mode" = pip ] || info "uv is not installed; installing with Python and pip."
    install_with_pip
  fi
  [ -x "$VENV_DIR/bin/khai" ] || fail "the install did not create $VENV_DIR/bin/khai"
  info "Installed: $VENV_DIR/bin/khai"
  if [ "$venv_only" = false ]; then
    install_command
  fi
}

main "$@"
