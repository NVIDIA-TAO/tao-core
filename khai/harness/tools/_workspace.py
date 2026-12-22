# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private project operations run inside the provider, under the same lease as scripts."""

import difflib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_PROJECT = Path("project")
_BLOCKED = {
    "__pycache__",
    "node_modules",
    "venv",
    "credentials",
    "credentials.json",
    "credentials.yaml",
    "credentials.yml",
    "credentials.toml",
    "client_secret.json",
    "service-account.json",
    "kubeconfig",
    "secrets",
    "secrets.json",
    "secrets.toml",
    "secrets.yaml",
    "secrets.yml",
    "id_rsa",
    "id_ed25519",
    "id_dsa",
    "id_ecdsa",
    "id_ecdsa_sk",
    "id_ed25519_sk",
}
_PRIVATE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".jks", ".env", ".pyc", ".pyo")


def check_path(path: str) -> None:
    """One canonical relative spelling. Restrict names even for files created by scripts."""
    if (
        not path.isprintable()
        or any(c in path for c in '\\":')
        or path.count("/") > 64
        or len(path.encode()) > 512
        or any(
            not part
            or part.startswith(".")
            or part != part.strip()
            or part.casefold() in _BLOCKED
            or part.casefold().endswith(_PRIVATE_SUFFIXES)
            for part in path.split("/")
        )
    ):
        raise ValueError("Choose a safe relative path without hidden or sensitive components")


def _grant(index: int) -> Path:
    roots = json.loads(os.environ.get("KHAI_INPUTS_JSON", "[]"))
    if not 0 <= index < len(roots):
        raise ValueError("No such read-only input. Select a granted input index")
    return Path(roots[index])


def _manifest(files):
    manifest = [
        (path, hashlib.sha256(text.encode()).hexdigest(), executable)
        for path, (text, executable) in sorted(files.items())
    ]
    return hashlib.sha256(json.dumps(manifest).encode()).hexdigest()


def _snapshot(root, walk_text, *, directories=None):
    excluded, skipped = {}, set()

    def project_path(name):
        # Every eligible file must still be addressable after prefixing project/.
        check_path("project/" + name)

    files = {
        path: (text, executable)
        for path, text, executable in walk_text(
            root, ".", project_path, excluded, skipped=skipped, directories=directories
        )
    }
    return files, _manifest(files), excluded, skipped


def _materialize(files, stage):
    for name, (text, executable) in files.items():
        target = stage / name
        target.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        with os.fdopen(os.open(target, flags, 0o700 if executable else 0o600), "wb") as stream:
            stream.write(text.encode())


def _copy(files):
    if os.path.lexists(_PROJECT):
        raise ValueError("project already exists. Use the existing copy or a new session")
    if not files:
        raise ValueError("No supported text files to import")
    stage = Path(tempfile.mkdtemp(dir="."))
    try:
        _materialize(files, stage)
        stage.rename(_PROJECT)
    except OSError:
        shutil.rmtree(stage)
        raise ValueError("Could not stage the project copy") from None


def _lf_lines(text):
    # Preserve CRLF and other control characters. Unified diffs split only at LF.
    *lines, last = text.split("\n")
    return [line + "\n" for line in lines] + ([last] if last else [])


def _hunks(name, old, new):
    left, right = "a/" + name, "b/" + name
    yield f"diff --git {left} {right}\n"
    modes = [("100755" if item[1] else "100644") if item else None for item in (old, new)]
    if old is None:
        yield f"new file mode {modes[1]}\n"
        left = "/dev/null"
    elif new is None:
        yield f"deleted file mode {modes[0]}\n"
        right = "/dev/null"
    elif modes[0] != modes[1]:
        yield f"old mode {modes[0]}\nnew mode {modes[1]}\n"
        if old[0] == new[0]:
            return  # Comparing repeated lines can be quadratic even when only the mode changed.
    before = _lf_lines(old[0]) if old else []
    after = _lf_lines(new[0]) if new else []
    # SequenceMatcher ignores frequent lines in long inputs. Make a shared last
    # line unique so it can match the unchanged suffix even on repetitive data.
    # NUL cannot occur in any file admitted by walk_text.
    if before and after and before[-1] == after[-1]:
        before[-1] = after[-1] = "\0" + before[-1]
    for line in difflib.unified_diff(before, after, left, right):
        line = line.replace("\0", "")
        yield line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"


def _diff(base, current, base_skipped, skipped, limit):
    patch = bytearray()
    count = 0
    for name in sorted(base.keys() | current.keys()):
        old, new = base.get(name), current.get(name)
        if old == new:
            continue
        # Never mistake a link or unsupported replacement for a deletion/creation.
        blocked = skipped if old else base_skipped
        if (
            name in blocked
            or any(str(parent) in blocked for parent in Path(name).parents)
            or any(path.startswith(name + "/") for path in blocked)
        ):
            raise ValueError("Change overlaps an excluded file or directory. Cannot export safely")
        for chunk in _hunks(name, old, new):
            patch.extend(chunk.encode())
            if len(patch) > limit:
                raise ValueError("Diff exceeds 512 KiB. Reduce the changes before export")
        count += 1
    return count, bytes(patch)


def _operate(tool, args, inspect_files, apply_patch, walk_text, limit):
    if tool == "apply_patch":
        return apply_patch(args["changes"], check_path), b""
    root = _grant(args["input_index"]) if "input_index" in args else Path.cwd()
    if tool in ("list_files", "search_files", "read_file"):
        return inspect_files(tool, args, root, check_path), b""
    base, digest, excluded, base_skipped = _snapshot(root, walk_text)
    if tool == "copy_project":
        _copy(base)
        return {"base_sha256": digest, "files": len(base), "excluded": excluded}, b""
    if tool != "workspace_diff" or digest != args["base_sha256"]:
        raise ValueError("The granted project changed since import. Start a new session to rebase")
    current, workspace_digest, omitted, skipped = _snapshot(_PROJECT, walk_text)
    count, patch = _diff(base, current, base_skipped, skipped, limit)
    report = {
        "base_sha256": digest,
        "workspace_sha256": workspace_digest,
        "patch_sha256": hashlib.sha256(patch).hexdigest(),
        "changed_files": count,
        "excluded": {"base": excluded, "workspace": omitted},
    }
    if "verify_argv" in args:
        # Start from exactly the exported text snapshot. Keep the check's output out
        # of the protocol. The provider supervises the entire process group and timeout.
        with tempfile.TemporaryDirectory(dir=".") as temp:
            _materialize(current, Path(temp))
            null = subprocess.DEVNULL
            try:
                check = subprocess.run(
                    args["verify_argv"],
                    cwd=temp,
                    stdin=null,
                    stdout=null,
                    stderr=null,
                    check=False,
                )
            except OSError:
                raise ValueError("Could not launch the verification command") from None
            report["verification_exit_code"] = check.returncode
    return report, patch


def workspace_main(tool, args, inspect_files, apply_patch, walk_text, limit):
    """One JSON line, followed by the exact bytes of an optional patch on the private stream."""
    try:
        result, patch = _operate(tool, args, inspect_files, apply_patch, walk_text, limit)
    except ValueError as error:
        print(json.dumps({"error": str(error)}))
        sys.exit(2)
    except (OSError, RuntimeError):
        sys.exit(1)
    print(json.dumps(result), flush=True)
    sys.stdout.buffer.write(patch)
