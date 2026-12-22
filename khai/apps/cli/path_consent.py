# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offer read-only access to paths typed at a local chat terminal."""

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, TextIO

from khai.apps.cli import render
from khai.apps.cli.client import GatewayClient, GatewayError
from khai.core.contracts.targets import MAX_FILES, valid_path

# Match whole arguments only. In particular, never extract a path from a URL, a remote
# host:/path, or the prefix of a shell expansion. /attach handles unusual names.
_MENTION = re.compile(
    r"""(?<!\S)[(\[{]?(?:"(~?/[^"\n]+)"|'(~?/[^'\n]+)'|`(~?/[^`\n]+)`|"""
    r"""(~?/[\w+./-]+))(?=[,;:!?)\]}]*\.?(?:\s|$))"""
)
_WORKER_PATHS = {"sandbox", "inputs", "outputs", "workspace", "work"}
_BINARY = {
    ".onnx", ".engine", ".plan", ".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".weights",
    ".npz", ".npy", ".tar", ".gz", ".zip", ".jpg", ".jpeg", ".png", ".parquet", ".so",
}
_DATA = {"data", "dataset", "datasets", "inputs", "eval_inputs", "images", "weights", "checkpoints"}
_HELP = "Use /attach /absolute/path or /attach ~/project to share one file or directory."


def _local_path(value: str) -> Path | None:
    """Inspect syntax only. Even existence checks must wait for consent."""
    if value.startswith("~/"):
        value = str(Path.home()) + value[1:]
    if (
        not value.startswith("/") or len(value) >= 4096 or not value.isprintable()
        or "//" in value or "\\" in value
    ):
        return None
    parts = value.rstrip("/").split("/")[1:]
    if len(parts) < 2 or parts[0] in _WORKER_PATHS or any(p.startswith(".") for p in parts):
        return None
    return Path(value)


def _paths(text: str) -> list[Path]:
    """Find distinct candidate paths in mention order, without touching any of them."""
    if re.match(r"^/[^/\s]+(?:\s|$)", text):
        return []  # slash command
    paths = {}
    for match in _MENTION.finditer(text):
        value = match.group(match.lastindex)
        if match.group(4) and value.endswith("."):
            if value.endswith(("/.", "..")):
                continue
            value = value[:-1]
        path = _local_path(value)
        if path:
            paths[path] = None
    return list(paths)


def _same_terminal(out: TextIO) -> bool:
    try:
        src, dst = sys.stdin.fileno(), out.fileno()
        return os.isatty(src) and os.isatty(dst) and os.fstat(src).st_rdev == os.fstat(dst).st_rdev
    except (OSError, ValueError, AttributeError):
        return False


def _ask(path: Path, options: set[str], out: TextIO) -> str | None:
    """Confirm just this path and destination, defaulting to no access."""
    choices = {}
    lines = [
        f"Share a read-only copy of {json.dumps(str(path))} with this session?",
        "Check for private data first. Tool results can reach the configured model.",
    ]
    if "snapshot" in options:
        choices["s"] = "snapshot"
        lines.append("  s  CPU snapshot of eligible text files, including subfolders")
    if "artifact" in options:
        choices["a"] = "artifact"
        lines.append("  a  Target file or whole folder as tar, retained after detach. Jobs need separate approval.")
    preferred = "a" if path.suffix.lower() in _BINARY or path.name.lower() in _DATA else "s"
    if preferred in choices:
        lines.append(f"  y  Use {choices[preferred]} for this path")
        choices["y"] = choices[preferred]
    review = "\n".join(lines) + "\nChoose " + "/".join(choices) + " or press Enter to deny [N] > "
    try:
        if render._pending_input(0):
            raise GatewayError("consent_cancelled", "Pending terminal input. Retry the request separately.")
        if out.write(review) != len(review):
            raise OSError
        out.flush()
        answer = sys.stdin.readline()
        if not answer.endswith("\n"):
            raise EOFError
        return choices.get(answer.strip().lower())
    except (OSError, ValueError):
        raise GatewayError("terminal_error", "Could not complete the terminal review.") from None


def _reference(receipt: dict[str, Any]) -> str:
    """Only pass the execution reference to the model. Never forward local grant data."""
    index = receipt.get("input_index")
    if type(index) is int and 0 <= index < 8:
        return f"read-only CPU snapshot, input_index={index}"
    digest, name = receipt.get("artifact_id"), receipt.get("name")
    if (
        isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest)
        and valid_path(name) and "/" not in name
    ):
        kind = "dataset tar" if receipt.get("archive") else "file"
        return f"target {kind} {name}, artifact_id={digest}, requires job approval"
    raise GatewayError("invalid_response", "Could not verify the attachment reference.")


class PathConsent:
    """Remember approved copies for one CLI conversation only."""

    def __init__(self, client: GatewayClient, session_id: str, work: Path, renderer: render.Renderer):
        self.client = client
        self.session_id = session_id
        self.work = work
        self.renderer = renderer
        self._grants: dict[Path, dict[str, Any]] = {}

    def prepare(self, text: str) -> str | None:
        """Handle a local /attach or enrich the outbound user message with accepted references."""
        explicit = re.match(r"^/attach(?:\s|$)", text) is not None
        if explicit and len(text.splitlines()) != 1:
            self.renderer.info("Use /attach with one path on the same line.")
            return None
        if not _same_terminal(self.renderer.out):
            if explicit:
                self.renderer.info("File access requires an interactive terminal.")
                return None
            return text
        if explicit:
            value = text[len("/attach"):].strip()
            if len(value) >= 2 and value[0] in "'\"`" and value[-1] == value[0]:
                value = value[1:-1]
            path = _local_path(value)
            if path is None:
                self.renderer.info(_HELP)
                return None
            paths = [path]
        else:
            paths = _paths(text)
        if not paths:
            return text
        if len(paths) > MAX_FILES:
            self.renderer.info(f"For more than {MAX_FILES} paths, share a directory or use /attach separately.")
            return text

        session = self.client.get_session(self.session_id)
        offered = session.get("input_options")
        options = {key for key in ("artifact", "snapshot") if isinstance(offered, list) and key in offered}
        if not options:
            if explicit:
                self.renderer.info("This gateway does not support attaching files during chat.")
                return None
            return text

        references = []
        for i, path in enumerate(paths, 1):
            receipt = self._grants.get(path)
            if not explicit and receipt and self._active(receipt, session):
                reference = _reference(receipt)
                self.renderer.info(f"Reusing original copy of {json.dumps(str(path))} as {reference}.")
            else:
                mode = _ask(path, options, self.renderer.out)
                if mode is not None:
                    from khai.apps.cli.attachments import attach_path

                    receipt = attach_path(self.client, self.session_id, self.work, path, mode)
                    reference = _reference(receipt)
                    self._grants[path] = receipt
                    count = receipt["files"]
                    self.renderer.info(f"Attached {reference} ({count} {'file' if count == 1 else 'files'}).")
                    if receipt.get("excluded"):
                        self.renderer.info(f"Excluded {json.dumps(receipt['excluded'], sort_keys=True)}.")
                else:
                    reference = "no new access granted"
                    self.renderer.info("No new access granted. Previously shared copies remain available.")
            references.append(f"Path {i} - {reference}.")
        if explicit:
            return None
        return text + "\n\nCLI file access in order of distinct local paths mentioned\n" + "\n".join(references)

    @staticmethod
    def _active(receipt: dict[str, Any], session: dict[str, Any]) -> bool:
        if "artifact_id" in receipt:
            return "artifact" in session["input_options"]
        ids = session.get("snapshot_ids", [])
        index = receipt["input_index"]
        return (
            isinstance(ids, list) and index < len(ids) and bool(receipt.get("snapshot_id"))
            and ids[index] == receipt["snapshot_id"]
        )
