# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What every operation command of a gear shares: its options, its method, the files it stages and those it writes.

A command (``khai-op <operation>``) does what the operation's Job does, for a workflow step or a shell that has no Job.

Here the command is the host, so it resolves the method and its params the way the host does for a Job
(``khai.core.cv.resolved.method_choice``): from ``--values`` (what ``python -m khai.core.cv values`` prints) when given,
else from khai's shipped defaults, with ``--params`` and ``--param`` on top. The result names them.
"""
import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from khai.core.cv.container import Exit
from khai.core.cv.defaults import load as load_defaults
from khai.core.cv.resolved import method_choice
from khai.core.cv.schema.export import EXPORT_SCHEMA, ExportMetadata, parse_export_metadata
from khai.core.cv.schema.packs import OutputFile
from khai.core.cv.validation import PENDING_PREFIX, file_sha256
from khai.core.cv.vocab import ArtifactSchema, ErrorCode, Module, Operation
from khai.core.errors import KhaiError, ValidationError
from khai.op import registry
from khai.op.documents import SCHEMA_VERSION
from khai.op.jobs import JobArtifacts, JobContext
from khai.op.resolved import Resolved

EXITS = {ErrorCode.INVALID_ARGUMENTS.value: Exit.USAGE, ErrorCode.NOT_IMPLEMENTED.value: Exit.NOT_IMPLEMENTED}
LOG_FORMAT = "%(levelname)s %(name)s: %(message)s"
EXPORT_FILE = OutputFile.EXPORT_METADATA.value  # in the folder of an export
TENSOR_SUFFIX = ".npy"
# The field that says which checkpoint a model came from: an op on engines or exports never reads that file, and a
# command that does read a checkpoint stages it itself.
CHECKPOINT = "checkpoint"


def command_parser(operation: Operation, description: str) -> argparse.ArgumentParser:
    """The parser of ``khai-op <operation>``, with the options every such command has."""
    parser = argparse.ArgumentParser(prog=f"khai-op {operation.value}", description=description)
    parser.add_argument("--output", required=True, type=Path, help="Folder for the results (made when missing)")
    parser.add_argument("--params", type=Path, help="JSON object of method params to change")
    parser.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                        help="A method param to change, over --params (VALUE: JSON, or plain text)")
    parser.add_argument("--values", type=Path, help="The host-resolved decision values {options, scoring} "
                                                    "(python -m khai.core.cv values); default: khai's shipped defaults")
    return parser


def execute(run: Callable[[JobContext], dict[str, Any]], output: Path, report: str) -> None:
    """Run ``run`` with a workspace of its own, write its result to ``report`` in ``output`` and print it; a typed
    failure ends the process with its reason on stderr and the exit code of the Job (``Exit``).
    """
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stderr)
    try:
        # stdout carries the result only: what a tool prints there goes to the log
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(sys.stderr):
            workspace = Path(folder) / "workspace"
            workspace.mkdir()
            result = run(JobContext(JobArtifacts(Path(folder) / "inputs", Path(folder) / "outputs"), workspace))
        write_document(result, output / report)
    except KhaiError as error:
        print(f"{error.code}: {error}", file=sys.stderr)
        raise SystemExit(int(EXITS.get(str(error.code), Exit.FAILED))) from None
    print(json.dumps(result, indent=2))


def chosen_method(module: Module, args: argparse.Namespace) -> Any:
    """The method of ``module`` with its params: the ``--values`` file's, else the shipped defaults', with ``--params``
    and ``--param`` on top (a nested object changes only the keys it has). A command with a ``--method`` option names
    another method than the default.
    """
    defaults = load_defaults()
    if args.values is not None:
        choice = Resolved.of(read_json(args.values, "--values")).method(module)
        defaults = {"methods": {module.value: {"default": choice.name, choice.name: dict(choice.params)}}}
    params = read_json(args.params, "--params") if args.params else {}
    params.update(named_values(args.param, "--param"))
    choice = method_choice(defaults, module, {"method": {"name": getattr(args, "method", None), "params": params}})
    return registry.get(module, choice["name"])(choice["params"])


def named_values(texts: Iterable[str], option: str) -> dict[str, Any]:
    """The values of a repeated ``option NAME=VALUE``; ``invalid_arguments`` for one without ``=``."""
    values = {}
    for text in texts:
        name, equals, value = text.partition("=")
        if not equals:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"{option} {text}: expected NAME=VALUE")
        values[name] = _value(value)
    return values


def _value(text: str) -> Any:
    """A value: JSON (``5``, ``true``, ``{"min": 1}``), else the text itself (``c++20``)."""
    try:
        return json.loads(text)
    except ValueError:
        return text


def read_json(path: Path, option: str, kind: type = dict) -> Any:
    """The JSON object (or ``kind``: ``list``) in ``path``; ``invalid_arguments`` naming ``option`` when it is none."""
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"{option} {path}: {error}") from None
    if not isinstance(value, kind):
        wanted = "list" if kind is list else "object"
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"{option} {path}: not a JSON {wanted}")
    return value


# --- Files in ------------------------------------------------------------------------------------------------------


def staged_document(path: Path, option: str, artifacts: JobArtifacts, kind: type = dict) -> Any:
    """The JSON document in ``path`` with every file it names staged (``staged``)."""
    return staged(read_json(path, option, kind), path.parent, artifacts)


def staged_file(path: Path, schema: str, artifacts: JobArtifacts) -> dict[str, str]:
    """``path`` staged by digest as the host stages a Job's inputs (linked, or copied across file systems); its
    reference. ``invalid_arguments`` when it is not a file here.
    """
    if not path.is_file():
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"{path} is not a file here")
    source, sha = path.resolve(), file_sha256(path)
    target = artifacts.inputs / sha
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
    return {"uri": target.as_uri(), "sha256": sha, "schema": str(schema)}


def staged(value: Any, folder: Path, artifacts: JobArtifacts) -> Any:
    """``value`` with every file it names staged: a reference's at its ``uri`` (``checksum_mismatch`` when its content
    is another), ``{"path", "schema"}`` below ``folder``. A ``checkpoint`` stays as it is.
    """
    if isinstance(value, list):
        return [staged(child, folder, artifacts) for child in value]
    if not isinstance(value, Mapping):
        return value
    if value.keys() == {"path", "schema"}:
        return staged_file(folder / str(value["path"]), value["schema"], artifacts)
    if {"uri", "sha256", "schema"} <= value.keys():
        uri = urlsplit(str(value["uri"]))
        if uri.scheme != "file":
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"{value['uri']} is not a file here")
        reference = staged_file(Path(unquote(uri.path)), value["schema"], artifacts)
        if reference["sha256"] != value["sha256"]:
            raise KhaiError(ErrorCode.CHECKSUM_MISMATCH.value,
                            f"{unquote(uri.path)} is not the file {value['sha256']}")
        return reference
    return {key: child if key == CHECKPOINT else staged(child, folder, artifacts) for key, child in value.items()}


def staged_export(path: Path, artifacts: JobArtifacts) -> tuple[dict[str, Any], str]:
    """The ``Exported`` of ``path`` (an export's folder, its ``export.json`` or an ``Exported`` document), its files
    staged, and the model it is of.
    """
    path = path / EXPORT_FILE if path.is_dir() else path
    document = read_json(path, "--exported")
    if document.get("schema") != EXPORT_SCHEMA:
        exported = staged_document(path, "--exported", artifacts)
        reference = exported.get("metadata")
        if not isinstance(reference, Mapping) or "sha256" not in reference:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                                  f"--exported {path}: neither an {EXPORT_FILE} nor an export step's result")
        return exported, _export_metadata(lambda: artifacts.read_json(reference), path).model
    metadata, folder = _export_metadata(lambda: document, path), path.parent
    listed = [(entry, ArtifactSchema.EXPORT_SIDECAR) for entry in metadata.sidecars]
    for graph in metadata.graphs:
        listed += [(graph.file, ArtifactSchema.ONNX_MODEL),
                   *((entry, ArtifactSchema.ONNX_DATA) for entry in graph.external_data)]
    return {"schema_version": SCHEMA_VERSION, "metadata": staged_file(path, ArtifactSchema.EXPORT_METADATA, artifacts),
            "files": [staged_file(folder / entry.path, schema, artifacts) for entry, schema in listed],
            "provenance": {}}, metadata.model


def _export_metadata(read: Callable[[], Any], path: Path) -> ExportMetadata:
    """What ``read`` reads as ``export.json``; ``invalid_arguments`` when it is not one."""
    try:
        return parse_export_metadata(read())
    except ValueError as error:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"--exported {path}: {error}") from None


def staged_samples(path: Path, artifacts: JobArtifacts) -> list[dict[str, Any]]:
    """The request's ``samples``: the JSON list in ``path``, or a sample per folder in ``path``, with an input per
    ``.npy`` file in it.
    """
    if not path.is_dir():
        return staged_document(path, "--samples", artifacts, list)
    samples = []
    for folder in sorted(child for child in path.iterdir() if child.is_dir() and not child.name.startswith(".")):
        tensors = {file.name.removesuffix(TENSOR_SUFFIX): staged_file(file, ArtifactSchema.INPUT_TENSOR, artifacts)
                   for file in sorted(folder.glob(f"*{TENSOR_SUFFIX}"))}
        samples.append({"id": folder.name, "inputs": tensors})
    if not samples:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value,
                              f"--samples {path}: no <sample>/<input>{TENSOR_SUFFIX} files")
    return samples


# --- Files out -----------------------------------------------------------------------------------------------------


def written(reference: Mapping[str, str], output: Path, name: str, artifacts: JobArtifacts) -> dict[str, str]:
    """The file of ``reference`` written to ``name`` below ``output``; how a document in ``output`` names it."""
    with _replacing(output / name) as pending:
        shutil.copyfile(artifacts.path(reference), pending)
    return {"path": name, "schema": reference["schema"]}


def write_document(value: Mapping[str, Any], path: Path) -> None:
    """``value`` written to ``path`` as JSON."""
    with _replacing(path) as pending:
        pending.write_text(json.dumps(value, indent=2) + "\n")


@contextmanager
def _replacing(path: Path) -> Iterator[Path]:
    """A file to write that takes ``path``'s place at the end of the block: never written in place (a loaded library
    keeps its bytes), and readable by whoever the umask lets read it, as the reader may be another account.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(PENDING_PREFIX + path.name)
    try:
        yield pending
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)
