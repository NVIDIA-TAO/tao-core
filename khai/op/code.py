# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent-written code in a Job: a code bundle (``khai.core.cv.schema.code``) applied in memory.

A bundle is staged as one of the Job's inputs (``inputs/<sha256>``, read only) and never written into
the container: ``load_bundle`` checks its bytes against its digest, ``BundleImporter`` serves its
modules from memory under a package of its own (``khai_bundle_<sha256[:16]>``), for this process only.

Two ways a Job uses one:

- ``run_code`` (the ``run_code`` operation every image runs): the bundle's entry class is built with
  no arguments and its ``run(inputs, outputs)`` called with the Job's other inputs (name -> read-only
  path) and its outputs folder; what it returns (JSON) is the result's ``summary``. A bundle may not
  open sockets in the process (``_no_network``), on top of the worker's sandbox container (no
  network, no credentials, no store mounts).
- ``resolve_override`` (a pack's slot, ``overrides.<slot>: {bundle, class}``): the class, refused
  ``override_breaks_slot_interface`` unless it subclasses the slot's base. The pack records every
  override it applied in its checkpoint (``applied_overrides``).
"""

import importlib.abc
import importlib.util
import json
import os
import socket
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from khai.core.cv.container import IMAGE_DIGEST_ENV
from khai.core.cv.schema.code import (
    CODE_CANDIDATE_FAILED,
    CODE_FILES_SCHEMA,
    MAX_CODE_FILE_BYTES,
    MAX_CODE_FILES,
    SESSION_MESSAGE_VERSION,
    SESSION_STARTED_FILE,
    CodeBundle,
    OverrideSpec,
    check_session,
    check_variants,
    execution_identity,
    execution_key,
    module_path,
)
from khai.core.cv.validation import file_sha256
from khai.core.cv.vocab import ArtifactSchema, ErrorCode
from khai.core.errors import KhaiError, ValidationError
from khai.op import code_session

PACKAGE_PREFIX = "khai_bundle_"
OVERRIDE_REFUSED = "override_breaks_slot_interface"


class BundleImporter(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Serves a bundle's modules from memory as ``<package>.<module>`` (its files, by path)."""

    def __init__(self, package: str, files: Mapping[str, str]) -> None:
        self.package, self.files = package, dict(files)

    def _source(self, fullname: str) -> tuple[str, str, bool] | None:
        """``(path, source, is_package)`` of a module of this bundle, or None."""
        if fullname == self.package:
            return "__init__.py", self.files.get("__init__.py", ""), True
        if not fullname.startswith(self.package + "."):
            return None
        module = fullname[len(self.package) + 1:]
        package_file = module.replace(".", "/") + "/__init__.py"
        if package_file in self.files:
            return package_file, self.files[package_file], True
        if module_path(module) in self.files:
            return module_path(module), self.files[module_path(module)], False
        folder = module.replace(".", "/") + "/"
        if any(path.startswith(folder) for path in self.files):  # a folder without __init__.py
            return package_file, "", True
        return None

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        found = self._source(fullname)
        if found is None:
            return None
        return importlib.util.spec_from_loader(fullname, self, origin=f"bundle:{found[0]}", is_package=found[2])

    def exec_module(self, module: Any) -> None:
        path, source, _ = self._source(module.__name__)
        exec(compile(source, f"<{self.package}>/{path}", "exec"), module.__dict__)  # noqa: S102 - the bundle is the code


def load_bundle(path: Path, sha256: str) -> CodeBundle:
    """The bundle staged at ``path``, its bytes checked against ``sha256``; ``invalid_arguments`` for
    bytes that differ or a document that is not a bundle."""
    if not path.is_file() or file_sha256(path) != sha256:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"The staged code bundle is not {sha256}")
    try:
        return CodeBundle.parse(json.loads(path.read_text()), "code bundle")
    except ValueError as error:
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, str(error)) from None


def package_of(sha256: str) -> str:
    """The package a bundle's modules import under."""
    return f"{PACKAGE_PREFIX}{sha256[:16]}"


def load_class(bundle: CodeBundle, sha256: str, target: str) -> type:
    """The class ``target`` (``<module>:<Class>``) of ``bundle``, its modules imported from memory."""
    package = package_of(sha256)
    if not any(isinstance(finder, BundleImporter) and finder.package == package for finder in sys.meta_path):
        sys.meta_path.insert(0, BundleImporter(package, bundle.files))
    module, _, name = target.partition(":")
    found = getattr(importlib.import_module(f"{package}.{module}"), name, None)
    if not isinstance(found, type):
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"The bundle has no class {target}")
    return found


def resolve_override(slot: str, base: type, spec: Mapping[str, Any], inputs: Path) -> type:
    """The class that replaces ``slot`` (whose base class is ``base``) for this Job: ``spec``'s
    (``OverrideSpec``) class of the bundle staged in ``inputs``. ``override_breaks_slot_interface``
    unless it subclasses ``base``."""
    override = OverrideSpec.parse(dict(spec), f"overrides.{slot}")
    bundle = load_bundle(inputs / override.bundle, override.bundle)
    found = load_class(bundle, override.bundle, override.class_)
    if not issubclass(found, base):
        raise ValidationError(
            OVERRIDE_REFUSED,
            f"overrides.{slot}: {override.class_} does not subclass {base.__module__}.{base.__qualname__}",
            {"slot": slot, "class": override.class_, "base": f"{base.__module__}.{base.__qualname__}"},
        )
    return found


def applied_overrides(overrides: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """What a checkpoint records of the overrides a Job applied: slot -> ``{bundle, class}``,
    ``bundle`` the digest (a request may carry the bundle's artifact reference instead)."""
    return {
        slot: {"bundle": OverrideSpec.parse(dict(spec), f"overrides.{slot}").bundle, "class": spec["class"]}
        for slot, spec in sorted(overrides.items())
    }


def _references(value: Any, name: str) -> Iterator[tuple[str, Mapping[str, Any]]]:
    """Every artifact reference in ``value`` with its dotted path under ``name``."""
    if isinstance(value, Mapping):
        if {"uri", "sha256", "schema"} <= set(value):
            yield name, value
            return
        for key, child in sorted(value.items()):
            yield from _references(child, f"{name}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _references(child, f"{name}.{index}")


@contextmanager
def _no_network() -> Iterator[None]:
    """No socket opens in this process while a bundle runs (the sandbox container has no network
    either)."""

    def refused(*_args: Any, **_kwargs: Any) -> Any:
        raise PermissionError("A code bundle runs without network")

    saved = socket.socket, socket.create_connection
    socket.socket, socket.create_connection = refused, refused  # type: ignore[assignment, misc]
    try:
        yield
    finally:
        socket.socket, socket.create_connection = saved  # type: ignore[assignment, misc]


def _published_files(artifacts: Any, outputs: Path) -> dict[str, dict[str, str]]:
    """Every regular file under ``outputs`` as a verified artifact reference, by its relative
    POSIX name — at most ``MAX_CODE_FILES`` files and ``MAX_CODE_FILE_BYTES`` of them together,
    never a link or a non-regular file (``invalid_arguments``); a publish failure fails the Job
    visibly, the summary never stands in for a file."""
    if outputs.is_symlink() or not outputs.is_dir():
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value, "run_code outputs is a link or no directory"
        )
    files: dict[str, dict[str, str]] = {}
    total = 0
    for entry in sorted(outputs.rglob("*")):
        if entry.is_symlink() or not (entry.is_dir() or entry.is_file()):
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value,
                f"run_code outputs: {entry.relative_to(outputs)} is a link or no regular file",
            )
        if entry.is_dir():
            continue
        stat = entry.stat()
        if stat.st_nlink > 1:
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value,
                f"run_code outputs: {entry.relative_to(outputs)} is a link or no regular file",
            )
        total += stat.st_size
        if len(files) >= MAX_CODE_FILES or total > MAX_CODE_FILE_BYTES:
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value,
                f"run_code outputs: at most {MAX_CODE_FILES} files of {MAX_CODE_FILE_BYTES} bytes",
            )
        files[entry.relative_to(outputs).as_posix()] = artifacts.put_file(
            entry, ArtifactSchema.DATASET_FILE.value
        )
    return files


def _checked_summary(value: Any, where: str) -> Any:
    """A detached copy of ``value`` when it is a JSON value (``invalid_arguments`` otherwise):
    the recorded summary is the call-time value, never an object the entry can mutate after."""
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError):
        raise ValidationError(
            ErrorCode.INVALID_ARGUMENTS.value, f"{where} returned no JSON summary"
        ) from None


def run_code(options: Mapping[str, Any], artifacts: Any, inputs: Path, outputs: Path) -> dict[str, Any]:
    """``run_code``: the ``khai.code.run`` request (``options.request``: ``bundle``, a reference,
    ``input``, what the step read — its references staged read-only, ``resources``, ``variants``
    and ``from_stage`` provenance) run by the bundle's entry class, writing into ``outputs``.

    Without ``variants`` the entry's ``run(inputs, outputs)`` returns the ``summary``. With them
    (a warm batch — one Job, one instance) the entry must offer ``run_variant(inputs, variant_dir,
    settings)``: called in order, once per settings — ``outputs/variant-<i>`` its own directory —
    each return JSON-checked as it lands; there is no ``run`` fallback (an image without
    ``run_variant`` fails, never silently runs one variant as the batch).

    The result document holds ``bundle``, ``purpose``, ``summary``, the verified artifact
    references of every file ``outputs`` holds (``files``, by relative name — the summary itself
    never stands for one), the workspace manifest ``workspace`` (``khai.code-files.v1``) and the
    run's ``execution`` identity (``execution_key``: the verified sources' digest, entry, declared
    reads/gives, inputs by name and digest — never a URI — image digest when the host set it,
    resources and variants; provenance, not a cache key)."""
    request = options.get("request") or options
    reference = request["bundle"]
    variants = request.get("variants")
    session = request.get("interactive")
    root = inputs.parent  # the Job root: a session's mailbox lives there, outside ``outputs``
    if session is not None:
        try:
            session = check_session(session)
        except ValueError as error:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, str(error)) from None
        if not isinstance(variants, list) or len(variants) != 1:
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value,
                "an interactive run starts with exactly one variant's settings (the first turn)",
            )
        try:
            check_variants(variants)
        except ValueError as error:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, str(error)) from None
        # the session is claimed before the bundle is imported or the entry instantiated:
        # a Job that finds the claim never reruns it — fail closed on an uncertain replay
        try:
            with (root / SESSION_STARTED_FILE).open("x") as started:
                json.dump(
                    {
                        "schema_version": SESSION_MESSAGE_VERSION,
                        "session_id": session["session_id"],
                    },
                    started,
                )
        except FileExistsError:
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value,
                f"code session {session['session_id']} is occupied: a fresh Job never rejoins one",
            ) from None
    elif variants is not None:
        try:
            check_variants(variants)
        except ValueError as error:
            raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, str(error)) from None
    bundle = load_bundle(inputs / reference["sha256"], reference["sha256"])
    # the image digest is captured before ``load_class`` imports the bundle's module:
    # importing runs the module's globals already, and they could change the run's env
    image = os.environ.get(IMAGE_DIGEST_ENV)
    try:
        entry = load_class(bundle, reference["sha256"], bundle.entry)
    except (KhaiError, PermissionError):
        raise
    except Exception as error:
        # the bundle's own code raised importing its module: a typed candidate failure, not a
        # generic ``op_failed`` the worker would also report for infra ends
        raise ValidationError(
            CODE_CANDIDATE_FAILED, f"{type(error).__name__}: {error}"
        ) from error
    if session is not None or variants is not None:
        run_variant = getattr(entry, "run_variant", None)
        if not callable(run_variant):
            mode = "a session" if session is not None else "a variants batch"
            raise ValidationError(
                ErrorCode.INVALID_ARGUMENTS.value,
                f"{bundle.entry} has no run_variant(inputs, variant_dir, settings) for {mode}",
            )
    elif not callable(getattr(entry, "run", None)):
        raise ValidationError(ErrorCode.INVALID_ARGUMENTS.value, f"{bundle.entry} has no run(inputs, outputs)")
    references = dict(_references(request.get("input"), "input"))
    named = {name: artifacts.path(ref) for name, ref in references.items()}
    # the run's identity is captured before the entry's code runs: the request's own values,
    # never ones it could have changed
    by_name = {name.split(".", 1)[-1]: ref for name, ref in references.items()}
    resources = request.get("resources")

    def key_of(settings_list: list) -> str:
        return execution_key(
            execution_identity(bundle, by_name, image, resources, settings_list)
        )

    identity = execution_identity(bundle, by_name, image, resources, variants)
    execution = {
        "source_sha256": identity["source_sha256"],
        "execution_key": execution_key(identity),
        **({"image": image} if image else {}),
    }
    outputs.mkdir(parents=True, exist_ok=True)
    with _no_network():
        try:
            instance = entry()
            if session is not None:
                # a warm session: turn 1 runs immediately, each next-<n>.json the next turn; the
                # result's execution key is the whole session's settings prefix
                summaries, reason, all_settings = code_session.run_turns(
                    root=root, run_variant=instance.run_variant, named=named, outputs=outputs,
                    session=session, first=variants[0], key_of=key_of, checked=_checked_summary,
                )
                summary = {
                    "variants": summaries, "session_id": session["session_id"],
                    "reason": reason, "settings": all_settings,
                }
                execution = {**execution, "execution_key": key_of(all_settings)}
            elif variants is None:
                summary = _checked_summary(instance.run(named, outputs), f"{bundle.entry}.run")
            else:
                given = []
                for index, settings in enumerate(variants):
                    variant_dir = outputs / f"variant-{index}"
                    variant_dir.mkdir(parents=True, exist_ok=True)
                    given.append(
                        _checked_summary(
                            instance.run_variant(named, variant_dir, json.loads(json.dumps(settings))),
                            f"{bundle.entry}.run_variant({index})",
                        )
                    )
                summary = {"variants": given}
        except (KhaiError, PermissionError):
            raise
        except Exception as error:
            # the entry's own code raised: ``code_candidate_failed`` — typed so the host tells a
            # candidate's error from a Job ending outside the code (artifact publication below
            # is not wrapped: a publish failure fails visibly, never typed a candidate's);
            # the sandbox's own network refusal stays fatal too, never evidence
            raise ValidationError(
                CODE_CANDIDATE_FAILED, f"{type(error).__name__}: {error}"
            ) from error
    files = _published_files(artifacts, outputs)
    workspace = artifacts.put_json(
        {
            "schema": CODE_FILES_SCHEMA,
            "bundle": reference["sha256"],
            "purpose": str(bundle.purpose),
            "summary": summary,
            "files": files,
            **({"session_id": session["session_id"]} if session is not None else {}),
            "execution": execution,
        },
        ArtifactSchema.CODE_FILES.value,
    )
    return {
        "schema_version": 1,
        "bundle": reference["sha256"],
        "purpose": bundle.purpose,
        "summary": summary,
        "files": files,
        "workspace": workspace,
        **({"session_id": session["session_id"]} if session is not None else {}),
        "execution": execution,
    }


__all__ = [
    "OVERRIDE_REFUSED",
    "BundleImporter",
    "applied_overrides",
    "load_bundle",
    "load_class",
    "package_of",
    "resolve_override",
    "run_code",
]
