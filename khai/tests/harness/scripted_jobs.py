# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A scripted compute backend for the default tier: every submitted Job succeeds at once with the
result document a script gives its operation, so a workflow runs end to end with no image. A
``decide`` Job is answered by the script of its component (``DecideRequest`` in, ``DecideResult``
out), else by the gear's recorded answer to exactly that request (``recorded_decides.answer``) —
what the gear's image returned — and every request is kept for the test to read (``requests``,
``decides``).
"""

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from recorded_decides import answer as recorded_answer

from khai.core.cv.container import JobState, JobStatus
from khai.harness.cv.runner.operations import job_id

DECIDE = "decide"
Script = Callable[[Mapping[str, Any]], Any]  # a Job's request -> its result document, or an Answer
OUTPUT_URI = "file:///khai-scripted/outputs/{name}"  # a location hint: the cache finds it by digest


@dataclass(frozen=True)
class Output:
    """One file a scripted Job writes beside its report: its bytes and artifact schema."""

    data: bytes
    schema: str

    def reference(self, name: str) -> dict[str, str]:
        """The artifact reference the Job's report names the file by."""
        digest = hashlib.sha256(self.data).hexdigest()
        return {"uri": OUTPUT_URI.format(name=name), "sha256": digest, "schema": self.schema}


@dataclass(frozen=True)
class Answer:
    """What a scripted Job answers: its result document and the files the document references
    (file name -> ``Output``), which the client copies into the cache with the report.
    """

    document: Any
    files: Mapping[str, Output] = field(default_factory=dict)


def _entry(name: str, output: Output) -> dict[str, Any]:
    """The manifest entry of one output file."""
    digest = hashlib.sha256(output.data).hexdigest()
    return {"path": name, "sha256": digest, "schema": output.schema, "size": len(output.data)}


@dataclass
class ScriptedJobs:
    """The backend: ``reports`` answers a Job by its operation (the Job request -> the result
    document; an operation without a script answers ``{}``), ``decisions`` answers a ``decide``
    Job by its component (the ``DecideRequest`` -> the ``DecideResult``); a component without a
    script gets the gear's recorded answer. A script that writes files returns an ``Answer``.
    ``store``: the run's object store (needed only while recording decides, for the run context
    a request names).
    """

    root: Path
    decisions: Mapping[str, Script] = field(default_factory=dict)
    reports: Mapping[str, Script] = field(default_factory=dict)
    requests: list = field(default_factory=list)
    store: Any = None

    def submit(self, request, control=None):
        """Write the outputs the worker would have written: the report, ``result.json`` and
        ``manifest.json``.
        """
        self.requests.append(request)
        outputs = self.outputs(request)
        outputs.mkdir(parents=True, exist_ok=True)
        payload = request["payload"]
        result = {
            "contract_version": 1,
            "operation": request["operation"],
            "model": payload.get("model", ""),
            "task_profile": "",
            "status": "succeeded",
            "report": "report.json",
        }
        answer = self._answer(request)
        files = {
            **answer.files,
            "report.json": Output(json.dumps(answer.document).encode(), "json"),
            "result.json": Output(json.dumps(result).encode(), "json"),
        }
        manifest = {"files": [_entry(name, output) for name, output in files.items()]}
        files["manifest.json"] = Output(json.dumps(manifest).encode(), "json")
        for name, output in files.items():
            (outputs / name).write_bytes(output.data)

    def _answer(self, request) -> Answer:
        """What the Job answers: its component's decision (scripted, else recorded), else its
        operation's script."""
        if request["operation"] == DECIDE:
            decide = request["payload"]["options"]

            def fallback(request):
                return recorded_answer(request, self.store)

            return Answer(self.decisions.get(decide["component"], fallback)(decide))
        script = self.reports.get(request["operation"])
        answered = script(request) if script is not None else {}
        return answered if isinstance(answered, Answer) else Answer(answered)

    @property
    def decides(self) -> list[dict[str, Any]]:
        """The ``DecideRequest`` of every ``decide`` Job submitted, in order."""
        return [
            request["payload"]["options"] for request in self.requests if request["operation"] == DECIDE
        ]

    def status(self, request):
        """Succeeded for a submitted Job; unknown otherwise."""
        done = {job_id(record) for record in self.requests}
        return JobStatus(JobState.SUCCEEDED) if job_id(request) in done else None

    def cancel(self, request):
        """Nothing runs: a submitted Job has already ended."""

    def stage(self, request, files):
        """Nothing is staged: the scripts read no file."""

    def outputs(self, request) -> Path:
        """Where the Job's outputs are."""
        return Path(self.root) / "job-outputs" / job_id(request)


def dataset_reference(root: Path, role: str) -> dict[str, str]:
    """A snapshot reference for ``role``: a real bundle manifest and its files in the artifact
    cache's reach (the scripted backend answers the Jobs that would read their content).
    """
    folder = Path(root) / "data" / role
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "annotations.jsonl"
    manifest_path.write_text('{"samples": []}\n')
    files = {"annotations.jsonl": _reference(manifest_path, "jsonl")}
    bundle_path = folder / "bundle.json"
    bundle_path.write_text(json.dumps({"manifest": "annotations.jsonl", "files": files}))
    return _reference(bundle_path, "dataset")


def _reference(path: Path, schema: str) -> dict[str, str]:
    """The artifact reference of the file at ``path``."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"uri": f"file://{path}", "sha256": digest, "schema": schema}
