# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record once, replay gear-free: the one answer of every ``decide`` Job a default-tier test sends
(a step's layout, a decision point, a workflow's result).

**Replay** (the default). ``answer(decide)`` looks the request up by its content in the recorded
files (``cv/fixtures/decides/<gear>.json``) and returns the gear's recorded result. A request no
file records fails the test (``AssertionError`` naming the component and its fixture file): there
is no fallback answer and no approximate match, so a replay also shows that the engine sends
exactly the requests the gear answered.

**Record** (``KHAI_RECORD_DECIDES=1``, only where the gear packages are installed). The answer is
computed by the gear's own registered decision through tao-khai's operation runtime
(``khai.op.decisions.decide`` on the tables the installed ``khai.stacks`` plug-ins fill: no test
imports a gear package) and written to the file of the gear that declares the component when
the process exits. A file a recording touches is written from scratch, so record with the whole
harness suite; a file states the commit of each gear repository it was recorded from. One command,
from ``khai/`` (``P``: the folder that holds the five worktrees; the last path entry carries the
hpo stack's entry point, which is not installed):

    G=$P/tao-pytorch:$P/tao-data-services:$P/tao-deploy:$P/tao-automl:$P/tao-automl/khai_automl
    KHAI_RECORD_DECIDES=1 PYTHONPATH=$P/tao-khai:$G \\
        $P/venv-khai/bin/python -m pytest tests/harness -q -p no:cacheprovider

**A record** is ``{"request", "result"}``: the ``DecideRequest`` (``component``, ``point``,
``input``, ``answer``, ``ask``: a parked decision and its answered repeat are two requests) and
the ``DecideResult``, both with what differs from run to run written as tokens (``Artifacts``): an
artifact reference is ``{"artifact": <schema>, "number": <n>}``, a text that names an artifact's
digest ``artifact:<n>`` followed by what follows the digest. ``<n>`` numbers the request's
artifacts in the order it names them, so two requests match only when they name the same
artifacts in the same places. A replayed result gets the live request's references and texts
back in place of its tokens.

A file is ``{"recorded_from": {<repository>: <commit>}, "records": [...]}``, the same shape for
every gear. A request the gear refuses (its decision raises) is not recorded: the error passes
through while recording, and the replay fails it as a request without an answer. A request's
``context`` stays literal: the run-context sha256 is content-addressed already, and it is exactly
what distinguishes two runs whose requests differ only inside the moved fields.
"""

import atexit
import inspect
import json
import os
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from khai.core.cv.config.spec import plugin_specs
from khai.core.cv.schema.decisions import DecideRequest
from khai.core.cv.validation import canonical_json
from khai.core.cv.vocab import ArtifactSchema
from khai.core.cv.workflows.declarations import declarations
from khai.harness.cv.runner.cache import is_reference
from khai.op import plugins
from khai.op.decisions import Decision, decide

RECORD_ENV = "KHAI_RECORD_DECIDES"
DECIDES = Path(__file__).resolve().parent / "cv" / "fixtures" / "decides"
ARTIFACT, NUMBER = "artifact", "number"  # a reference token's keys
REFERENCE = "reference:{}"  # the ``Artifacts.live`` key of a reference token
UNDECLARED = "undeclared"  # the file of a component no installed document declares
_DIGEST = re.compile(r"[0-9a-f]{64}")


def recording() -> bool:
    """Whether this process records the gears' answers instead of replaying them."""
    return bool(os.environ.get(RECORD_ENV, "").strip())


# --- tokens: what differs from run to run ---------------------------------------------------------


def _digests(value: Any) -> set[str]:
    """The sha256 of every artifact reference in ``value``."""
    if is_reference(value):
        return {value["sha256"]}
    children = value.values() if isinstance(value, Mapping) else value if isinstance(value, list) else ()
    return set().union(*(_digests(child) for child in children))


@dataclass
class Artifacts:
    """The artifacts of one decide request: ``numbers`` (sha256 -> its number, in the order the
    request names them: as a reference, or as a digest inside a text such as a file URI) and
    ``live`` (token -> the live reference or text it stands for).
    """

    numbers: dict[str, int] = field(default_factory=dict)
    live: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def of(cls, request: Any) -> "Artifacts":
        """The request's artifacts numbered: references in key order first; a mapping entry keyed
        by a digest (a document by its sha256) is read after the references that name it, by its
        artifact's number.
        """
        artifacts, digests, keyed = cls(), _digests(request), {}
        artifacts._number(request, digests, keyed)
        while keyed:
            known = [digest for digest in keyed if digest in artifacts.numbers]
            digest = min(known, key=artifacts.numbers.__getitem__) if known else min(keyed)
            artifacts.numbers.setdefault(digest, len(artifacts.numbers))
            artifacts._number(keyed.pop(digest), digests, keyed)
        return artifacts

    def _number(self, value: Any, digests: set[str], keyed: dict[str, Any]) -> None:
        """Number the references of ``value``; entries keyed by a digest go to ``keyed``."""
        if is_reference(value):
            self.numbers.setdefault(value["sha256"], len(self.numbers))
        elif isinstance(value, Mapping):
            for key in sorted(value):
                if key in digests:
                    keyed[key] = value[key]
                else:
                    self._number(value[key], digests, keyed)
        elif isinstance(value, list):
            for item in value:
                self._number(item, digests, keyed)
        elif isinstance(value, str):
            for digest in _DIGEST.findall(value):
                self.numbers.setdefault(digest, len(self.numbers))

    def _text(self, text: str) -> str:
        """``text`` with the first artifact digest it names as a token: ``artifact:<n>`` then
        what follows the digest (what precedes it is a location, different on every run)."""
        found = _DIGEST.search(text)
        if found is None or found.group() not in self.numbers:
            return text
        token = f"{ARTIFACT}:{self.numbers[found.group()]}{text[found.end():]}"
        self.live.setdefault(token, text)
        return token

    def tokens(self, value: Any) -> Any:
        """``value`` with every numbered reference and digest-naming text replaced by its token."""
        if is_reference(value) and value["sha256"] in self.numbers:
            number = self.numbers[value["sha256"]]
            self.live.setdefault(REFERENCE.format(number), value)
            self._text(value["uri"])  # a result may name the artifact by its location alone
            return {ARTIFACT: value["schema"], NUMBER: number}
        if isinstance(value, Mapping):
            return {self._text(key): self.tokens(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.tokens(item) for item in value]
        return self._text(value) if isinstance(value, str) else value

    def restored(self, value: Any) -> Any:
        """A recorded ``value`` with the live request's references and texts in place of its
        tokens; ``AssertionError`` for a token the request does not name."""
        if isinstance(value, Mapping) and set(value) == {ARTIFACT, NUMBER}:
            return self._live(REFERENCE.format(value[NUMBER]))
        if isinstance(value, Mapping):
            return {self._restored_text(key): self.restored(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.restored(item) for item in value]
        return self._restored_text(value) if isinstance(value, str) else value

    def _restored_text(self, text: str) -> str:
        return self.live.get(text, text)

    def _live(self, token: str) -> Any:
        if token not in self.live:
            raise AssertionError(f"The recorded result names {token}, which the request does not carry")
        return self.live[token]


# --- the recorded files ---------------------------------------------------------------------------


def gear_of(component: str) -> str:
    """The installed gear document that declares decision ``component`` (as a component, a
    decision point's component or a step type's layout): the name of its fixture file."""
    for name, entry in declarations().gears.items():
        points = {described.component for described in entry.decisions.values()}
        layouts = {step.get("layout") for step in entry.steps.values()}
        if component in entry.components or component in points | layouts:
            return name
    return UNDECLARED


def fixture(gear: str) -> Path:
    """The recorded file of ``gear``."""
    return DECIDES / f"{gear}.json"


@cache
def _recorded() -> dict[str, dict[str, Any]]:
    """Every recorded request (its canonical JSON) -> its record, from every file."""
    records = {}
    for path in sorted(DECIDES.glob("*.json")):
        for record in json.loads(path.read_text())["records"]:
            records[canonical_json(record["request"])] = record
    return records


def _missing(request: Mapping[str, Any]) -> AssertionError:
    """The failure of a request no file records, naming its component and fixture file."""
    path = fixture(gear_of(request["component"]))
    return AssertionError(
        f"No recorded answer for this decide request of {request['component']} in "
        f"{path.relative_to(DECIDES.parents[4])}: record the gears' answers again "
        f"({RECORD_ENV}=1, see tests/harness/recorded_decides.py)"
    )


# --- recording ------------------------------------------------------------------------------------

_NEW: dict[str, dict[str, Any]] = {}  # gear -> {canonical request: record}, this process's


@cache
def _gear_rules() -> dict[str, Decision]:
    """The decisions the installed ``khai.stacks`` plug-ins register. Their configuration
    declarations are dropped again: a recording test keeps the catalog its fixtures install."""
    tables = dict(plugins.registries().decisions)
    plugin_specs(())
    return tables


def _commit(rule: Decision) -> tuple[str, str]:
    """``(repository, commit)`` of the checkout that holds ``rule``'s function."""
    folder = Path(inspect.getsourcefile(rule.decide)).parent

    def git(*arguments: str) -> str:
        command = ["git", "-C", str(folder), *arguments]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()

    return Path(git("rev-parse", "--show-toplevel")).name, git("rev-parse", "HEAD")


def _save() -> None:
    """Write this process's records, one file per gear (from scratch: see the module)."""
    for gear, records in _NEW.items():
        components = {record["request"]["component"] for record in records.values()}
        commits = dict(sorted(_commit(_gear_rules()[component]) for component in components))
        ordered = [records[key] for key in sorted(records)]
        document = {"recorded_from": commits, "records": ordered}
        fixture(gear).parent.mkdir(parents=True, exist_ok=True)
        fixture(gear).write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")


def _contexts(request: Mapping[str, Any], store: Any) -> dict[str, Any]:
    """The run-context documents ``request`` names (``context.sha256``), read from the run's
    object ``store`` while recording; the request keeps them as ``{$context:}`` markers.
    """
    named = (request.get("context") or {}).get("sha256")
    if named is None:
        return {}
    if store is None:
        raise AssertionError(
            "this decide request names a run context; answer() needs the run's object store "
            "to read it while recording"
        )
    held = store.held(named, ArtifactSchema.RUN_CONTEXT.value)
    if held is None:
        raise AssertionError(f"the run context {named} is not in the run's object store")
    return {named: store.read_json(held)}


def _record(request: Mapping[str, Any], artifacts: Artifacts, tokenized: Any, store: Any) -> dict[str, Any]:
    """The gear's own answer to the live ``request``, kept as a record of its gear's file."""
    if not _NEW:
        atexit.register(_save)
    record = {"request": tokenized}
    # tokens of the result on the request's numbers alone: what a replay can give back
    record["result"] = Artifacts(dict(artifacts.numbers)).tokens(
        decide(request, _gear_rules(), _contexts(request, store))
    )
    _NEW.setdefault(gear_of(request["component"]), {})[canonical_json(record["request"])] = record
    return record


def _tokenized(request: Mapping[str, Any], artifacts: Artifacts) -> Any:
    """The request's token form for matching: every artifact reference and digest-naming text as
    its token — but ``context`` literal, since the RunContext document is content-addressed: its
    sha256 is exactly what distinguishes two runs whose requests differ only in context members.
    """
    context = request.get("context")
    tokenized = artifacts.tokens({key: value for key, value in request.items() if key != "context"})
    if context is not None:
        tokenized["context"] = dict(context)
    return tokenized


# --- the one entry point --------------------------------------------------------------------------


def answer(decide_request: Mapping[str, Any], store: Any = None) -> Any:
    """The gear's result of ``decide_request`` (a ``DecideRequest``): recorded now in record mode,
    else replayed; ``AssertionError`` for a request no file records. ``store``: the run's object
    store — needed only while recording, to read the run context a request names by ``context``.
    """
    parsed = DecideRequest.parse(decide_request, "decide request")
    request = json.loads(canonical_json(parsed.model_dump(mode="json")))
    artifacts = Artifacts.of(request)
    tokenized = _tokenized(request, artifacts)
    if recording():
        record = _record(request, artifacts, tokenized, store)
    else:
        record = _recorded().get(canonical_json(tokenized))
    if record is None:
        raise _missing(request)
    return artifacts.restored(record["result"])


@dataclass(frozen=True)
class RecordedDecisions:
    """The decide Jobs of a graph being built (``RevisionOperations.decisions()``), answered by
    ``answer`` with no Job. ``store`` is the run's object store (needed only while recording,
    for the run context a request names)."""

    store: Any = None

    def decide(self, request: Mapping[str, Any], step_id: str, inputs: tuple = ()) -> Any:
        """The gear's result of ``request`` (``step_id`` and ``inputs`` name the Job only)."""
        return answer(request, self.store)
