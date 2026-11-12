# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The planning envelopes: TaskSpec, CatalogQuery, Candidate, Capabilities, DatasetProfile, Issue and
FeasibilityReport.

The khai.core component map reserves TaskSpec, CatalogQuery and Candidate in ``cv/``; the other envelopes are
the answers that go with them. They are documents like the rest of khai.core.cv (strict, frozen, unknown
fields rejected; ``Model.parse`` / ``Model.check`` for plain JSON). The confirmed CV request travels inside
``TaskSpec.payload`` with its ``payload_type`` (``khai.core.cv.payloads``). The CV agent's loop asks the
harness planner (``khai.harness.cv.planner``), whose top-K selection ranks ``Candidate`` rows.
"""

from typing import Annotated, Any, Optional

from pydantic import Field, model_validator

from khai.core.cv.document import Document
from khai.core.cv.vocab import Severity

Text = Annotated[str, Field(min_length=1)]
Count = Annotated[int, Field(ge=0)]
Positive = Annotated[int, Field(ge=1)]


class TaskSpec(Document):
    """The confirmed, structured task a CV plan is made from.

    ``spec_id`` identifies this specification (a UserRequest's ``task_id`` names a workflow thread instead).
    ``target`` names an execution target the application configures; ``None`` uses its default.
    """

    spec_id: Text
    payload_type: Text
    payload: dict[str, Any]
    revision: Positive = 1
    target: Optional[Text] = None


class CatalogQuery(Document):
    """Exact catalog filters (task, model, capability, metric, workflow) and paging. ``limit`` is the page
    size; ``None`` leaves it to the catalog.
    """

    filters: dict[str, Any] = {}
    limit: Optional[Positive] = None
    cursor: Optional[Text] = None


class Candidate(Document):
    """A runnable variant (``candidate_id``; the harness planner uses the site binding id) of a model
    ``family``: selection keeps the best of each family before any second variant. ``details``: the
    catalog row and the selection's rank and reasons.
    """

    candidate_id: Text
    family: Text
    details: dict[str, Any] = {}


class Capabilities(Document):
    """What the CV domain supports from its pinned catalog release; agents build TaskSpec vocabulary
    from it.
    """

    domain: Text
    release: Text
    tasks: tuple[Text, ...] = ()
    workflows: tuple[Text, ...] = ()
    dataset_roles: tuple[Text, ...] = ()
    details: dict[str, Any] = {}


class Issue(Document):
    """One reported problem; ``path`` names the offending field (dotted) when there is one. An ``error``
    blocks (``FeasibilityReport.ok``), a ``warning`` does not.
    """

    code: Text
    message: Text
    severity: Severity = Severity.ERROR
    path: Optional[Text] = None


class DatasetProfile(Document):
    """Dataset metadata without GPU work: reachability, format, counts, classes and manifest digest.

    For sealed data only counts and classes are reported. ``transfer_mode`` is ``vocab.TransferMode``.
    """

    uri: Text
    reachable: bool
    format: Optional[Text] = None
    role: Optional[Text] = None
    manifest_digest: Optional[Text] = None
    sample_count: Count = 0
    classes: tuple[Text, ...] = ()
    size_bytes: Count = 0
    transfer_mode: Optional[Text] = None
    issues: tuple[Issue, ...] = ()
    details: dict[str, Any] = {}


class FeasibilityReport(Document):
    """A feasibility check's answer: its issues, reported instead of raised; ``ok`` exactly when no issue is
    an error.
    """

    ok: bool
    issues: tuple[Issue, ...] = ()

    @model_validator(mode="after")
    def _ok_matches_issues(self) -> "FeasibilityReport":
        """``ok`` holds exactly when no issue is an error; ``ValueError`` otherwise."""
        if self.ok == any(issue.severity == Severity.ERROR for issue in self.issues):
            raise ValueError("ok holds exactly when no issue is an error")
        return self
