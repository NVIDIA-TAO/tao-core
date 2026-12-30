# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a worker may ask its host for while it runs a Job: only what that Job names.

A worker asks for a signed URL for each object that it moves, or for the parts of a file that goes over the
worker channel, and for the value of each credential that an
operation reads. The host answers for a Job that it sent and that has not ended, and only for the objects
and the names in that Job's own request.
"""

from pathlib import Path
from typing import Protocol

from khai.core.contracts.jobs import JobHandle, JobSpec, TransferDirection
from khai.core.errors import NotFoundError, ValidationError
from khai.integrations.compute.journal import JobJournal, SubmissionState
from khai.integrations.compute.object_url_messages import ObjectAccess, ObjectUrlRequest
from khai.integrations.storage.s3_urls import parse_transfer_url

_NEVER_SENT = (SubmissionState.RESERVED, SubmissionState.REJECTED)


class SentJobs(Protocol):
    """The Jobs that a host has sent to its workers."""

    def running(self, job: JobHandle) -> JobSpec | None:
        """The request of ``job`` when the host has sent it and has not seen it end, else None. It may read
        files: call it off the event loop."""


class JournaledJobs:
    """The Jobs in the journals of a host's controllers. A journal says what was sent also after a restart
    of the host, before the first controller is made again.

    Each path names one Job journal; one that does not exist yet has no Jobs.
    """

    def __init__(self, *paths: Path) -> None:
        self.paths = paths
        self._journals: dict[Path, JobJournal] = {}

    def running(self, job: JobHandle) -> JobSpec | None:
        for path in self.paths:
            journal = self._journals.get(path)
            if journal is None:
                if not path.is_file():
                    continue
                journal = self._journals[path] = JobJournal(path)
            try:
                entry = journal.load(job)
            except NotFoundError:
                continue
            ended = entry.snapshot.state.terminal
            return None if ended or entry.submission_state in _NEVER_SENT else entry.spec
        return None


class MovedObjects:
    """The objects that the transfers of a Job move, by direction."""

    def __init__(self, job: JobSpec) -> None:
        self._named = {
            (transfer.direction, target.text): target
            for transfer in job.transfers
            for target in (parse_transfer_url(transfer.url),)
        }
        self._prefixes = [(way, target) for (way, _), target in self._named.items() if target.is_prefix]

    def require(self, url: str, access: ObjectAccess) -> None:
        """Refuse an object that no transfer moves in the direction that the worker asks for.

        A transfer of a prefix stands for every object below it, and only such a download may be listed.
        """
        asked = parse_transfer_url(url)
        upload = access is ObjectAccess.WRITE
        direction = TransferDirection.UPLOAD if upload else TransferDirection.DOWNLOAD
        if (direction, asked.text) in self._named:
            return
        if not any(way is direction and prefix.covers(asked) for way, prefix in self._prefixes):
            raise ValidationError("object_not_in_job", "No transfer of the Job moves this object")


def require_object(job: JobSpec, request: ObjectUrlRequest) -> None:
    """Refuse a URL of an object that ``job`` does not move (``MovedObjects``)."""
    MovedObjects(job).require(request.url, request.access)


def require_credential(job: JobSpec, name: str) -> None:
    """Refuse a credential that the operation of ``job`` does not name."""
    if job.container is None or name not in job.container.credentials:
        raise ValidationError("credential_not_in_job", f"The Job does not name the credential {name}")
