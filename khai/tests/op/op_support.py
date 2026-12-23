# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared CPU fixtures for the pack suites.

The fake Mask Grounding DINO pack keeps the real manifest, khai-op runner and referring task (data format,
scoring, gap analysis); only the network is a CPU double. A checkpoint is JSON: ``generation`` 0 predicts a
single pixel (IoU 0 on every fixture annotation); each training run bumps the generation, and a trained
checkpoint predicts the annotation exactly (IoU 1) unless ``learns`` is false. The decision values a Job
carries come from ``khai.core.cv.resolved``, exactly as the host resolves them.
"""
from describe_fixtures import declarations as fixture_declarations
from describe_fixtures import methods as fixture_methods

from khai.core.cv.defaults import load
from khai.core.cv.resolved import job_values as resolve_job_values
from khai.core.cv.workflows.declarations import installed
from khai.core.validation import validate_json
from khai.op import registry
from khai.op.resolved import _DECLARED_PARAMS, Resolved


class _ContractParams:
    """A params model for a method whose contract exists only as a describe fixture's JSON schema
    (no gear package registered its ``Method`` class): validates against that schema."""

    __slots__ = ("_schema",)

    def __init__(self, schema):
        self._schema = schema

    def check(self, value, path):
        try:
            validate_json(value, self._schema)
        except Exception as error:
            raise ValueError(f"{path}: {error}") from error
        return dict(value)


def _install_fixture_contracts() -> None:
    """The fixture methods' params contracts as ``_DECLARED_PARAMS`` entries — what registered
    ``Method`` classes provide in a gear install (``setdefault``: a real registration wins)."""
    for key, contract in fixture_methods().items():
        module_name, _, name = key.partition(".")
        _DECLARED_PARAMS.setdefault(
            (module_name, name), _ContractParams(contract["schema"])
        )


def job_values(overrides=None):
    """Every decision value a Job may carry, resolved from the CV defaults and the methods'
    contracts: the describe fixtures' ``capabilities.methods`` (what the host's ``Offers.methods()``
    reports — the gear-free source) joined with the test-registered ones (``registry.contracts()``,
    what an installed stack plug-in adds): ``{options, scoring}``."""
    _install_fixture_contracts()
    contracts = {**fixture_methods(), **registry.contracts()}
    with installed(fixture_declarations()):
        return resolve_job_values(load(overrides), methods=contracts)


def resolved(overrides=None):
    """``job_values`` as the worker reads them (``khai.op.resolved.Resolved``)."""
    return Resolved.of(job_values(overrides))


def with_job_values(job, overrides=None):
    """A native PackJob with the decision values a host resolves (``job_values``) merged into its options / scoring."""
    values = job_values(overrides)
    return {**job, "options": {**values["options"], **(job.get("options") or {})},
            "scoring": {**values["scoring"], **(job.get("scoring") or {})}}
