# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared mining contracts validate portable data without importing worker frameworks."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from khai.core.cv.defaults import load, method_params, with_methods
from khai.core.cv.schema.methods.mining import HybridMiningParams
from khai.core.cv.schema.mining import Exclusions, ImageMiningRequest, MiningResult, PredictionEvidence
from khai.core.cv.vocab import Method, Module

FIXTURES_ROOT = Path(__file__).resolve().parents[1] / "fixtures"


def test_method_defaults_preserve_knn_and_validate_hybrid():
    """The new opt-in strategy has complete params without changing the existing default."""
    assert load()["methods"]["mining"]["default"] == Method.KNN_EMBEDDING
    values = method_params(Module.MINING, Method.HYBRID_MINING)
    HybridMiningParams.check(values)
    Draft202012Validator(HybridMiningParams.model_json_schema()).validate(values)
    with pytest.raises(ValueError):
        HybridMiningParams.check({"max_samples": 10})


@pytest.mark.parametrize(
    "change",
    [
        {"max_samples": True},
        {"chunk_size": 0},
        {"exploration_fraction": 1.1},
        {"min_similarity": float("nan")},
        {"duplicate_similarity": float("inf")},
        {"hard_min_similarity": 0.9},
        {"duplicate_similarity": 0.7},
        {"unknown": 1},
    ],
)
def test_invalid_hybrid_policy(change):
    """Types, finite bounds and cross-field ordering are checked by core."""
    values = method_params(Module.MINING, Method.HYBRID_MINING)
    with pytest.raises(ValueError):
        HybridMiningParams.check(values | change)


def test_a_requested_min_similarity_lowers_the_default_floor():
    """A request's min_similarity below the default floor lowers the floor; a requested floor is kept."""
    floor = method_params(Module.MINING, Method.HYBRID_MINING)["hard_min_similarity"]
    lowered = method_params(Module.MINING, Method.HYBRID_MINING, {"min_similarity": floor - 0.4})
    assert lowered["hard_min_similarity"] == lowered["min_similarity"] == floor - 0.4
    above = method_params(Module.MINING, Method.HYBRID_MINING, {"min_similarity": floor + 0.1})
    assert above["hard_min_similarity"] == floor
    methods = {Module.MINING: {"name": Method.HYBRID_MINING, "params": {"min_similarity": floor - 0.4}}}
    assert with_methods(load(), methods)["methods"]["mining"]["hybrid_mining"]["hard_min_similarity"] == floor - 0.4
    with pytest.raises(ValueError):
        method_params(
            Module.MINING, Method.HYBRID_MINING, {"min_similarity": floor - 0.4, "hard_min_similarity": floor}
        )


def test_records_roundtrip_and_reject_unsupported_versions_and_bad_identities():
    """Shared payloads remain JSON-safe, validate evidence ownership and reject unknown versions."""
    evidence = dict(
        uncertainty=0.8, model_id="weights:v1", context_id="prompts:v1", diagnostics={"entropy": 0.8}
    )
    record = dict(
        schema_version=1,
        matches=[
            dict(
                sample_id="a",
                reason="uncertainty_exploration",
                acquisition_score=0.8,
                uncertainty=0.8,
                novelty=0.5,
            )
        ],
        summary={"selected": 1},
        evidence={"a": evidence},
    )
    assert json.loads(MiningResult.parse(record).model_dump_json())["evidence"]["a"] == evidence
    with pytest.raises(ValueError):
        MiningResult.parse(record | {"schema_version": 2})
    with pytest.raises(ValueError, match="selected"):
        MiningResult.parse(record | {"evidence": {"other": evidence}})
    for changed in ({"uncertainty": float("inf")}, {"model_id": " spaced "}, {"context_id": ""}):
        with pytest.raises(ValueError):
            PredictionEvidence.parse(evidence | changed)
    with pytest.raises(ValueError):
        Exclusions.parse({"content_sha256s": ["bad"]})
    request = ImageMiningRequest.parse(
        {
            "schema_version": 1,
            "pool": [{"identity": {"sample_id": "a"}, "path": "/staged/a.png"}],
            "failure_queries": [],
        }
    )
    assert request.model_dump(mode="json")["pool"][0]["path"] == "/staged/a.png"


def test_contract_imports_need_no_numpy_model_or_worker_runtime():
    """Hosts can load schemas and recipes with only khai.core dependencies installed."""
    script = """
import importlib.abc
import sys
sys.path.insert(0, sys.argv[1])
class RejectWorkers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        parts = fullname.split('.')
        top2 = '.'.join(parts[:2])
        if parts[0] in {'numpy', 'torch', 'transformers'} or top2 in {'khai.op', 'khai.harness'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, RejectWorkers())
from khai.core.cv.schema.mining import MiningResult
from khai.core.cv.config import ConfigSpec, installed, model_recipe
with installed(ConfigSpec(name='test', models='test_models')):
    defaults = model_recipe('probe-model')['defaults']
    assert defaults['seed'] == 9 and defaults['options']['strength'] == 0.75
"""
    subprocess.run(
        [sys.executable, "-c", script, str(FIXTURES_ROOT)], check=True, capture_output=True, text=True
    )
