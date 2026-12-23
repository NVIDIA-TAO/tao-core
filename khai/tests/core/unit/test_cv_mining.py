# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared mining contracts validate portable data without importing worker frameworks."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from khai.core.cv.defaults import load
from khai.core.cv.resolved import method_choice, methods_table
from khai.core.cv.schema.mining import Exclusions, HybridMiningParams, PredictionEvidence

FIXTURES_ROOT = Path(__file__).resolve().parents[1] / "fixtures"
METHODS = {
    "mining.hybrid_mining": json.loads(
        (FIXTURES_ROOT / "methods" / "mining.hybrid_mining.json").read_text()
    )
}


def test_method_defaults_preserve_knn_and_validate_hybrid():
    """The new opt-in strategy has complete params without changing the existing default."""
    assert methods_table(load())["mining"]["default"] == "knn_embedding"
    values = method_choice(load(), "mining", {"method": {"name": "hybrid_mining"}}, methods=METHODS)["params"]
    HybridMiningParams.check(values)
    Draft202012Validator(HybridMiningParams.model_json_schema()).validate(values)
    with pytest.raises(ValueError):
        HybridMiningParams.check({"max_samples": 10})
    HybridMiningParams.check({**values, "max_samples": None, "exploration_fraction": 0})
    with pytest.raises(ValueError, match="needs max_samples"):
        HybridMiningParams.check({**values, "max_samples": None, "exploration_fraction": 0.3})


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
    values = method_choice(load(), "mining", {"method": {"name": "hybrid_mining"}}, methods=METHODS)["params"]
    with pytest.raises(ValueError):
        HybridMiningParams.check(values | change)


def test_shared_records_reject_bad_evidence_and_exclusions():
    """The shared evidence and exclusions reject non-finite scores, bad identities and unknown keys."""
    evidence = dict(
        uncertainty=0.8, model_id="weights:v1", context_id="prompts:v1", diagnostics={"entropy": 0.8}
    )
    assert PredictionEvidence.parse(evidence).model_dump(mode="json") == evidence
    for changed in ({"uncertainty": float("inf")}, {"model_id": " spaced "}, {"context_id": ""}):
        with pytest.raises(ValueError):
            PredictionEvidence.parse(evidence | changed)
    with pytest.raises(ValueError):
        Exclusions.parse({"content_sha256s": ["bad"]})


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
from khai.core.cv.schema.mining import MiningScores
from khai.core.cv.config import ConfigSpec, installed, model_recipe
with installed(ConfigSpec(name='test', models='test_models')):
    defaults = model_recipe('probe-model')['defaults']
    assert defaults['seed'] == 9 and defaults['options']['strength'] == 0.75
"""
    subprocess.run(
        [sys.executable, "-c", script, str(FIXTURES_ROOT)], check=True, capture_output=True, text=True
    )
