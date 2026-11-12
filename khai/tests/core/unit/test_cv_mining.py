# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared mining contracts validate portable data without importing worker frameworks."""

import json
import subprocess
import sys

import pytest
from jsonschema import Draft202012Validator

from khai.core.cv.config import load_model
from khai.core.cv.config.models.siglip2.mining import SigLIP2PromptBank
from khai.core.cv.defaults import load, method_params
from khai.core.cv.schema.methods.mining import HybridMiningParams, UncertaintyPolicy
from khai.core.cv.schema.mining import Exclusions, ImageMiningRequest, MiningResult, PredictionEvidence
from khai.core.cv.vocab import Method, Module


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


def test_prompt_configuration_is_optional_and_independent():
    """Plain SigLIP2 and PAS share a nullable prompt bank without affecting normal operations."""
    bank = {
        "groups": [
            {"name": "color", "concepts": {"red": ["red", "red"], "blue": ["blue"]}, "semantics": "exclusive"}
        ],
        "uncertainty": {
            "temperature": 1.0,
            "entropy_weight": 0.5,
            "margin_weight": 0.5,
            "disagreement_weight": 0.0,
        },
        "view_names": [],
    }
    for model_id in ("siglip2", "siglip2-pas"):
        assert load_model(model_id)["mining"]["prompts"] is None
        configured = load_model(model_id, {"mining": {"prompts": bank}})
        parsed = SigLIP2PromptBank.parse(configured["mining"]["prompts"])
        assert parsed.groups[0].concepts["red"] == ["red"]
    with pytest.raises(ValueError, match="measured views"):
        SigLIP2PromptBank.parse(
            bank
            | {
                "uncertainty": dict(
                    temperature=1.0, entropy_weight=0.0, margin_weight=0.0, disagreement_weight=1.0
                )
            }
        )
    with pytest.raises(ValueError, match="sum to one"):
        UncertaintyPolicy.parse(
            dict(temperature=1.0, entropy_weight=1.0, margin_weight=1.0, disagreement_weight=0.0)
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
class RejectWorkers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = {'numpy', 'torch', 'transformers', 'khai.cv', 'khai.harness'}
        if any(fullname == name or fullname.startswith(name + '.') for name in blocked):
            raise AssertionError(fullname)
sys.meta_path.insert(0, RejectWorkers())
from khai.core.cv.schema.mining import MiningResult
from khai.core.cv.config import model_recipe
for name in ('siglip2', 'siglip2-pas'):
    assert model_recipe(name)['defaults']['mining']['prompts'] is None
"""
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)
