# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""QA pass 2: the fit ladder with knowledge evidence (Ladder.unsupported, ladder_evidence)."""

import pytest
import yaml

from khai.core.cv.knowledge import load_registry
from khai.core.cv.vocab import FitAction
from khai.core.errors import KhaiError
from khai.harness.cv.runner.gears.model_gear.decisions.ladder import (
    Ladder,
    bound,
    first_rung,
    ladder_evidence,
    recommend,
)

KPI = {
    "objectives": [{"task": "t", "metric": "m", "direction": "maximize", "target": 0.5}],
    "guards": [{"task": "system", "metric": "latency_ms", "max": 40}],
}


def rung(action, m=0.9, latency=60):
    return {"action": action, "metrics": {"m": m}, "measured": {"latency_ms": latency}}


def test_fp16_unsupported_starts_at_int8_with_the_evidence():
    advice = recommend([], Ladder(KPI, unsupported={FitAction.FP16: "f16"}))
    assert advice.action == FitAction.INT8 and "f16" in advice.reason


def test_both_precisions_unsupported_go_to_mixed_precision():
    ladder = Ladder(KPI, unsupported={FitAction.FP16: "a", FitAction.INT8: "b"})
    advice = recommend([], ladder)
    assert advice.action == FitAction.MIXED_PRECISION and "a" in advice.reason and "b" in advice.reason


def test_unsupported_and_disallowed_rungs_together_fall_to_the_student():
    ladder = Ladder(
        KPI,
        allowed=(FitAction.FP16, FitAction.INT8, FitAction.STUDENT, FitAction.STOP),
        unsupported={FitAction.INT8: "i8"},
    )
    assert recommend([rung("fp16")], ladder).action == FitAction.STUDENT


def test_an_unsupported_rung_the_plan_does_not_allow_is_not_reported():
    ladder = Ladder(
        KPI, allowed=(FitAction.FP16, FitAction.QKD, FitAction.STOP), unsupported={FitAction.INT8: "i8"}
    )
    advice = recommend([rung("fp16")], ladder)
    assert advice.action == FitAction.QKD


def test_bound_refuses_an_answer_naming_an_unsupported_rung():
    """Astra may answer `int8` after fp16; the knowledge says int8 is unsupported for the model."""
    ladder = Ladder(KPI, unsupported={FitAction.INT8: "i8"})
    with pytest.raises(KhaiError):
        bound([rung("fp16")], ladder, {"schema_version": 1, "action": "int8", "rationale": "try"})


def test_first_rung_does_not_start_a_student_on_an_unsupported_fp16():
    ladder = Ladder(KPI, unsupported={FitAction.FP16: "f16"})
    advice = first_rung({"schema_version": 1, "qkd": False}, ladder)
    assert advice.action != FitAction.FP16, advice


def test_a_supported_site_fact_overrides_an_unsupported_shipped_one(tmp_path):
    """A site layer that re-verified int8 (supported: true, its own id) should win over the shipped
    'unsupported' fact for the same model/runtime/precision."""
    (tmp_path / "site.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "deploy_support": [
                    {
                        "id": "site_siglip2_int8_ok",
                        "model": "siglip2-pas",
                        "runtime": "trt",
                        "precision": "int8",
                        "platform": "any GPU",
                        "supported": True,
                        "source": {"kind": "experiment", "ref": "site run"},
                        "verified_at": "2026-12-09",
                        "verified_by": "site",
                    }
                ],
            }
        )
    )
    assert ladder_evidence(load_registry(tmp_path), "siglip2-pas") == {}


def test_ladder_evidence_ignores_other_runtimes_and_fp32(tmp_path):
    entries = [
        {
            "id": f"qa_{precision}_{runtime}",
            "model": "qa-model",
            "runtime": runtime,
            "precision": precision,
            "platform": "any GPU",
            "supported": False,
            "source": {"kind": "experiment", "ref": "r"},
            "verified_at": "2026-12-09",
            "verified_by": "qa",
        }
        for runtime, precision in (("ort", "int8"), ("trt", "fp32"), ("trt", "fp16"))
    ]
    (tmp_path / "s.yaml").write_text(yaml.safe_dump({"schema_version": 1, "deploy_support": entries}))
    assert ladder_evidence(load_registry(tmp_path), "qa-model") == {FitAction.FP16: "qa_fp16_trt"}
