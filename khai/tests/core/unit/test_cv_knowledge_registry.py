# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The CV knowledge registry: typed, sourced facts shipped with KHAI, plus a site layer."""

from datetime import date

import pytest
import yaml

from khai.core.cv.knowledge import FactKind, load_registry


def test_the_shipped_registry_validates_and_every_entry_is_sourced_and_dated():
    registry = load_registry()
    facts = registry.facts()
    assert facts
    for fact in facts:
        assert fact.layer == "core"
        assert fact.entry["source"]["ref"] and date.fromisoformat(fact.entry["verified_at"])
    assert len({fact.id for fact in facts}) == len(facts)


def test_the_shipped_registry_knows_the_lora_preset_measurement_and_siglip2_pas_licence():
    registry = load_registry()
    benchmark = registry.facts(kind=FactKind.BENCHMARK, model="siglip2-pas")[0].entry
    assert (benchmark["preset"], benchmark["value"], benchmark["baseline"]["value"]) == ("lora", 0.803, 0.741)
    licence = registry.licence("siglip2-pas")
    assert licence["licence_id"] == "Apache-2.0" and licence["commercial_use"] == "yes"
    assert registry.licence("no-such-model") is None


def test_siglip2_tensorrt_int8_is_recorded_as_unsupported():
    registry = load_registry()
    int8 = registry.facts(kind=FactKind.DEPLOY_SUPPORT, model="siglip2-pas", precision="int8")
    assert [fact.entry["supported"] for fact in int8] == [False]


def _site(tmp_path, document):
    (tmp_path / "site.yaml").write_text(yaml.safe_dump({"schema_version": 1, **document}))
    return tmp_path


def _benchmark(**changes):
    return {
        "id": "siglip2_pas_lora_pas_v31",
        "model": "siglip2-pas",
        "preset": "lora",
        "dataset": "site-data",
        "split": "benchmark",
        "metric": "retrieval_map",
        "value": 0.9,
        "conditions": "site run",
        "source": {"kind": "experiment", "ref": "site notes"},
        "verified_at": "2026-12-09",
        "verified_by": "site curator",
        **changes,
    }


def test_a_site_layer_overrides_an_entry_by_id_and_adds_its_own(tmp_path):
    site = _site(tmp_path, {"benchmarks": [_benchmark(), _benchmark(id="site_only", value=0.5)]})
    registry = load_registry(site)
    by_id = {fact.id: fact for fact in registry.facts(kind=FactKind.BENCHMARK)}
    assert (
        by_id["siglip2_pas_lora_pas_v31"].layer == "site"
        and by_id["siglip2_pas_lora_pas_v31"].entry["value"] == 0.9
    )
    assert by_id["site_only"].layer == "site"
    assert registry.digest != load_registry().digest


@pytest.mark.parametrize(
    "document",
    [
        {"benchmarks": [_benchmark(owner="me")]},  # unknown field
        {"benchmarks": [_benchmark(verified_at="yesterday")]},
        {"benchmarks": [_benchmark(), _benchmark()]},  # duplicate id in one layer
        {"benchmarks": [_benchmark(source={"kind": "rumour", "ref": "x"})]},
        {
            "licences": [
                {
                    "id": "x",
                    "model": "m",
                    "licence_id": "Apache 2",
                    "commercial_use": "yes",
                    "source": {"kind": "repo", "ref": "r"},
                    "verified_at": "2026-12-09",
                    "verified_by": "v",
                }
            ]
        },
    ],
)
def test_an_invalid_site_layer_is_refused(tmp_path, document):
    with pytest.raises(ValueError):
        load_registry(_site(tmp_path, document))


def test_a_missing_site_directory_is_refused(tmp_path):
    with pytest.raises(ValueError, match="registry directory"):
        load_registry(tmp_path / "absent")


def test_staleness_lists_entries_verified_before_the_cutoff(tmp_path):
    site = _site(tmp_path, {"benchmarks": [_benchmark(id="old", verified_at="2020-01-01")]})
    stale = load_registry(site).stale(before=date(2021, 1, 1))
    assert [fact.id for fact in stale] == ["old"]
