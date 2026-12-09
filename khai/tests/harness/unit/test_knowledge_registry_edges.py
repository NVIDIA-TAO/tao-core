# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""QA edge cases: the CV knowledge registry layers and the site licence policy."""

import copy
from datetime import date

import pytest
import yaml
from harness_support import TASK, checkpoint, site

from khai.core.cv.defaults import load as load_cv_defaults
from khai.core.cv.knowledge import FactKind, Registry, load_registry
from khai.core.cv.vocab import ErrorCode
from khai.harness.cv.context import CvContext
from khai.harness.cv.planner.feasibility import licence_issues, teacher_issues

PAS = {"id": "pas", "model": "siglip2-pas", "checkpoint": checkpoint("pas")}


def _write(directory, name, document):
    directory.mkdir(exist_ok=True)
    (directory / name).write_text(
        yaml.safe_dump({"schema_version": 1, **document}) if isinstance(document, dict) else document
    )
    return directory


def _licence(**changes):
    return {
        "id": "site_pas_licence",
        "model": "siglip2-pas",
        "licence_id": "LicenseRef-Site-Proprietary",
        "commercial_use": "no",
        "source": {"kind": "document", "ref": "legal"},
        "verified_at": "2026-12-09",
        "verified_by": "legal",
        **changes,
    }


def _benchmark(**changes):
    return {
        "id": "b1",
        "model": "siglip2-pas",
        "dataset": "d",
        "split": "s",
        "metric": "m",
        "value": 0.5,
        "conditions": "c",
        "source": {"kind": "experiment", "ref": "r"},
        "verified_at": "2026-12-09",
        "verified_by": "v",
        **changes,
    }


def test_an_empty_site_file_is_refused_naming_the_file(tmp_path):
    with pytest.raises(ValueError, match="empty.yaml"):
        load_registry(_write(tmp_path / "k", "empty.yaml", ""))


def test_a_site_file_with_only_the_schema_version_adds_nothing(tmp_path):
    registry = load_registry(_write(tmp_path / "k", "v.yaml", {}))
    assert [fact.to_json() for fact in registry.facts()] == [
        fact.to_json() for fact in load_registry().facts()
    ]
    assert registry.digest == load_registry().digest


def test_the_digest_does_not_depend_on_file_names_or_order(tmp_path):
    first = _write(tmp_path / "a", "a.yaml", {"benchmarks": [_benchmark(id="x1")]})
    _write(first, "b.yaml", {"benchmarks": [_benchmark(id="x2")]})
    second = _write(tmp_path / "b", "z.yaml", {"benchmarks": [_benchmark(id="x2")]})
    _write(second, "a.yaml", {"benchmarks": [_benchmark(id="x1")]})
    assert load_registry(first).digest == load_registry(second).digest


def test_the_same_id_in_two_site_files_is_refused(tmp_path):
    directory = _write(tmp_path / "k", "a.yaml", {"benchmarks": [_benchmark(id="x1")]})
    _write(directory, "b.yaml", {"benchmarks": [_benchmark(id="x1")]})
    with pytest.raises(ValueError, match="Duplicate"):
        load_registry(directory)


def test_an_unquoted_date_is_refused():
    with pytest.raises(ValueError):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as name:
            text = yaml.safe_dump({"schema_version": 1, "benchmarks": [_benchmark()]}).replace(
                "'2026-12-09'", "2026-12-09"
            )
            load_registry(_write(Path(name) / "k", "d.yaml", text))


def test_facts_filters_combine():
    registry = load_registry()
    int8 = registry.facts(FactKind.DEPLOY_SUPPORT, model="siglip2-pas", precision="int8")
    assert [fact.entry["precision"] for fact in int8] == ["int8"]
    assert registry.facts(precision="int8") == int8 or all(
        f.entry["precision"] == "int8" for f in registry.facts(precision="int8")
    )
    assert registry.facts(FactKind.LICENCE, precision="int8") == ()
    assert registry.facts(model="no-such-model") == ()
    assert all(fact.kind is FactKind.BENCHMARK for fact in registry.facts(FactKind.BENCHMARK))


def test_stale_is_strictly_before_the_cutoff(tmp_path):
    registry = load_registry(
        _write(tmp_path / "k", "s.yaml", {"benchmarks": [_benchmark(id="edge", verified_at="2026-01-01")]})
    )
    assert "edge" not in [fact.id for fact in registry.stale(before=date(2026, 1, 1))]
    assert "edge" in [fact.id for fact in registry.stale(before=date(2026, 1, 2))]


def test_a_site_licence_for_a_shipped_model_under_a_new_id_wins_or_is_refused(tmp_path):
    # The site adds its own licence entry for siglip2-pas without reusing the shipped id: which one is "the"
    # licence must not depend on alphabetical order of ids.
    for fact_id in ("aaa_site_licence", "zzz_site_licence"):
        directory = _write(tmp_path / fact_id, "l.yaml", {"licences": [_licence(id=fact_id)]})
        try:
            registry = load_registry(directory)
        except ValueError:
            continue
        assert registry.licence("siglip2-pas")["licence_id"] == "LicenseRef-Site-Proprietary", fact_id


def test_a_site_entry_reusing_a_shipped_licence_id_for_another_kind_does_not_silently_drop_the_licence(
    tmp_path,
):
    directory = _write(tmp_path / "k", "b.yaml", {"benchmarks": [_benchmark(id="siglip2_pas_licence")]})
    try:
        registry = load_registry(directory)
    except ValueError:
        return
    assert registry.licence("siglip2-pas") is not None


def test_registry_facts_are_read_only_so_the_digest_stays_true():
    registry = load_registry()
    fact = registry.facts(FactKind.LICENCE, model="siglip2-pas")[0]
    with pytest.raises((TypeError, AttributeError)):
        fact.entry["upstream"].append("tampered")


# --- licence policy
# ----------------------------------------------------------------------------------------------


def _context(licences, registry=None):
    context = site([PAS])
    context = CvContext(
        context.bindings, defaults=load_cv_defaults({"planner": {"knowledge": {"licences": licences}}})
    )
    if registry is not None:
        context.knowledge = registry
    return context


def test_an_allowed_list_without_require_known_accepts_a_model_with_no_licence_entry():
    context = _context({"allowed": ["MIT"], "require_known": False}, Registry(()))
    assert licence_issues(context, "siglip2-pas") == []


def test_a_licence_ref_id_can_be_allowed(tmp_path):
    registry = load_registry(
        _write(tmp_path / "k", "l.yaml", {"licences": [_licence(id="siglip2_pas_licence")]})
    )
    context = _context({"allowed": ["LicenseRef-Site-Proprietary"], "require_known": True}, registry)
    assert licence_issues(context, "siglip2-pas") == []
    refused = licence_issues(
        _context({"allowed": ["Apache-2.0"], "require_known": True}, registry), "siglip2-pas"
    )
    assert [issue["code"] for issue in refused] == [ErrorCode.LICENCE_NOT_ALLOWED]
    assert "LicenseRef-Site-Proprietary" in refused[0]["message"] and refused[0]["path"] == ["model"]


def test_an_empty_allowed_list_is_refused_by_the_defaults_schema():
    with pytest.raises(Exception):
        load_cv_defaults({"planner": {"knowledge": {"licences": {"allowed": [], "require_known": False}}}})


def test_require_known_and_allowed_both_hold_for_a_known_allowed_licence():
    context = _context({"allowed": ["Apache-2.0"], "require_known": True})
    request = copy.deepcopy(TASK)
    request["task"] = ["embedding.retrieval.v1"]
    codes = [issue["code"] for issue in teacher_issues(context, "pas", request)]
    assert ErrorCode.LICENCE_NOT_ALLOWED not in codes and ErrorCode.LICENCE_UNKNOWN not in codes


def test_unknown_licence_message_names_the_model():
    issues = licence_issues(_context({"allowed": None, "require_known": True}, Registry(())), "siglip2-pas")
    assert issues[0]["code"] == ErrorCode.LICENCE_UNKNOWN and "siglip2-pas" in issues[0]["message"]


def test_an_invalid_site_registry_fails_the_calls_that_need_it_with_invalid_config(tmp_path):
    """QA: an eager check in load_site made one malformed site registry file fail every plan scheduler
    round. The site loads; the licence check (and every other registry read) fails with ``invalid_config``
    naming the problem, never a bare ValueError."""
    import json

    from khai.core.errors import ValidationError
    from khai.harness.cv.loop.session import load_site

    site_file = tmp_path / "site.json"
    site_file.write_text(json.dumps({"knowledge": {"registry_dir": "absent"}}))
    context = load_site(site_file)
    with pytest.raises(ValidationError) as raised:
        licence_issues(context, "siglip2-pas")
    assert raised.value.info.code == "invalid_config" and "does not exist" in raised.value.info.message

def test_a_registry_made_invalid_during_a_plan_is_recorded_on_the_model_card(tmp_path):
    import json
    from types import SimpleNamespace

    from khai.harness.cv.loop.service import CvService
    from khai.harness.cv.loop.session import load_site

    site_file = tmp_path / "site.json"
    site_file.write_text(json.dumps({"knowledge": {"registry_dir": "absent"}}))
    context = load_site(site_file)
    service = SimpleNamespace(_context=context, _licence=lambda teacher: CvService._licence(service, teacher))
    card = CvService._card_knowledge(service, "siglip2-pas")
    assert card["licence"] is None and card["knowledge"]["registry_digest"] is None
    assert "does not exist" in card["knowledge"]["error"]
