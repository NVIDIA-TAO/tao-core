# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference evidence is a small set of static observations, never an execution trace."""

import json
import runpy

import pytest

from khai.harness.skills import SKILLS_ROOT

# Read the bundled helper as a script, without importing a hyphenated skill path as a package.
_helper = runpy.run_path(str(SKILLS_ROOT / "run-code" / "compare" / "reference.py"))
evidence = _helper["evidence"]
probe = _helper["probe"]


def test_config_keeps_conflicting_scopes_and_discards_unrecognized_keys_and_values():
    config = {"resolved": {"config": {
        "dtype": "float32", "model": {"canonicalize_text": False, "text_max_length": 64},
        "train": {"precision": "fp16", "seed": 7}, "evaluate": {"batch_size": 16},
        "runtime": {"matmul_tf32": True, "cudnn_tf32": False},
        "untrusted": {"dtype": "bfloat16"}, "secret": "not shown", "precision": "send contents",
        "batch_size": True, "image_batch_size": -2, "text_batch_size": 2**48,
        "allow_tf32": 1, "scoring_precision": ["float64"],
    }}}
    result = evidence(json.dumps(config).encode(), "json")
    assert result == {"observations": [
        {"key": "resolved.config.dtype", "value": "float32"},
        {"key": "resolved.config.model.canonicalize_text", "value": False},
        {"key": "resolved.config.model.text_max_length", "value": 64},
        {"key": "resolved.config.train.precision", "value": "fp16"},
        {"key": "resolved.config.train.seed", "value": 7},
        {"key": "resolved.config.evaluate.batch_size", "value": 16},
        {"key": "resolved.config.runtime.matmul_tf32", "value": True},
        {"key": "resolved.config.runtime.cudnn_tf32", "value": False},
    ]}


@pytest.mark.parametrize("data", [b'{"eval":{"batch_size":1,"batch_size":16}}', b'[]', b'{'])
def test_config_rejects_ambiguous_or_invalid_content(data):
    with pytest.raises(ValueError):
        evidence(data, "json")


def test_python_shows_implementation_hints_without_importing_or_inventing_batch_size(tmp_path):
    marker = tmp_path / "executed"
    source = f"""open({str(marker)!r}, 'w').close()
config['dtype'] = 'secret'
model.to(getattr(torch, config['dtype']))
scores = [self.pack.predict(row, root) for row in rows]
vectors = np.asarray(scores, dtype=np.float64)
vectors /= np.linalg.norm(vectors)
order = np.argsort(-(vectors @ vectors.T), kind='stable')
"""
    assert evidence(source.encode(), "python") == {"observations": [
        {"line": 3, "hint": "reads dtype"},
        {"line": 4, "hint": "predict(loop item)"},
        {"line": 5, "hint": "dtype=float64"},
        {"line": 5, "hint": "np.float64"},
        {"line": 6, "hint": "norm()"},
        {"line": 7, "hint": "argsort()"},
        {"line": 7, "hint": "negated sort input"},
        {"line": 7, "hint": "kind=stable"},
        {"line": 7, "hint": "@"},
    ]}
    assert not marker.exists()


def test_sorting_hints_distinguish_static_flags_from_dynamic_settings():
    source = b"t.argsort(scores, descending=True, stable=False)\nsorted(values, reverse=mode)"
    assert evidence(source, "python")["observations"] == [
        {"line": 1, "hint": "argsort()"},
        {"line": 1, "hint": "descending=True"},
        {"line": 1, "hint": "stable=False"},
        {"line": 2, "hint": "sorted()"},
    ]


def test_python_flags_and_loops_keep_dynamic_values_unknown():
    source = b"""torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = False
for row in rows:
    results.append(predict(row, dtype=config.get("dtype")))
    predict(other)
predict(row, batch_size=16)
"""
    assert evidence(source, "python")["observations"] == [
        {"line": 1, "hint": "matmul.allow_tf32=True"},
        {"line": 2, "hint": "cudnn.allow_tf32=False"},
        {"line": 4, "hint": "predict(loop item)"},
        {"line": 4, "hint": "dtype"},
        {"line": 4, "hint": "reads dtype"},
        {"line": 5, "hint": "predict()"},
        {"line": 6, "hint": "predict()"},
        {"line": 6, "hint": "batch_size=16"},
    ]


def test_no_matching_evidence_or_source_echo_even_with_encoding_cookie_and_parse_warning(recwarn):
    source = b"# coding: unknown-codec\n'private text'\nif 1 is 2: print('precision=fp16')"
    assert evidence(source, "python") == {"observations": []}
    assert not recwarn.list


def test_module_lookup_does_not_execute_parent_package_or_target(tmp_path, monkeypatch, capsys):
    package = tmp_path / "untrusted_eval"
    package.mkdir()
    (package / "__init__.py").write_text("raise RuntimeError('parent executed')")
    (package / "scorer.py").write_text("raise RuntimeError('target executed')\nnp.float64")
    monkeypatch.syspath_prepend(str(tmp_path))
    probe({"modules": ["untrusted_eval.scorer"]})
    report, = json.loads(capsys.readouterr().out)["modules"]
    assert report["status"] == "inspected"
    assert report["observations"] == [{"line": 2, "hint": "np.float64"}]


@pytest.mark.parametrize("grant", [".", ["."], [None], ["/missing/path"]])
def test_malformed_grants_do_not_resolve_against_scratch(tmp_path, monkeypatch, capsys, grant):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "scratch.json").write_text('{"dtype":"float32"}')
    monkeypatch.setenv("KHAI_INPUTS_JSON", json.dumps(grant))
    probe({"input_index": 0, "files": ["scratch.json"]})
    assert json.loads(capsys.readouterr().out)["files"] == [{"status": "unavailable"}]


def test_module_lookup_rejects_symlinked_packages(tmp_path, monkeypatch, capsys):
    package = tmp_path / "actual"
    package.mkdir()
    (package / "__init__.py").write_text("raise RuntimeError('parent executed')")
    (package / "scorer.py").write_text("raise RuntimeError('target executed')")
    (tmp_path / "untrusted_alias").symlink_to(package)
    monkeypatch.syspath_prepend(str(tmp_path))
    probe({"modules": ["untrusted_alias.scorer"]})
    assert json.loads(capsys.readouterr().out)["modules"] == [{"status": "unavailable"}]


def test_limits_observations_and_marks_only_incomplete_results():
    result = evidence(b"predict()\n" * 60, "python")
    kept = len(result["observations"])
    assert result["truncated"] and 0 < kept < 60
    assert len(json.dumps(result["observations"])) <= 1300
    assert evidence(b"predict()\n" * kept, "python") == {"observations": result["observations"]}
