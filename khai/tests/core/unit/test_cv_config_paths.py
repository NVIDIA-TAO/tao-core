# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``config.paths``: the one validator for model settings named by anyone but the model —
``config_path_issues`` / ``config_override_issues`` on a raw schema double (``#/$defs/`` and
``anyOf``-null included), ``epochs_issues`` on the manifest's ``epochs_path``, and ``space_issues``
on the model's ``tunable`` domains (the planning surface's rules)."""

import unittest

from khai.core.cv.config.paths import (
    config_override_issues,
    config_path_issues,
    epochs_issues,
    space_issues,
    upgrade_config,
)
from khai.core.cv.vocab import ErrorCode
from khai.core.errors import ValidationError

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "$defs": {
        "schedule": {"type": "object", "properties": {"name": {"type": "string", "enum": ["cos", "const"]}}},
    },
    "properties": {
        "seed": {"type": "integer"},
        "train": {
            "type": "object",
            "properties": {
                "num_epochs": {"type": "integer", "minimum": 1, "maximum": 100},
                "schedule": {"$ref": "#/$defs/schedule"},
                "dropout": {"anyOf": [{"type": "number", "maximum": 0.5}, {"type": "null"}]},
            },
        },
        "task_options": {"type": "object"},  # a free-form option bag: its members are its own
    },
}

CONFIGURATION = {
    "schema": {
        "type": "object",
        "properties": {
            "train": {
                "type": "object",
                "properties": {
                    "lr": {"type": "number", "exclusiveMinimum": 0, "maximum": 0.1},
                    "kind": {"type": "string", "enum": ["a", "b", "c"]},
                    "untuned": {"type": "integer"},
                },
            },
        },
    },
    "defaults": {},
    "tunable": {
        "train.lr": {"low": 1e-5, "high": 1e-2, "scale": "log", "default_search": True},
        "train.kind": {"choices": ["a", "b", "c"], "default_search": True},
    },
}


class PathTests(unittest.TestCase):
    def test_an_unknown_path_is_refused(self):
        [issue] = config_path_issues(SCHEMA, "train.momentum")
        self.assertEqual(issue["code"], ErrorCode.CONFIG_PATH_UNKNOWN)
        self.assertIn("train.momentum", issue["message"])

    def test_a_known_path_without_a_value_passes(self):
        self.assertEqual(config_path_issues(SCHEMA, "seed"), [])
        self.assertEqual(config_path_issues(SCHEMA, "train.num_epochs"), [])

    def test_a_nested_ref_field_validates_its_value(self):
        self.assertEqual(config_path_issues(SCHEMA, "train.schedule.name", "cos"), [])
        [issue] = config_path_issues(SCHEMA, "train.schedule.name", "tri")
        self.assertEqual(issue["code"], ErrorCode.CONFIG_VALUE_INVALID)

    def test_an_anyof_null_field_validates_its_value(self):
        self.assertEqual(config_path_issues(SCHEMA, "train.dropout", None), [])
        self.assertEqual(config_path_issues(SCHEMA, "train.dropout", 0.3), [])
        [issue] = config_path_issues(SCHEMA, "train.dropout", 0.9)
        self.assertEqual(issue["code"], ErrorCode.CONFIG_VALUE_INVALID)

    def test_a_bound_violation_names_the_field(self):
        [issue] = config_path_issues(SCHEMA, "train.num_epochs", 500)
        self.assertEqual(issue["code"], ErrorCode.CONFIG_VALUE_INVALID)
        self.assertEqual(issue["path"], ["config", "train", "num_epochs"])
        self.assertIn("maximum", issue["message"])


class OverrideTests(unittest.TestCase):
    def test_nested_overrides_resolve_leaf_by_leaf(self):
        issues = config_override_issues(SCHEMA, {"train": {"num_epochs": 40, "bogus": 1}})
        self.assertEqual([issue["code"] for issue in issues], [ErrorCode.CONFIG_PATH_UNKNOWN])
        self.assertEqual(issues[0]["path"], ["config", "train", "bogus"])

    def test_an_invalid_leaf_value_is_refused(self):
        issues = config_override_issues(SCHEMA, {"train": {"num_epochs": 0}})
        self.assertEqual([issue["code"] for issue in issues], [ErrorCode.CONFIG_VALUE_INVALID])
        self.assertIn("train/num_epochs", issues[0]["message"])

    def test_a_free_form_object_field_keeps_its_members(self):
        self.assertEqual(config_override_issues(SCHEMA, {"task_options": {"any_key": 1}}), [])

    def test_a_type_mismatch_on_an_object_field_is_refused(self):
        issues = config_override_issues(SCHEMA, {"train": "nope"})
        self.assertEqual([issue["code"] for issue in issues], [ErrorCode.CONFIG_VALUE_INVALID])


class UpgradeTests(unittest.TestCase):
    """``upgrade_config``: the declared drop list removes legacy keys before any gate validates."""

    LEGACY = [
        {"drop": "gap_options", "reason": "data-method settings moved to the methods' params"},
        {"drop": "train.old_opt", "reason": "renamed"},
        {"rename": "mining", "to": "scoring", "reason": "the section was renamed"},
    ]

    def test_a_declared_key_drops_out_and_is_reported(self):
        config, dropped = upgrade_config(
            {"seed": 1, "gap_options": {"vocab_dir": "/v"}}, self.LEGACY
        )
        self.assertEqual(config, {"seed": 1})
        self.assertEqual(dropped, ["gap_options"])

    def test_a_declared_nested_path_drops(self):
        config, dropped = upgrade_config({"train": {"old_opt": 1, "lr": 0.1}}, self.LEGACY)
        self.assertEqual(config, {"train": {"lr": 0.1}})
        self.assertEqual(dropped, ["train.old_opt"])

    def test_an_undeclared_key_is_untouched_and_still_refused(self):
        config, dropped = upgrade_config({"bogus": 1}, self.LEGACY)
        self.assertEqual(config, {"bogus": 1})
        self.assertEqual(dropped, [])
        self.assertEqual(
            [issue["code"] for issue in config_override_issues(SCHEMA, config)],
            [ErrorCode.CONFIG_PATH_UNKNOWN],
        )

    def test_a_declared_rename_moves_the_value_and_is_reported(self):
        config, changed = upgrade_config(
            {"seed": 1, "mining": {"prompts": ["a"]}}, self.LEGACY
        )
        self.assertEqual(config, {"seed": 1, "scoring": {"prompts": ["a"]}})
        self.assertEqual(changed, ["mining"])

    def test_a_declared_rename_creates_missing_parents(self):
        legacy = [{"rename": "old.deep", "to": "new.deeper.leaf", "reason": "moved"}]
        config, changed = upgrade_config({"old": {"deep": 7}}, legacy)
        self.assertEqual(config, {"old": {}, "new": {"deeper": {"leaf": 7}}})
        self.assertEqual(changed, ["old.deep"])

    def test_a_rename_with_the_new_key_already_set_is_refused(self):
        with self.assertRaises(ValidationError) as refused:
            upgrade_config(
                {"mining": {"prompts": ["a"]}, "scoring": {"prompts": ["b"]}}, self.LEGACY
            )
        self.assertIn("both mining and scoring", str(refused.exception))

    def test_no_declared_list_is_a_no_op(self):
        self.assertEqual(upgrade_config({"a": 1}, None), ({"a": 1}, []))

    def test_overrides_apply_the_legacy_gate(self):
        issues = config_override_issues(
            SCHEMA, {"gap_options": {"vocab_dir": "/v"}}, legacy=self.LEGACY
        )
        self.assertEqual(issues, [])


class EpochsTests(unittest.TestCase):
    MANIFEST = {"supports_epochs": True, "epochs_path": "train.num_epochs"}

    def test_a_count_inside_the_fields_bounds_passes(self):
        self.assertEqual(epochs_issues(40, self.MANIFEST, SCHEMA), [])

    def test_a_count_outside_the_fields_bounds_is_refused(self):
        [issue] = epochs_issues(500, self.MANIFEST, SCHEMA)
        self.assertEqual(issue["code"], ErrorCode.CONFIG_VALUE_INVALID)
        self.assertIn("train.num_epochs", issue["message"])

    def test_a_model_without_epochs_support_refuses(self):
        [issue] = epochs_issues(10, {}, SCHEMA)
        self.assertEqual(issue["code"], ErrorCode.CONFIG_VALUE_INVALID)
        self.assertIn("does not accept", issue["message"])

    def test_a_non_numeric_count_is_the_settings_schemas_check(self):
        self.assertEqual(epochs_issues("many", self.MANIFEST, SCHEMA), [])


class SpaceTests(unittest.TestCase):
    def test_a_narrowed_domain_passes(self):
        space = {"params": {"train.lr": {"low": 1e-4, "high": 1e-3}}}
        self.assertEqual(space_issues(space, CONFIGURATION), [])

    def test_a_widened_domain_is_refused(self):
        [issue] = space_issues({"params": {"train.lr": {"low": 1e-7, "high": 1e-2}}}, CONFIGURATION)
        self.assertEqual(issue["code"], ErrorCode.HPO_DOMAIN_WIDENED)

    def test_a_choice_outside_the_fields_enum_widens(self):
        [issue] = space_issues({"params": {"train.kind": {"choices": ["a", "z"]}}}, CONFIGURATION)
        self.assertEqual(issue["code"], ErrorCode.HPO_DOMAIN_WIDENED)

    def test_a_param_on_a_non_tunable_field_is_refused(self):
        [issue] = space_issues({"params": {"train.untuned": {"low": 1, "high": 3}}}, CONFIGURATION)
        self.assertEqual(issue["code"], ErrorCode.HPO_FIELD_NOT_TUNABLE)

    def test_a_param_on_an_absent_field_is_not_tunable(self):
        [issue] = space_issues({"params": {"train.ghost": {"low": 1, "high": 3}}}, CONFIGURATION)
        self.assertEqual(issue["code"], ErrorCode.HPO_FIELD_NOT_TUNABLE)


if __name__ == "__main__":
    unittest.main()
