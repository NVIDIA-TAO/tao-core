# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``augment.guided_augment`` params: the shipped defaults are closed (no endpoint, no image leaves the host) and the shape
refuses what it does not name."""
import unittest

from khai.core.cv import defaults
from khai.core.errors import ValidationError
from khai.core.cv.vocab import Method, Module


class GuidedAugmentParamsTest(unittest.TestCase):
    def test_the_defaults_are_valid_and_closed(self):
        params = defaults.method_params(Module.AUGMENT, Method.GUIDED_AUGMENT)
        self.assertEqual((params["edit_urls"], params["generate_urls"], params["verify_urls"], params["allowed_hosts"]), ([], [], [], []))
        self.assertIs(params["allow_image_egress"], False)
        self.assertTrue(params["edit_token_env"] and not params["edit_token_env"].startswith(("sk-", "nvapi")))

    def test_a_value_the_model_does_not_allow_is_refused(self):
        for bad in ({"verify": "maybe"}, {"policy": "lenient"}, {"workers": 0}, {"min_color_share": 1.5}, {"unknown_knob": 1}):
            with self.subTest(bad), self.assertRaises((ValueError, ValidationError)):
                defaults.method_params(Module.AUGMENT, Method.GUIDED_AUGMENT, bad)


if __name__ == "__main__":
    unittest.main()
