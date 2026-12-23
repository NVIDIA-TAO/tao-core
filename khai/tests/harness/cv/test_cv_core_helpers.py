# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helpers that moved to ``khai.core.cv`` (a gear's decisions use them too) are still the
harness's: the old locations re-export the same objects."""
from khai.core.cv import document, errors, validation
from khai.harness.cv import documents as harness_documents
from khai.harness.cv import errors as harness_errors
from khai.harness.cv.runner.engine import components as harness_components


def test_the_harness_names_are_the_core_objects():
    assert harness_documents.SCHEMA_VERSION is document.SCHEMA_VERSION
    assert harness_errors.fail is errors.fail
    assert harness_errors.DIAGNOSTICS is errors.DIAGNOSTICS
    assert harness_components.check_json is validation.check_json
