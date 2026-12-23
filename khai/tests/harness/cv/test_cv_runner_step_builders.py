# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How a step type becomes Jobs: by its declaration's ``build`` list or its gear's ``layout``
decision, and by nothing else. A step type whose declaration has neither is not built: compiling a
workflow that uses it fails ``not_implemented`` naming the step.
"""

import pytest

from khai.core.cv.vocab import ErrorCode
from khai.core.cv.workflows.steps import steps as catalog_steps
from khai.core.errors import KhaiError
from khai.harness.cv.runner import steps

# The step types the described images declare with neither a ``build`` list nor a ``layout``.
NOT_BUILT = ("augment", "auto_label", "fit", "generate", "measure_students", "verify")


def _not_built() -> list[str]:
    """The declared step types that have neither a ``build`` list nor a ``layout``."""
    return sorted(
        name
        for name, declared in catalog_steps().items()
        if declared.build is None and declared.layout is None
    )


def test_the_declarations_leave_these_step_types_without_a_builder():
    assert _not_built() == list(NOT_BUILT)


@pytest.mark.parametrize("step_type", [*NOT_BUILT, "no_such_step"])
def test_a_step_type_with_neither_a_build_list_nor_a_layout_is_not_implemented(step_type):
    with pytest.raises(KhaiError) as raised:
        steps.builder(step_type)(object(), f"i1_{step_type}", {})
    assert raised.value.code == ErrorCode.NOT_IMPLEMENTED
    assert f"Step {step_type} (i1_{step_type}) is not built yet: {steps.NOT_BUILT}" in str(raised.value)


def test_every_other_step_type_is_laid_out_from_its_declaration():
    """A declared ``build`` list or ``layout`` gives a builder that is not the ``not_built`` one:
    it reaches for the plan it is given."""
    for name, declared in catalog_steps().items():
        if name in NOT_BUILT:
            continue
        assert (declared.build is None) != (declared.layout is None), name
        with pytest.raises(AttributeError):
            steps.builder(name)(object(), f"i1_{name}", {})
