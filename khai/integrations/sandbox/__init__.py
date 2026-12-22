# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sandboxes for agents' scripts (``khai.core.interfaces.sandbox.CodeSandbox``): OpenShell sandboxes for
a gateway on the host (``openshell``, with the optional extra ``khai[sandbox]``), in place for a gateway in
an OpenShell sandbox (``local``). Workflow scripts use ``confine`` to honor the closed test set.
Explicitly provisioned execution sessions (``session`` and ``local_session``) use ``session_confine``
for pinned grants, fixed process groups and verified termination."""

from khai.integrations.sandbox.local import LocalSandbox as LocalSandbox
from khai.integrations.sandbox.local import LocalSandboxSettings as LocalSandboxSettings
from khai.integrations.sandbox.openshell import OpenShellSandbox as OpenShellSandbox
from khai.integrations.sandbox.openshell import OpenShellSandboxSettings as OpenShellSandboxSettings
