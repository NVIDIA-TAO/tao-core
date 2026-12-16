# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sandboxes for agents' scripts (``khai.core.interfaces.sandbox.CodeSandbox``): OpenShell sandboxes
for a gateway on the host (``openshell``; disabled for now, the gateway does not use it until the
openshell SDK is an approved dependency), in place for a gateway in an OpenShell sandbox (``local``,
narrowed by ``confine``)."""

from khai.integrations.sandbox.local import LocalSandbox as LocalSandbox
from khai.integrations.sandbox.local import LocalSandboxSettings as LocalSandboxSettings
from khai.integrations.sandbox.openshell import OpenShellSandbox as OpenShellSandbox
from khai.integrations.sandbox.openshell import OpenShellSandboxSettings as OpenShellSandboxSettings
