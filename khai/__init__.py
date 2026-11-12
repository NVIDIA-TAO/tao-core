# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""KHAI: shared contracts, the agent harness, infrastructure providers and the gateway app.

- ``khai.core``          shared contracts, ports, validation and the CV contracts (``khai.core.cv``);
- ``khai.harness``       agent runtime, the KHAI agents and host-side CV planning and DEFT orchestration;
- ``khai.integrations``  model, persistence, storage, knowledge and compute providers, and the worker service;
- ``khai.apps``          the ``khai`` CLI, the gateway service and the application composition.

Importing a package starts no services and touches no GPUs.
"""

__version__ = "0.1.0.dev4"
