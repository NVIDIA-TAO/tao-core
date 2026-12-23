# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The task profiles (``<category>/<name>.yaml``) the gear-free test tiers declare through
``ConfigSpec.tasks``: copies of the model stack's ``khai_pytorch.config.tasks`` documents, so a
test run without the gear packages sees the same task ids, categories and contracts. Regenerate
by copying that package's yaml files here when a profile changes.
"""
