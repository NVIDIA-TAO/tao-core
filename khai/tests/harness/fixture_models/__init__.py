# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tiny model packages the default-tier tests declare through ``khai.config``.

They carry the ids the tests name (``segformer``, ``oneformer``, ``mask-grounding-dino``) with
the task, data format and operations the task contracts require; the recipes are minimal valid
``ExperimentConfig`` documents — the runner tests exercise mechanics, not real model settings.
"""
