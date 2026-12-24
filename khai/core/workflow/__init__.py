# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The file formats of the workflow engine: step cards (``cards``), workflow files and their compiled form
(``files``), the references between them (``references``) and the names they share (``names``).

Pure data and checks. It knows no CV, reads no file and starts nothing: the engine is in
``khai.harness.workflow``, and what a step does is in its skill and in the plug-ins of the engine.
"""
