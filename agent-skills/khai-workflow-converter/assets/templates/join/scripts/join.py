# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Copy the one model that is there."""
import shutil
import sys

out, *models = sys.argv[1:]
if len(models) != 1:
    sys.exit(f"ERROR: one of the two ways gives a model, but {len(models)} are there")
shutil.copyfile(models[0], f"{out}/model.pt")
print("took", models[0])
