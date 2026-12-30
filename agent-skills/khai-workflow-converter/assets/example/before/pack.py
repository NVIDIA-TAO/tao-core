# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pack the model for the line."""
import json
import os

model = json.load(open("/runs/model.json"))
os.makedirs("/runs/package", exist_ok=True)
json.dump(model, open("/runs/package/model.json", "w"))
open("/runs/package/labels.txt", "w").write("\n".join(sorted(model)) + "\n")
print("packed")
