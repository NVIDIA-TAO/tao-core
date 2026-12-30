#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# run.sh <rows> <least score> <outputs>: programs that always run together are one step.
set -euo pipefail                      # pipefail: without it, a failure before "| tee" would be hidden
here=$(cd "$(dirname "$0")" && pwd)    # the other scripts are beside this one, not in the working folder
rows=$1 least=$2 out=$3

python3 "$here/filter.py" "$rows" "$least" > "$out/list.csv"
python3 "$here/count.py" "$rows" "$out/list.csv" | tee "$out/counts.json"
