# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A plan's folder in the workspace, ``<workspace>/<plan id>/``: the names of the files that KHAI writes there
and that the plan index reads (``plan_index``)."""

DELIVERY_DIR = "delivery"  # what the plan delivered, its report and its request trace
PLAN_FILE = "plan.json"  # what was approved, written when the plan is created
MODEL_CARD = "model_card.json"  # in the delivery folder, when the plan has ended
GAP_REPORT_FILE = "gap_report.json"  # in the delivery folder, when the plan has analysed failures

__all__ = ["DELIVERY_DIR", "GAP_REPORT_FILE", "MODEL_CARD", "PLAN_FILE"]
