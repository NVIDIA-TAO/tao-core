# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A plan's folder in the loop service's workspace, ``<workspace>/<plan id>/``: the names of the files
the loop service writes there (``CvService``) and the plan index reads (``plan_index``)."""

DELIVERY_DIR = "delivery"  # what the plan delivered, its run record and its request trace
# The plan's record, written when it is created (``CvService._write_plan_record``).
PLAN_FILE = "plan.json"
MODEL_CARD = "model_card.json"  # in the delivery folder, when the plan ends with ``finish``
GAP_REPORT_FILE = "gap_report.json"  # in the delivery folder, when the delivered stage analysed failures
VERDICTS_DETAILED_FILE = "astra_verdicts_detailed.jsonl"  # in the delivery folder, when the analysis ran Astra's VLM checks

__all__ = ["DELIVERY_DIR", "GAP_REPORT_FILE", "MODEL_CARD", "PLAN_FILE", "VERDICTS_DETAILED_FILE"]
