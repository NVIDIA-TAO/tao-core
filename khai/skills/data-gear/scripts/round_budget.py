# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Apply the DEFT loop's "run the next round?" rule to the numbers of an attempt's segments.

Usage:
    python3 round_budget.py --allowance 20 --limit 5 --hours 0.3 4.1 8.2 --kept yes no

``--hours``: each segment's ``attempt_gpu_hours`` from ``workflow_status``, in the order they ran (the GPU
hours the attempt had used by that segment's end), baseline first. ``--kept``: for each round segment, in
order, whether its keep_best kept the round's checkpoint (yes/no). ``--allowance``: the attempt's GPU-hour
allowance. ``--limit``: the plan's round limit (``data_gear.iterations``).

It prints each segment's own GPU hours (the difference from the one before) and whether the next round may
run: the round limit allows it, the hours used plus the last round's hours fit the allowance, and the last
two rounds did not both keep the previous checkpoint. It exits 0 when the next round may run, 1 when not,
2 on bad arguments. Standard library only.
"""

import argparse
import sys


def flag(text: str) -> bool:
    """yes/no (also true/false, 1/0) as a bool."""
    value = text.strip().lower()
    if value in ("yes", "y", "true", "1"):
        return True
    if value in ("no", "n", "false", "0"):
        return False
    raise argparse.ArgumentTypeError(f"expected yes or no, got {text!r}")


def decide(hours: list[float], kept: list[bool], allowance: float, limit: int) -> tuple[bool, list[str]]:
    """Whether the next round may run, with one line per rule."""
    costs = [hours[0]] + [b - a for a, b in zip(hours, hours[1:])]
    lines = [f"segment {i}: {cost:.3f} GPU hours" + (" (baseline)" if i == 0 else f" (round {i})")
             for i, cost in enumerate(costs)]
    rounds = len(hours) - 1
    used = hours[-1]
    last = costs[-1] if rounds else 0.0
    within_limit = rounds < limit
    allowed = "another is allowed" if within_limit else "limit reached"
    lines.append(f"rounds run: {rounds} of {limit}: {allowed}")
    fits = used + last <= allowance
    if rounds:
        lines.append(f"used {used:.3f} + last round {last:.3f} = {used + last:.3f} of {allowance:.3f}: "
                     + ("fits" if fits else "does not fit"))
    else:
        lines.append(f"used {used:.3f} of {allowance:.3f}; no round cost known yet: measure round 1 first")
    stalled = len(kept) >= 2 and not kept[-1] and not kept[-2]
    lines.append("last two rounds kept the previous checkpoint: stop" if stalled else "rounds still help")
    return within_limit and fits and not stalled, lines


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hours", type=float, nargs="+", required=True, help="attempt_gpu_hours per segment")
    parser.add_argument("--kept", type=flag, nargs="*", default=[], help="keep_best kept the round: yes/no")
    parser.add_argument("--allowance", type=float, required=True, help="the attempt's GPU-hour allowance")
    parser.add_argument("--limit", type=int, required=True, help="the plan's round limit")
    args = parser.parse_args(argv)
    if any(b < a for a, b in zip(args.hours, args.hours[1:])) or args.hours[0] < 0:
        parser.error("--hours must be non-negative and never decrease (they are running totals)")
    if len(args.kept) > len(args.hours) - 1:
        parser.error("--kept has more entries than there are round segments")
    if args.limit < 1 or args.allowance <= 0:
        parser.error("--limit must be at least 1 and --allowance positive")
    may_run, lines = decide(args.hours, args.kept, args.allowance, args.limit)
    for line in lines:
        print(line)
    verdict = "run" if may_run else "do not run (unless a target decides first, the teacher is done)"
    print(f"NEXT ROUND: {verdict}")
    return 0 if may_run else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
