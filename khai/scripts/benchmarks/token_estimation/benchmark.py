#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline token-estimation benchmark. No network access or tokenizer downloads.

Default: use the installed harness estimator against saved public-tokenizer counts.
Optional --regenerate: render pinned public chat templates using local tokenizer
assets; this mode alone needs tokenizers==0.22.2 and Jinja2==3.1.6.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

from khai.core.contracts.llm import LLMRequest
from khai.harness.context.estimation import EstimatedTokenCounter, _model_input

ROOT = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases() -> list[dict[str, Any]]:
    """Expand independently authored base passages into three stress lengths."""
    result = []
    for fixture in json.loads((ROOT / "fixtures.json").read_text()):
        for offset, repeat in enumerate(fixture["repeats"]):
            index = fixture["first_index"] + offset

            def message(role: str, content: str) -> dict[str, Any]:
                return {
                    "schema_version": 1,
                    "role": role,
                    "content": content,
                    "tool_calls": [],
                    "tool_call_id": None,
                    "images": [],
                    "tool_result": None,
                    "finish_reason": None,
                    "provider_finish_reason": None,
                    "continuation": None,
                }

            schema = {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["query"],
                "additionalProperties": False,
            }
            tools = (
                [
                    {
                        "schema_version": 1,
                        "name": "search_documents",
                        "version": "1",
                        "description": "Find documented evidence for a user question.",
                        "input_schema": schema,
                        "output_schema": None,
                    }
                ]
                if fixture["tools"]
                else []
            )
            request = LLMRequest.from_dict(
                {
                    "schema_version": 1,
                    "request_id": f"benchmark-{index}",
                    "model": {
                        "schema_version": 1,
                        "model": {
                            "schema_version": 1,
                            "provider": "benchmark",
                            "name": "unknown-model",
                            "endpoint_ref": None,
                        },
                        "max_output_tokens": 1024,
                        "reasoning_effort": None,
                    },
                    "messages": [
                        message(
                            "system",
                            "Follow the task, retain numerical constraints and cite provided evidence.",
                        ),
                        message("user", "\n".join([fixture["text"]] * repeat)),
                    ],
                    "tools": tools,
                    "response_schema": None,
                }
            )
            result.append(
                {
                    "id": f"{fixture['split']}-{fixture['category']}-{index}",
                    "split": fixture["split"],
                    "category": fixture["category"],
                    "request": request,
                }
            )
    return result


def statistics_for(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    errors = [(row["estimate"] - row["actual"]) / row["actual"] for row in rows]
    absolute = sorted(abs(error) for error in errors)
    return {
        "n": len(rows),
        "mape_percent": round(100 * statistics.mean(absolute), 2),
        "weighted_absolute_percent": round(
            100
            * sum(abs(row["estimate"] - row["actual"]) for row in rows)
            / sum(row["actual"] for row in rows),
            2,
        ),
        "signed_mean_percent": round(100 * statistics.mean(errors), 2),
        "underestimate_percent": round(100 * sum(error < 0 for error in errors) / len(rows), 2),
        "p95_absolute_percent": round(100 * absolute[math.ceil(0.95 * len(rows)) - 1], 2),
        "max_underestimate_percent": round(100 * max([0] + [-error for error in errors]), 2),
    }


def measure(corpus: list[dict[str, Any]], reference: dict[str, Any]) -> dict[str, Any]:
    counter = EstimatedTokenCounter()
    rows = []
    for case in corpus:
        request = case["request"]
        full = json.dumps(request.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        parts, framing = _model_input(request)
        estimates = {
            "legacy_framework_json_bytes_div3": math.ceil(len(full.encode("utf-8")) / 3),
            "projection_bytes_div3": framing
            + sum(math.ceil(len(part.encode("utf-8")) / 3) for part in parts),
            "current_estimator": counter.count(request),
        }
        for model, actual in reference["counts"][case["id"]].items():
            for name, estimate in estimates.items():
                rows.append(
                    {
                        "id": case["id"],
                        "split": case["split"],
                        "category": case["category"],
                        "model": model,
                        "candidate": name,
                        "estimate": estimate,
                        "actual": actual,
                    }
                )
    return {
        "algorithm": counter.algorithm,
        "overall": {
            split: {
                name: statistics_for(
                    [row for row in rows if row["split"] == split and row["candidate"] == name]
                )
                for name in estimates
            }
            for split in ("dev", "verification")
        },
        "verification_by_category": {
            category: {
                name: statistics_for(
                    [
                        row
                        for row in rows
                        if row["split"] == "verification"
                        and row["category"] == category
                        and row["candidate"] == name
                    ]
                )
                for name in estimates
            }
            for category in sorted({case["category"] for case in corpus})
        },
        "verification_by_model": {
            model: {
                name: statistics_for(
                    [
                        row
                        for row in rows
                        if row["split"] == "verification"
                        and row["model"] == model
                        and row["candidate"] == name
                    ]
                )
                for name in estimates
            }
            for model in sorted({row["model"] for row in rows})
        },
    }


def regenerate(corpus: list[dict[str, Any]], tokenizer_dir: Path) -> dict[str, Any]:
    """Read only supplied local assets; execute no model or remote repository code."""
    import jinja2
    import tokenizers
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    manifest = json.loads((ROOT / "sources.json").read_text())
    if (
        tokenizers.__version__ != manifest["tokenizers_version"]
        or jinja2.__version__ != manifest["jinja2_version"]
    ):
        raise ValueError("Use the library versions pinned in sources.json")
    environment = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
    )
    environment.filters["tojson"] = lambda value, indent=None, sort_keys=False: json.dumps(
        value, ensure_ascii=False, indent=indent, sort_keys=sort_keys
    )

    def reject(message: str) -> None:
        raise ValueError(message)

    environment.globals["raise_exception"] = reject
    references: dict[str, dict[str, int]] = {}
    for source in manifest["sources"]:
        path = tokenizer_dir / source["file"]
        config_path = tokenizer_dir / source["chat_template_file"]
        if digest(path) != source["sha256"] or digest(config_path) != source["chat_template_sha256"]:
            raise ValueError(f"Pinned asset checksum mismatch: {source['name']}")
        tokenizer = Tokenizer.from_file(str(path))
        config = json.loads(config_path.read_text())
        template = environment.from_string(config["chat_template"])
        for case in corpus:
            request = case["request"]
            messages = [
                {"role": message.role.value, "content": message.content} for message in request.messages
            ]
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.to_dict()["input_schema"],
                    },
                }
                for tool in request.tools
            ]
            rendered = template.render(
                messages=messages,
                tools=tools or None,
                bos_token=config.get("bos_token"),
                eos_token=config.get("eos_token"),
                **manifest["render_options"],
            )
            references.setdefault(case["id"], {})[source["name"]] = len(
                tokenizer.encode(rendered, add_special_tokens=False).ids
            )
    return {
        "counts": references,
        "fixture_sha256": digest(ROOT / "fixtures.json"),
        "source_sha256": digest(ROOT / "sources.json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Write full metrics JSON locally")
    parser.add_argument(
        "--regenerate", action="store_true", help="Recount local pinned tokenizer/chat-template assets"
    )
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--output-references", type=Path)
    args = parser.parse_args()
    corpus = cases()
    if args.regenerate:
        if args.tokenizer_dir is None or args.output_references is None:
            parser.error("--regenerate requires --tokenizer-dir and --output-references")
        result = regenerate(corpus, args.tokenizer_dir)
        args.output_references.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Wrote {len(result['counts'])} case references")
        return
    reference = json.loads((ROOT / "reference-counts.json").read_text())
    if reference["fixture_sha256"] != digest(ROOT / "fixtures.json") or reference[
        "source_sha256"
    ] != digest(ROOT / "sources.json"):
        raise ValueError("Fixture/source manifest changed: regenerate references explicitly")
    result = measure(corpus, reference)
    if args.report is not None:
        args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"algorithm": result["algorithm"], "overall": result["overall"]}, indent=2))


if __name__ == "__main__":
    main()
