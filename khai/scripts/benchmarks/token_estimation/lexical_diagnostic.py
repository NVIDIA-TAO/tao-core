#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline out-of-family token-density diagnostic, NOT endpoint chat-token counts.

Default uses saved cl100k_base/o200k_base counts with the installed harness.
Optional --regenerate needs tiktoken==0.12.0 and pinned local vocabulary files.
No network or automatic downloads in either mode.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from benchmark import ROOT, EstimatedTokenCounter, _model_input, cases, digest, statistics_for


def regenerate(corpus: list[dict[str, Any]], assets: Path) -> dict[str, Any]:
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe

    manifest = json.loads((ROOT / "lexical-sources.json").read_text())
    if tiktoken.__version__ != manifest["tiktoken_version"]:
        raise ValueError("Use the tiktoken version pinned in lexical-sources.json")
    counts: dict[str, dict[str, int]] = {}
    for source in manifest["sources"]:
        path = assets / source["file"]
        if digest(path) != source["sha256"]:
            raise ValueError(f"Vocabulary checksum mismatch: {source['name']}")
        encoding = tiktoken.Encoding(
            name=source["name"],
            pat_str=source["pat_str"],
            mergeable_ranks=load_tiktoken_bpe(str(path), expected_hash=source["sha256"]),
            special_tokens=source["special_tokens"],
        )
        for case in corpus:
            parts, framing = _model_input(case["request"])
            counts.setdefault(case["id"], {})[source["name"]] = framing + sum(
                len(encoding.encode(text, disallowed_special=())) for text in parts
            )
    return {
        "counts": counts,
        "fixture_sha256": digest(ROOT / "fixtures.json"),
        "source_sha256": digest(ROOT / "lexical-sources.json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--output-references", type=Path)
    args = parser.parse_args()
    corpus = [case for case in cases() if case["split"] == "verification"]
    if args.regenerate:
        if args.tokenizer_dir is None or args.output_references is None:
            parser.error("Regeneration needs --tokenizer-dir and --output-references")
        references = regenerate(corpus, args.tokenizer_dir)
        args.output_references.write_text(json.dumps(references, indent=2) + "\n")
        print(f"Wrote {len(references['counts'])} diagnostic references")
        return
    references = json.loads((ROOT / "lexical-reference-counts.json").read_text())
    if references["fixture_sha256"] != digest(ROOT / "fixtures.json") or references[
        "source_sha256"
    ] != digest(ROOT / "lexical-sources.json"):
        raise ValueError("Inputs changed; regenerate diagnostic references explicitly")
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
        for tokenizer, actual in references["counts"][case["id"]].items():
            for name, estimate in estimates.items():
                rows.append(
                    {
                        "id": case["id"],
                        "category": case["category"],
                        "tokenizer": tokenizer,
                        "candidate": name,
                        "actual": actual,
                        "estimate": estimate,
                    }
                )
    result = {
        "methodology": (
            "Lexical token-density reference only: tokenized projected strings + shared explicit "
            "framing. Not OpenAI endpoint/template counts."
        ),
        "algorithm": counter.algorithm,
        "overall": {
            name: statistics_for([r for r in rows if r["candidate"] == name]) for name in estimates
        },
        "by_category": {
            category: {
                name: statistics_for(
                    [r for r in rows if r["category"] == category and r["candidate"] == name]
                )
                for name in estimates
            }
            for category in sorted({case["category"] for case in corpus})
        },
        "by_tokenizer": {
            tokenizer: {
                name: statistics_for(
                    [r for r in rows if r["tokenizer"] == tokenizer and r["candidate"] == name]
                )
                for name in estimates
            }
            for tokenizer in ("cl100k_base", "o200k_base")
        },
    }
    if args.report is not None:
        args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("methodology", "algorithm", "overall")}, indent=2))


if __name__ == "__main__":
    main()
