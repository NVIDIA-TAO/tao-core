#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the knowledge pack shipped with KHAI (apps/knowledge_pack) once per release.

Each collection is built with `khai knowledge refresh` into an empty database and must pass the shipped
question sets' floors; the database is then copied without its build receipts and described in pack.json
(embedding model and revision, retrieval defaults, each collection's snapshot, source, licence and
evaluation). Every snapshot name ends with the build's id (UTC minute, ``.bYYYYMMDDHHMM``): a rebuilt pack,
even of the same release and tag, is a new snapshot, which a gateway that installed the previous one installs
too.
A source whose licence is not one that may be redistributed in this public Apache-2.0 repository is refused.

  .venv/bin/python scripts/build_knowledge_pack.py --model-directory DIR --skillbank PATH@TAG

DIR is the embedding model as `scripts/embedding_model.py download` writes it (the image bundles the same
files, so the model's identity matches); PATH is a tao-skill-bank checkout at TAG.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "apps" / "knowledge_pack"
KHAI_COLLECTIONS = (
    "khai-methods",
    "khai-astra",
    "khai-formats",
    "khai-workflows",
    "khai-recipes",
    "khai-findings",
    "khai-errors",
)
TAO_COLLECTIONS = ("tao-models", "tao-deploy", "tao-data")
# Licences that let this public Apache-2.0 repository redistribute a source's text.
REDISTRIBUTABLE = ("Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "CC-BY-4.0")
MIN_RECALL = 0.8
MIN_NO_ANSWER = 0.8


def _licence(checkout: Path) -> str:
    """The SPDX id of a checkout's LICENSE file, for the licences REDISTRIBUTABLE names."""
    text = (checkout / "LICENSE").read_text(errors="replace") if (checkout / "LICENSE").is_file() else ""
    for pattern, spdx in (
        (r"Apache License\s+Version 2\.0", "Apache-2.0"),
        (r"\bMIT License\b|Permission is hereby granted, free of charge", "MIT"),
        (r"Neither the name of", "BSD-3-Clause"),
        (r"Redistribution and use in source and binary forms", "BSD-2-Clause"),
        (r"Creative Commons Attribution 4\.0", "CC-BY-4.0"),
    ):
        if re.search(pattern, text):
            return spdx
    allowed = ", ".join(REDISTRIBUTABLE)
    raise SystemExit(f"error: {checkout} has no LICENSE this script can redistribute ({allowed})")


def _model_licence(model_directory: Path) -> str:
    """The licence in the model card's front matter (README.md), which must be redistributable."""
    path = model_directory / "README.md"
    card = path.read_text(errors="replace") if path.is_file() else ""
    found = re.search(r"^license:\s*(\S+)\s*$", card.split("\n---", 1)[0], re.MULTILINE)
    spdx = {name.lower(): name for name in REDISTRIBUTABLE}.get(found.group(1).lower()) if found else None
    if spdx is None:
        raise SystemExit(f"error: {model_directory}/README.md names no redistributable licence")
    return spdx


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _refresh(
    environment: dict, collection: str, snapshot: str, source: str, floor: float, owner: str
) -> dict:
    command = [
        str(Path(sys.executable).with_name("khai")),
        "knowledge",
        "refresh",
        "--collection",
        collection,
        "--snapshot",
        snapshot,
        "--from",
        source,
        "--approved-by",
        owner,
        "--operation-id",
        f"pack-{collection}",
        "--expected-generation",
        "0",
        "--min-recall",
        str(MIN_RECALL),
        "--min-no-answer",
        str(MIN_NO_ANSWER),
        "--min-similarity",
        str(floor),
    ]
    completed = subprocess.run(command, env=environment, capture_output=True, text=True, check=False)
    lines = [line for line in completed.stdout.splitlines() if line.startswith("{")]
    if completed.returncode or not lines:
        raise SystemExit(
            f"error: {collection} did not publish:\n{completed.stdout[-4000:]}{completed.stderr[-4000:]}"
        )
    report = json.loads(lines[-1])
    staged = report["evaluation"]["staged"]
    return {
        key: round(staged[key], 4) if isinstance(staged[key], float) else staged[key]
        for key in ("case_count", "mean_recall_at_k", "mrr_at_k", "no_answer_accuracy", "latency_p50_seconds")
        if key in staged
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model-directory", type=Path, required=True)
    parser.add_argument("--skillbank", required=True, help="PATH@TAG of a tao-skill-bank checkout")
    parser.add_argument("--out", type=Path, default=PACK)
    parser.add_argument(
        "--tool-min-similarity",
        required=True,
        help="knowledge_search floors, as KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY takes them (0.8,tao-*=0.85):"
        " each collection is evaluated at its own and the pack records them",
    )
    parser.add_argument("--lexical-weight", type=float, default=0.1)
    parser.add_argument(
        "--approved-by", default="khai-release", help="recorded on every record (default: khai-release)"
    )
    parser.add_argument(
        "--build-id",
        default=datetime.now(UTC).strftime("%Y%m%d%H%M"),
        help="ends every snapshot name (default: the UTC minute)",
    )
    args = parser.parse_args()

    source = json.loads((args.model_directory / "khai-model-source.json").read_text())
    skillbank_path, _, skillbank_tag = args.skillbank.rpartition("@")
    skillbank_licence = _licence(Path(skillbank_path))
    model_licence = _model_licence(args.model_directory)
    from khai import __version__
    from khai.apps.config.knowledge import KnowledgeSettings, tool_floors

    floors = tool_floors(
        KnowledgeSettings.from_environment(
            {
                "KHAI_RAG_ENABLED": "true",
                "KHAI_RAG_COLLECTIONS": ",".join(KHAI_COLLECTIONS + TAO_COLLECTIONS),
                "KHAI_KNOWLEDGE_TOOL_MIN_SIMILARITY": args.tool_min_similarity,
            }
        )
    )
    plan = [
        (
            name,
            f"khai-{__version__}.b{args.build_id}",
            "khai",
            "khai (generated from this release)",
            "Apache-2.0",
            floors[name],
        )
        for name in KHAI_COLLECTIONS
    ]
    plan += [
        (
            name,
            f"tao-{skillbank_tag}.b{args.build_id}",
            f"skillbank:{args.skillbank}",
            f"tao-skill-bank@{skillbank_tag}",
            skillbank_licence,
            floors[name],
        )
        for name in TAO_COLLECTIONS
    ]
    with tempfile.TemporaryDirectory(prefix="khai-pack-") as work:
        database = Path(work) / "knowledge.db"
        environment = {
            **os.environ,
            "KHAI_ENV_FILE": str(Path(work) / "absent.env"),  # never a checkout's .env
            "KHAI_RAG_ENABLED": "true",
            "KHAI_RAG_COLLECTIONS": ",".join(name for name, *_ in plan),
            "KHAI_RAG_DATABASE_PATH": str(database),
            "KHAI_RAG_MODEL_DIRECTORY": str(args.model_directory.resolve()),
            "KHAI_RAG_EMBEDDING_MODEL": source["repo_id"],
            "KHAI_RAG_LEXICAL_WEIGHT": str(args.lexical_weight),
            "KHAI_RAG_PACK_DIRECTORY": "",
            "KHAI_TELEMETRY_ENABLED": "false",
            "HF_HUB_OFFLINE": "1",
        }
        evaluation = {}
        for name, snapshot, command_source, _, _, floor in plan:
            print(f"building {name} ({snapshot})", flush=True)
            evaluation[name] = _refresh(environment, name, snapshot, command_source, floor, args.approved_by)
        connection = sqlite3.connect(database)
        connection.execute("DELETE FROM rag_receipts")
        connection.commit()
        counts, space = {}, None
        for (payload,) in connection.execute("SELECT payload FROM rag_snapshots"):
            state = json.loads(payload)
            if state["status"] == "published":
                counts[state["spec"]["key"]["collection"]["collection"]] = state["record_count"]
                space = state["spec"]["embedding_space"]
        args.out.mkdir(parents=True, exist_ok=True)
        target = args.out / "knowledge.db"
        target.unlink(missing_ok=True)
        connection.execute("VACUUM INTO ?", (str(target),))
        connection.close()
    manifest = {
        "format": 1,
        "khai_version": __version__,
        "build_id": args.build_id,
        "database": target.name,
        "database_sha256": _sha256(target),
        "model": {"id": source["repo_id"], "revision": source["revision"], "license": model_licence},
        "embedding_space": space,
        "retrieval": {
            "mode": "hybrid",
            "lexical_weight": args.lexical_weight,
            "tool_min_similarity": args.tool_min_similarity,
        },
        "collections": [
            {
                "name": name,
                "snapshot": snapshot,
                "records": counts[name],
                "source": described,
                "license": licence,
            }
            for name, snapshot, _, described, licence, _ in plan
        ],
        "evaluation": evaluation,
    }
    (args.out / "pack.json").write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n")
    # What onboarding reads from the pack, as KEY=VALUE lines its shell scripts parse without Python.
    (args.out / "pack.env").write_text(
        "# Written with pack.json by scripts/build_knowledge_pack.py; read by onboarding.\n"
        f"COLLECTIONS={','.join(entry['name'] for entry in manifest['collections'])}\n"
        f"TOOL_MIN_SIMILARITY={manifest['retrieval']['tool_min_similarity']}\n"
        f"MODEL_ID={manifest['model']['id']}\n"
        f"MODEL_REVISION={manifest['model']['revision']}\n"
    )
    print(
        f"wrote {args.out}: {sum(counts.values())} records, {target.stat().st_size // 1024} KiB", flush=True
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
