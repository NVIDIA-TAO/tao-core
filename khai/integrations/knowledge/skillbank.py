# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TAO knowledge from a tao-skill-bank checkout at a release tag: fact cards and a site registry layer.

tao-skill-bank holds agent skills for TAO models. Its machine-readable files are facts:
``schemas.manifest.json``
(each model's actions), each skill's ``schemas/<action>.schema.json`` (every parameter with its default,
range,
choices and description; ``automl_default_parameters`` lists the ones TAO's AutoML tunes) and
``references/skill_info.yaml`` (the data format). Its ``SKILL.md`` prose mixes facts with instructions for
coding
agents; only the fact sections are kept, and every fenced code block (commands, spec snippets) is dropped, so
the
planner's knowledge never suggests a shell command.

Cards: ``tao-models`` (one per model skill), ``tao-deploy`` (export and TensorRT facts), ``tao-data`` (data
skills). Registry layer: ``deploy_support`` from each skill's "TRT data types" line and ``hparam_findings``
for
the AutoML-tuned parameters with their ranges. Facts from the skill bank are marked ``source.kind:
tao_skill_bank``; nothing here reads the network or runs a program.
"""

import json
import math
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from khai.core.cv.knowledge import KnowledgeDoc
from khai.core.cv.vocab import Runtime

__all__ = ["SkillBank", "convert_skill_bank"]

REPO = "tao-skill-bank"
# SKILL.md sections that state facts about the model; the others are agent policy or run mechanics.
FACT_SECTIONS = (
    "Supported Actions",
    "Training Requirements",
    "Eval Dataset",
    "Important Parameters",
    "Distillation",
    "Hardware",
    "Error Patterns",
)
DEPLOY_SECTIONS = ("Export / TRT Defaults",)
RUN_HEADING = re.compile(
    r"quick ?start|command|usage|launch|install|setup|workflow|instruction|troubleshoot|run\b|preflight"
    r"|execution order|invocation|python recipe|generate a spec|runtime image|reference files",
    re.I,
)
# A line that tells an agent how to run something (container, launcher, scheduler) is not knowledge.
RUN_LINE = re.compile(
    r"docker|sbatch|srun|kubectl|launcher|\btao[ -](deploy|model|dataset|daft)\b|torchrun|pip install"
    r"|--help|--version|`[^`\n]*\s--?[A-Za-z][^`\n]*`",
    re.I,
)
FENCE_OPEN = re.compile(r"^\s*(`{3,}|~{3,})")
MAX_PARAMETERS = 80
PRECISIONS = ("fp32", "fp16", "int8")


@dataclass(frozen=True)
class SkillBank:
    """The conversion: Markdown cards and a registry document (``khai.cv.knowledge`` schema)."""

    documents: tuple[KnowledgeDoc, ...]
    registry: dict[str, Any] = field(repr=False)


def convert_skill_bank(root: Path, *, revision: str, verified_at: str | None = None) -> SkillBank:
    """Convert the skill bank checked out at ``root`` (its tag or commit is ``revision``); its facts are dated
    ``verified_at`` (the release's date, ``skill_bank_release``; today when not given)."""
    models = root / "skills" / "models"
    if not (models / "schemas.manifest.json").is_file():
        raise ValueError(
            f"{root} is not a tao-skill-bank checkout: skills/models/schemas.manifest.json is missing"
        )
    verified_at = verified_at or date.today().isoformat()
    manifest = json.loads((models / "schemas.manifest.json").read_text(encoding="utf-8")).get("models", {})
    documents, deploy, findings = [], [], []
    for skill in sorted(path for path in models.iterdir() if (path / "SKILL.md").is_file()):
        info = _yaml(skill / "references" / "skill_info.yaml")
        arch = (manifest.get(skill.name) or {}).get("network_arch") or info.get("network_arch") or skill.name
        actions = (manifest.get(skill.name) or {}).get("actions") or sorted(info.get("actions") or {})
        front, sections = _sections((skill / "SKILL.md").read_text(encoding="utf-8"))
        schema = _json(skill / "schemas" / "train.schema.json")
        parameters = _parameters(schema)
        source = f"{REPO}/{skill.relative_to(root).as_posix()}/SKILL.md"
        body = [
            f"# TAO model {arch} ({skill.name})",
            "",
            _prose(front.get("description")),
            f"Actions: {', '.join(actions) or '-'}. Data format: {info.get('data_format', '-')}.",
            "",
            *_kept(sections, FACT_SECTIONS),
            *(
                [
                    "## Tuned parameters (train)",
                    "",
                    "| Parameter | Type | Default | Range | Meaning |",
                    "| --- | --- | --- | --- | --- |",
                    *_rows(parameters),
                ]
                if parameters
                else []
            ),
        ]
        documents.append(
            _doc(
                f"skillbank:models/{skill.name}",
                "tao-models",
                f"models/{skill.name}.md",
                body,
                arch,
                source,
                revision,
            )
        )
        deploy_body = [*_kept(sections, DEPLOY_SECTIONS)]
        for reference in sorted((skill / "references").glob("tao-deploy-*.md")):
            _, extra = _sections(reference.read_text(encoding="utf-8"))
            deploy_body += _kept(extra, tuple(name for name in extra if not RUN_HEADING.search(name)))
        if deploy_body:
            documents.append(
                _doc(
                    f"skillbank:deploy/{skill.name}",
                    "tao-deploy",
                    f"deploy/{skill.name}.md",
                    [f"# Deploying TAO model {arch}: export and TensorRT", "", *deploy_body],
                    arch,
                    source,
                    revision,
                )
            )
        deploy += _deploy_facts(arch, sections, source, revision, verified_at, key=skill.name)
        findings += _findings(
            arch,
            parameters,
            set(schema.get("automl_default_parameters") or ()),
            source,
            revision,
            verified_at,
            key=skill.name,
        )
    for skill in sorted(
        path for path in (root / "skills" / "data").glob("*") if (path / "SKILL.md").is_file()
    ):
        front, sections = _sections((skill / "SKILL.md").read_text(encoding="utf-8"))
        names = tuple(name for name in sections if not RUN_HEADING.search(name))
        body = [
            f"# TAO data skill {skill.name}",
            "",
            _prose(front.get("description")),
            "",
            *_kept(sections, names),
        ]
        documents.append(
            _doc(
                f"skillbank:data/{skill.name}",
                "tao-data",
                f"data/{skill.name}.md",
                body,
                None,
                f"{REPO}/{skill.relative_to(root).as_posix()}/SKILL.md",
                revision,
            )
        )
    ids = [fact["id"] for fact in (*deploy, *findings)]
    repeated = sorted({fact_id for fact_id in ids if ids.count(fact_id) > 1})
    if repeated:
        raise ValueError(f"The skill bank gives two facts the same id: {', '.join(repeated)}")
    registry = {"schema_version": 1, "deploy_support": deploy, "hparam_findings": findings}
    return SkillBank(documents=tuple(sorted(documents, key=lambda doc: doc.source_id)), registry=registry)


# --- Markdown
# -----------------------------------------------------------------------------------------------------


def _sections(text: str) -> tuple[dict[str, Any], dict[str, str]]:
    """The front-matter and the ``## `` sections of a Markdown file, code blocks removed."""
    front: dict[str, Any] = {}
    if text.startswith("---\n"):
        end = text.find("\n---\n", 3)
        if end > 0:
            try:
                loaded = yaml.safe_load(text[4:end])
            except yaml.YAMLError:
                raise ValueError("A SKILL.md front-matter is not valid YAML") from None
            front = loaded if isinstance(loaded, dict) else {}
            text = text[end + 5 :]
    text = _without_fences(text)
    sections: dict[str, str] = {}
    current = None
    for line in text.splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            sections[current] = ""
        elif current is not None:
            sections[current] += line + "\n"
    return front, {name: body.strip() for name, body in sections.items() if body.strip()}


def _without_fences(text: str) -> str:
    """The text without its fenced code blocks and the line that leads into one ("Recommended starting
    overrides:", which says nothing once the block is gone): a fence (``` or ~~~, any indentation) closes
    only with the same character at least as long; an unterminated fence drops the rest of the file."""
    kept, fence = [], None
    for line in text.splitlines():
        opened = FENCE_OPEN.match(line)
        if fence is None:
            if opened:
                fence = opened.group(1)
                _drop_lead_in(kept)
            else:
                kept.append(line)
        elif (
            opened
            and opened.group(1)[0] == fence[0]
            and len(opened.group(1)) >= len(fence)
            and not line.strip()[len(opened.group(1)) :].strip()
        ):
            fence = None
    return "\n".join(kept)


def _drop_lead_in(kept: list[str]) -> None:
    """Remove the last paragraph or numbered-step line of ``kept`` (and the blank lines after it) when it ends
    with a colon: it introduced the code block that was dropped."""
    last = len(kept)
    while last and not kept[last - 1].strip():
        last -= 1
    line = kept[last - 1].strip() if last else ""
    numbered_step = re.match(r"\d+[.)]\s", line) is not None
    plain = not line.startswith(("#", "|", "-", "*")) and (numbered_step or not line[:1].isdigit())
    if line.endswith(":") and plain:
        del kept[last - 1 :]


def _blocks(text: str) -> list[str]:
    """Paragraphs and list items (a list item's continuation lines stay with it)."""
    blocks: list[list[str]] = []
    for line in text.splitlines():
        if not line.strip():
            blocks.append([])
        elif re.match(r"^\s*([-*+]|\d+[.)])\s", line) or not blocks or not blocks[-1]:
            blocks.append([line])
        else:
            blocks[-1].append(line)
    return ["\n".join(block) for block in blocks if block]


def _kept(sections: dict[str, str], names: tuple[str, ...]) -> list[str]:
    """The named sections, each without the paragraphs and list items that say how to run something."""
    kept = []
    for name in names:
        blocks = [block for block in _blocks(sections.get(name, "")) if not RUN_LINE.search(block)]
        if blocks:
            kept += [f"## {name}", "", "\n\n".join(blocks), ""]
    return kept


def _prose(text: Any) -> str:
    return " ".join(str(text or "").split())


def _doc(
    source_id: str, collection: str, name: str, body: list[str], model: str | None, source: str, revision: str
) -> KnowledgeDoc:
    front = {
        "title": source_id,
        **({"model": model} if model else {}),
        "source_url": source,
        "source_revision": revision,
    }
    markdown = "---\n" + yaml.safe_dump(front, sort_keys=False) + "---\n" + "\n".join(body).rstrip() + "\n"
    return KnowledgeDoc(source_id=source_id, collection=collection, name=name, markdown=markdown)


# --- Schemas and facts
# --------------------------------------------------------------------------------------------


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None
    except yaml.YAMLError:
        raise ValueError(f"{path.name} is not valid YAML") from None
    return data if isinstance(data, dict) else {}


def _parameters(schema: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """The schema's leaf parameters TAO marks popular, AutoML tunes, or that choose among options (a
    backbone),
    by dotted path."""
    tuned = set(schema.get("automl_default_parameters") or ())
    found: list[tuple[str, dict[str, Any]]] = []

    def walk(node: dict[str, Any], prefix: str) -> None:
        for name, child in (node.get("properties") or {}).items():
            if not isinstance(child, dict):
                continue
            path = f"{prefix}{name}"
            if isinstance(child.get("properties"), dict):
                walk(child, path + ".")
            elif child.get("popular") or path in tuned or child.get("enum"):
                found.append((path, child))

    walk(schema, "")
    return sorted(found)[:MAX_PARAMETERS]


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _cell(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value)
    return " ".join(text.split()).replace("|", "\\|")


def _rows(parameters: list[tuple[str, dict[str, Any]]]) -> list[str]:
    rows = []
    for path, spec in parameters:
        if spec.get("enum"):
            span = "one of " + ", ".join(map(str, spec["enum"]))
        elif _finite(spec.get("minimum")) or _finite(spec.get("maximum")):
            low = spec["minimum"] if _finite(spec.get("minimum")) else "-"
            high = spec["maximum"] if _finite(spec.get("maximum")) else "no limit"
            span = f"{low} to {high}"
        else:
            span = "-"
        rows.append(
            f"| `{path}` | {_cell(spec.get('type', '-'))} | {_cell(spec.get('default', '-'))} | "
            f"{_cell(span)} | "
            f"{_cell(spec.get('description') or spec.get('title') or '')} |"
        )
    return rows


def _fact_id(*parts: str) -> str:
    """A registry id from the parts (lower case); a part that had upper case gets a short digest of its
    original spelling, so ``train.LR`` and ``train.lr`` stay two facts."""
    import hashlib

    raw = "_".join(parts)
    suffix = "-" + hashlib.sha256(raw.encode()).hexdigest()[:6] if raw != raw.lower() else ""
    return re.sub(r"[^a-z0-9_.-]+", "_", "tao_" + raw.lower())[: 96 - len(suffix)] + suffix


def _source(ref: str, revision: str) -> dict[str, str]:
    return {"kind": "tao_skill_bank", "ref": ref, "revision": revision}


def _deploy_facts(
    arch: str, sections: dict[str, str], source: str, revision: str, verified_at: str, *, key: str
) -> list[dict]:
    line = next(
        (line for line in sections.get("Export / TRT Defaults", "").splitlines() if "TRT data types" in line),
        None,
    )
    if line is None:
        return []
    clauses = re.split(r"[;.\u2014]| - ", line.lower())
    facts = []
    for precision in PRECISIONS:
        said = [clause for clause in clauses if precision in clause]
        if not said:
            continue
        unsupported = any(re.search(r"not supported|unsupported", clause) for clause in said)
        facts.append(
            {
                "id": _fact_id(key, "trt", precision),
                "model": arch,
                "runtime": Runtime.TENSORRT.value,
                "precision": precision,
                "platform": "any GPU",
                "supported": not unsupported,
                "notes": _prose(line.lstrip("- ")),
                "source": _source(source, revision),
                "verified_at": verified_at,
                "verified_by": f"{REPO} {revision} conversion",
            }
        )
    return facts


def _findings(
    arch: str,
    parameters: list[tuple[str, dict[str, Any]]],
    tuned: set[str],
    source: str,
    revision: str,
    verified_at: str,
    *,
    key: str,
) -> list[dict]:
    findings = []
    for path, spec in parameters:
        if path not in tuned:
            continue
        if spec.get("enum"):
            span: dict[str, Any] | None = {"choices": list(spec["enum"])}
        elif _finite(spec.get("minimum")) and _finite(spec.get("maximum")):
            span = {"low": float(spec["minimum"]), "high": float(spec["maximum"])}
        else:
            span = None
        findings.append(
            {
                "id": _fact_id(key, path),
                "model": arch,
                "parameter": path,
                **({"range": span} if span else {}),
                "effect": _prose(spec.get("description") or spec.get("title") or path),
                "conditions": f"TAO {revision} default {json.dumps(spec.get('default'))}; "
                "TAO AutoML tunes it by default.",
                "source": _source(source.replace("SKILL.md", "schemas/train.schema.json"), revision),
                "verified_at": verified_at,
                "verified_by": f"{REPO} {revision} conversion",
            }
        )
    return findings
