# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KHAI's own CV knowledge, generated from this release's code: one Markdown card per method, Astra, dataset
format and field, workflow, model recipe, the error codes, and the reviewed findings.

Generated, never hand-written, so the knowledge base says what the running code does: a method card is its
params model's docstring and per-field comments with KHAI's shipped defaults; a format card is the task's
annotation contract (``row_schema``) with a valid and an invalid row; a workflow card is its definition with
each step type's summary. Each card carries YAML front-matter (``task``, ``model``, ``stage`` filters and the
source file) that the knowledge build turns into record metadata and provenance. Agent instructions are not
knowledge and are never generated here.
"""

import ast
import copy
import io
import json
import tokenize
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any

import yaml

import khai.core.cv as core_cv
from khai import __version__
from khai.core.cv.catalog.reader import model_manifests, task_profiles
from khai.core.cv.knowledge import COLLECTIONS, FINDINGS_DIR, FactKind, KnowledgeDoc, Registry
from khai.core.cv.schema.methods import PARAMS
from khai.core.cv.vocab import ROLE_ALIASES, Answerer, ErrorCode, Method, Role, Strategy
from khai.core.cv.workflows.definitions import predefined_workflows
from khai.harness.cv.data_gear import VOCABULARY_METHODS

__all__ = ["COLLECTIONS", "KnowledgeDoc", "generate"]

CORE = Path(core_cv.__file__).parent
REPO_PREFIX = "khai/core/cv"  # where the core CV sources are in the tao-khai repository
MISSING = "-"
# Cards hold what the release ships; a site's own values are read where they apply, not from a card.
SITE_OVERRIDES = (
    "A site can override these defaults in its site file; the plan proposal shows the values a plan uses."
)


def generate(defaults: Mapping[str, Any], registry: Registry) -> tuple[KnowledgeDoc, ...]:
    """Every KHAI card, in a stable order, for ``defaults`` (CV defaults) and ``registry``. A build passes
    what the release ships (``knowledge_sources.generated_documents``): a site's overrides and registry layer
    are read live by the agents, never written into a card."""
    docs = [
        *_method_docs(defaults),
        _astra_doc(defaults),
        *_astra_setting_docs(defaults),
        *_format_docs(registry),
        _layout_doc(),
        *_workflow_docs(),
        _request_doc(defaults),
        _intent_doc(),
        *_recipe_docs(registry),
        *_error_docs(),
        *_finding_docs(),
    ]
    return tuple(sorted(docs, key=lambda doc: doc.source_id))


# --- Shared helpers
# ---------------------------------------------------------------------------------------------


def _front_matter(**values: str | None) -> str:
    kept = {key: value for key, value in values.items() if value is not None}
    return "---\n" + yaml.safe_dump(kept, sort_keys=False, allow_unicode=True) + "---\n"


def _source(path: Path) -> str:
    return f"{REPO_PREFIX}/{path.relative_to(CORE).as_posix()}"


def _cell(value: Any) -> str:
    if value is None:
        text = "none"
    elif isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, sort_keys=True)
    return " ".join(text.split()).replace("|", "\\|")


def _prose(text: str | None) -> str:
    return " ".join((text or "").split())


@cache
def _comments(path: Path) -> dict[tuple[str, str], str]:
    """``{(class, member): comment}`` of a module: the comments on a member's lines (a member wrapped over
    several lines may carry it on any of them), else the comment lines just above it."""
    source = path.read_text(encoding="utf-8")
    source_lines = source.splitlines()
    lines = {
        token.start[0]: token.string.lstrip("#").strip()
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
    }
    found = {}
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.ClassDef):
            continue
        for statement in node.body:
            if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
                name = statement.target.id
            elif (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
            ):
                name = statement.targets[0].id
            else:
                continue
            text = " ".join(
                lines[line] for line in range(statement.lineno, statement.end_lineno + 1) if line in lines
            )
            if not text:
                above, line = [], statement.lineno - 1
                while line in lines and source_lines[line - 1].lstrip().startswith("#"):
                    above.insert(0, lines[line])
                    line -= 1
                text = " ".join(above)
            if text:
                found[(node.name, name)] = text
    return found


def _field_meaning(model: type, name: str) -> str:
    for cls in model.__mro__:
        if not hasattr(cls, "model_fields") or cls.__module__ == "pydantic.main":
            continue
        try:
            path = Path(__import__(cls.__module__, fromlist=["_"]).__file__)
        except (AttributeError, TypeError):
            continue
        comment = _comments(path).get((cls.__name__, name))
        if comment:
            return comment
    return model.model_fields[name].description or ""


def _vocab_comment(cls: type, member: str) -> str:
    """The comment on a vocabulary member, without a leading module label (``mining: ...``); empty when the
    comment is only that label."""
    text = _comments(CORE / "vocab.py").get((cls.__name__, member), "")
    label, _, rest = text.partition(":")
    if " " not in label.strip() and (rest or label.strip() in {m.value for m in _modules()}):
        text = rest
    return text.strip()


def _modules() -> list:
    return list(PARAMS)


def _params_model(module: str, method: str) -> type:
    return next(methods for key, methods in PARAMS.items() if getattr(key, "value", key) == module)[method]


def _member_name(cls: type, value: str) -> str:
    return next(member.name for member in cls if member.value == value)


# --- Methods
# ----------------------------------------------------------------------------------------------------


def _method_docs(defaults: Mapping[str, Any]) -> list[KnowledgeDoc]:
    docs = []
    for module, methods in PARAMS.items():
        module = getattr(module, "value", module)
        module_defaults = defaults["methods"].get(module, {})
        for method, model in methods.items():
            path = Path(__import__(model.__module__, fromlist=["_"]).__file__)
            values = module_defaults.get(method, {})
            rows = [
                f"| `{name}` | {_cell(values[name]) if name in values else MISSING} | "
                f"{_cell(_field_meaning(model, name))} |"
                for name in model.model_fields
            ]
            default = module_defaults.get("default")
            if default == method:
                default_line = f"`{method}` is the default method of {module}."
            elif default:
                default_line = f"The default method of {module} is `{default}`."
            else:
                default_line = f"{module} has no default method in KHAI's defaults."
            vocab = (
                _vocab_comment(Method, _member_name(Method, method))
                if method in {m.value for m in Method}
                else ""
            )
            text = [
                _front_matter(
                    stage=module,
                    title=f"{method} ({module})",
                    source_url=_source(path),
                    source_revision=__version__,
                ),
                f"# Method `{method}` of `{module}`",
                "",
                _prose(model.__doc__),
                *([f"Vocabulary note: {vocab}."] if vocab else []),
                default_line,
                "",
                "## Parameters",
                "",
                "| Parameter | KHAI default | Meaning |",
                "| --- | --- | --- |",
                *rows,
                "",
                f"A request overrides a parameter under `methods.{module}.params`; the defaults are "
                f"`methods.{module}.{method}` in KHAI's CV defaults. {SITE_OVERRIDES}",
            ]
            docs.append(
                KnowledgeDoc(
                    f"khai:methods/{module}/{method}",
                    "khai-methods",
                    f"methods/{module}/{method}.md",
                    "\n".join(text) + "\n",
                )
            )
    return docs


# --- Astra
# ------------------------------------------------------------------------------------------------------


ASTRA_LIMITS = (
    "model",
    "base_url",
    "verify",
    "max_calls",
    "workers",
    "candidate_groups",
    "samples_per_group",
    "min_confirm",
    "timeout_s",
    "image_side",
)


def _astra_setting_docs(defaults: Mapping[str, Any]) -> list[KnowledgeDoc]:
    """One short card per Astra setting: a row of the settings table shares its chunk with nine others, and
    its embedding is too diluted to pass the similarity floor for a question about that one setting."""
    model = _params_model("gap_analysis", Method.ASTRA_ATTRIBUTE.value)
    values = defaults["methods"]["gap_analysis"].get(Method.ASTRA_ATTRIBUTE.value, {})
    docs = []
    for name in ASTRA_LIMITS:
        if name not in model.model_fields:
            continue
        default = _cell(values[name]) if name in values else MISSING
        text = [
            _front_matter(
                stage="gap_analysis",
                title=f"Astra setting {name}",
                source_url=_source(Path(__import__(model.__module__, fromlist=["_"]).__file__)),
                source_revision=__version__,
            ),
            f"# Astra setting `{name}`",
            "",
            f"`{name}` of the Astra gap analysis (`{Method.ASTRA_ATTRIBUTE.value}`): "
            f"{_prose(_field_meaning(model, name))}. KHAI default: {default}.",
            "",
            f"A request sets it under `methods.gap_analysis.params.{name}`. A site can override this default"
            " in its site file; the plan proposal shows the value a plan uses.",
        ]
        docs.append(
            KnowledgeDoc(
                f"khai:astra/settings/{name}",
                "khai-astra",
                f"astra/settings/{name}.md",
                "\n".join(text) + "\n",
            )
        )
    return docs


def _astra_doc(defaults: Mapping[str, Any]) -> KnowledgeDoc:
    model = _params_model("gap_analysis", Method.ASTRA_ATTRIBUTE.value)
    verify = _params_model("verify", Method.VLM_VERIFY.value)
    values = defaults["methods"]["gap_analysis"].get(Method.ASTRA_ATTRIBUTE.value, {})
    rows = [
        f"| `{name}` | {_cell(values.get(name)) if name in values else MISSING} | "
        f"{_cell(_field_meaning(model, name))} |"
        for name in ASTRA_LIMITS
        if name in model.model_fields
    ]
    text = [
        _front_matter(title="Astra", source_url=f"{REPO_PREFIX}/vocab.py", source_revision=__version__),
        "# Astra, the vision-language model KHAI calls",
        "",
        "Astra is the VLM (model role Astra) that KHAI reaches through an OpenAI-compatible endpoint. The "
        f"shipped gap analysis default model is `{values.get('model', MISSING)}` at "
        f"`{values.get('base_url', MISSING)}`.",
        "",
        "## Where KHAI uses Astra",
        "",
        f"- Gap analysis `{Method.ASTRA_ATTRIBUTE.value}`: {_prose(model.__doc__)}",
        f"- Decision points: an answerer of `{Answerer.AGENT.value}` is "
        f"{_vocab_comment(Answerer, 'AGENT') or 'the CV agent'}.",
        f"- NAS strategies `{Strategy.ASTRA_ENHANCED.value}` and `{Strategy.ASTRA_DIRECT.value}`: "
        f"{_prose(Strategy.__doc__)}",
        f"- NAS method `{Method.AGENTIC_EDIT.value}`: {_vocab_comment(Method, 'AGENTIC_EDIT')}.",
        f"- Verification `{Method.VLM_VERIFY.value}`: {_prose(verify.__doc__)}",
        "",
        "## Settings and limits (KHAI's gap analysis defaults)",
        "",
        "| Setting | Default | Meaning |",
        "| --- | --- | --- |",
        *rows,
        "",
        "Every VLM call costs time and inference quota; the measured cost of an Astra gap analysis against a "
        "deterministic one is in the khai-findings collection. With `verify: false` no VLM is called.",
        SITE_OVERRIDES,
    ]
    return KnowledgeDoc("khai:astra", "khai-astra", "astra.md", "\n".join(text) + "\n")


# --- Dataset formats
# --------------------------------------------------------------------------------------------


SAMPLES = {"string": "example", "integer": 1, "number": 0.5, "boolean": True, "object": {}, "array": [1]}


def _types(schema: Mapping[str, Any]) -> list[str]:
    if "enum" in schema:
        return ["enum"]
    kind = schema.get("type", "string")
    return list(kind) if isinstance(kind, list) else [kind]


def _sample(schema: Mapping[str, Any]) -> Any:
    if "enum" in schema:
        return schema["enum"][0]
    kind = _types(schema)[0]
    if kind == "array":
        return [_sample(schema.get("items", {"type": "integer"}))]
    return copy.deepcopy(SAMPLES.get(kind, "example"))


def _wrong(schema: Mapping[str, Any]) -> Any:
    return 3 if "string" in _types(schema) or "enum" in _types(schema) else "text"


def _row(text: dict) -> str:
    return "```json\n" + json.dumps(text, sort_keys=False) + "\n```"


def _task_files() -> dict[str, Path]:
    found = {}
    for path in sorted((CORE / "catalog" / "tasks").rglob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "id" in data:
            found[data["id"]] = path
    return found


def _field_doc(
    *,
    data_format: str,
    task: str | None,
    tasks: list[str],
    field: str,
    schema: Mapping[str, Any],
    required: bool,
    suffix: str = "",
    note: str = "",
    base: Mapping[str, Any],
    description: str,
    source: str,
    model: str | None = None,
    layout: str = "",
) -> KnowledgeDoc:
    valid = {**base, field: _sample(schema)}
    invalid = (
        {key: value for key, value in valid.items() if key != field}
        if required
        else {**valid, field: _wrong(schema)}
    )
    reason = f"`{field}` is missing" if required else f"`{field}` has the wrong type"
    type_text = (
        " or ".join(_types(schema))
        if "enum" not in schema
        else "one of " + ", ".join(map(str, schema["enum"]))
    )
    text = [
        _front_matter(
            task=task,
            model=model,
            title=f"{data_format}.{field}",
            source_url=source or None,
            source_revision=__version__,
        ),
        f"# Field `{field}` of the `{data_format}` format",
        "",
        f"Reference: format:{data_format}#{field}. Tasks: {', '.join(tasks) or MISSING}."
        + (f" Model: {model}." if model else ""),
        f"Required: {'yes' if required else 'no'}. Type: {type_text}.",
        "",
        _prose(description) or f"A {type_text} value.",
        *([layout] if layout else []),
        *([note] if note else []),
        "",
        "Valid row:",
        "",
        _row(valid),
        "",
        f"Invalid row ({reason}):",
        "",
        _row(invalid),
    ]
    return KnowledgeDoc(
        f"khai:formats/{data_format}/{field}{suffix}",
        "khai-formats",
        f"formats/{data_format}/{field}{suffix}.md",
        "\n".join(text) + "\n",
    )


def _format_docs(registry: Registry) -> list[KnowledgeDoc]:
    """One card per dataset format (tasks that share a format share its card) and one per field."""
    docs = []
    files = _task_files()
    layout = (
        "Rows are JSON lines in `annotations.jsonl` of each dataset role, next to an `images/` folder that "
        "holds every file a row names."
    )
    grouped: dict[str, list[tuple[str, dict]]] = {}
    for task_id, profile in sorted(task_profiles().items()):
        profile = profile.model_dump(mode="json") if hasattr(profile, "model_dump") else profile
        grouped.setdefault(profile["annotation"]["data_format"], []).append((task_id, profile))
    bases: dict[str, tuple[str | None, dict]] = {}
    for data_format, profiles in sorted(grouped.items()):
        task_ids = [task_id for task_id, _ in profiles]
        task = task_ids[0] if len(task_ids) == 1 else None  # a shared format filters by no single task
        annotation = profiles[0][1]["annotation"]
        schema = annotation.get("row_schema") or {}
        properties, required = schema.get("properties", {}), set(schema.get("required", ()))
        source = _source(files[task_ids[0]]) if task_ids[0] in files else f"{REPO_PREFIX}/catalog/tasks"
        base = {name: _sample(properties[name]) for name in sorted(required) if name in properties}
        bases[data_format] = (task, base)
        rows = [
            f"| `{name}` | {'yes' if name in required else 'no'} | {_cell(' or '.join(_types(spec)))} | "
            f"{_cell(spec.get('description', ''))} |"
            for name, spec in properties.items()
        ]
        text = [
            _front_matter(task=task, title=data_format, source_url=source, source_revision=__version__),
            f"# Dataset format `{data_format}`",
            "",
            f"Tasks: {', '.join(task_ids)}.",
            _prose(annotation.get("description")),
            layout,
            f"A model's prediction for one row: {_prose(annotation.get('prediction'))}.",
            "",
            "| Field | Required | Type | Meaning |",
            "| --- | --- | --- | --- |",
            *rows,
            "",
            f"Each field has its own card (format:{data_format}#<field>).",
        ]
        docs.append(
            KnowledgeDoc(
                f"khai:formats/{data_format}",
                "khai-formats",
                f"formats/{data_format}.md",
                "\n".join(text) + "\n",
            )
        )
        defaults = {
            name: value
            for _, profile in profiles
            for key, value in (profile.get("protocol_params") or {}).items()
            for name in [key.removeprefix("default_")]
            if key.startswith("default_") and name in properties
        }
        for name, spec in properties.items():
            docs.append(
                _field_doc(
                    data_format=data_format,
                    task=task,
                    tasks=task_ids,
                    field=name,
                    schema=spec,
                    required=name in required,
                    base={k: v for k, v in base.items() if k != name},
                    description=spec.get("description", ""),
                    source=source,
                    note=(
                        f"Default when a row has no `{name}`: `{defaults[name]}`." if name in defaults else ""
                    ),
                )
            )
    json_types = {"string": "string", "list of integers": "array", "integer": "integer", "number": "number"}
    for fact in registry.facts(FactKind.FORMAT_FIELD):
        entry = fact.entry
        task, base = bases.get(entry["data_format"], (None, {}))
        kind = json_types.get(entry["type"], "string")
        schema = {"type": kind, **({"items": {"type": "integer"}} if kind == "array" else {})}
        taken = {doc.source_id for doc in docs}
        plain_id = f"khai:formats/{entry['data_format']}/{entry['field']}"
        docs.append(
            _field_doc(
                data_format=entry["data_format"],
                task=task,
                tasks=[task] if task else [],
                field=entry["field"],
                schema=schema,
                required=entry["required"],
                base=base,
                description=entry["description"],
                source=entry["source"].get("url"),
                model=entry["model"],
                suffix=f"-{entry['model']}" if plain_id in taken else "",
                layout=f"Registry fact: {fact.id} (verified {entry['verified_at']}).",
                note=f"Source: {_prose(entry['source']['ref'])}.",
            )
        )
    return docs


def _layout_doc() -> KnowledgeDoc:
    """The dataset folder layout: one folder per role (``Role`` and its aliases) and the PAS vocabulary."""
    aliases: dict[str, list[str]] = {}
    for alias, role in ROLE_ALIASES.items():
        aliases.setdefault(role.value, []).append(f"`{alias}`")
    rows = [
        f"| `{role.value}` | {_cell(_vocab_comment(Role, role.name))} | "
        f"{', '.join(aliases.get(role.value, ['-']))} |"
        for role in Role
    ]
    methods = " and ".join(f"`{method.value}`" for method in VOCABULARY_METHODS)
    text = [
        _front_matter(
            title="dataset layout", source_url=f"{REPO_PREFIX}/vocab.py", source_revision=__version__
        ),
        "# Dataset folder layout",
        "",
        "KHAI reads a dataset only in this prepared layout, in the working folder's `data/` store: "
        "one folder per dataset role, each holding an `annotations.jsonl` file and an `images/` "
        "folder. KHAI does not convert other layouts (a COCO file, images loose in one folder): "
        "convert the dataset to this layout before naming it in a request.",
        "",
        "```text",
        "<data>/",
        "├── proxy/          annotations.jsonl, images/",
        "├── benchmark/      annotations.jsonl, images/",
        "├── mining_pool/    annotations.jsonl, images/",
        "├── training/       annotations.jsonl, images/   (the train workflow only)",
        "└── vocab/          attribute_vocab.json, accessory_vocab.json   (PAS only)",
        "```",
        "",
        "`annotations.jsonl` holds one JSON object per line, one row per sample, in the task's "
        "format (see its format card). A row's `file_name` is its image's path inside `images/` (a "
        "plain relative path that stays inside `images/`: no leading `/`, no `..`), and `images/` "
        "holds every image the rows name. `sample_id` is unique within the folder.",
        "",
        "The request's `data` block says which folder plays which role. A plan reads only the roles its "
        "steps need: a DEFT loop reads `proxy`, `benchmark` and `mining_pool`; the `train` workflow reads "
        "`training`.",
        "",
        "| Role | Use | Also accepted as |",
        "| --- | --- | --- |",
        *rows,
        "",
        f"PAS vocabulary: the gap analyses {methods} read the folder `vocab/` beside the `proxy` folder "
        "(`attribute_vocab.json`, `accessory_vocab.json`); a plan with one of them fails when it is missing.",
        "Mining refuses a `mining_pool` that shares a sample id or an image with `proxy`.",
    ]
    return KnowledgeDoc("khai:formats/layout", "khai-formats", "formats/layout.md", "\n".join(text) + "\n")


# --- Workflows
# --------------------------------------------------------------------------------------------------


def _step_summaries() -> dict[str, str]:
    found = {}
    for path in sorted((CORE / "workflows" / "steps").glob("*.yaml")):
        for name, spec in (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).items():
            if isinstance(spec, dict):
                found[name] = _prose(spec.get("summary"))
    return found


def _workflow_docs() -> list[KnowledgeDoc]:
    summaries = _step_summaries()
    files = {path.stem: path for path in (CORE / "workflows").glob("*/*.yaml") if path.parent.name != "steps"}
    docs = []
    for key, config in sorted(predefined_workflows().items()):

        def steps(name: str) -> list[str]:
            return [
                f"{index}. `{step['step']}`"
                + (f" ({step['id']})" if step.get("id") else "")
                + f": {summaries.get(step['step'], '')}"
                for index, step in enumerate(config.get(name) or (), 1)
            ]

        settings = [
            f"| `{name}` | {_cell(spec.get('default', MISSING)) if isinstance(spec, dict) else MISSING} | "
            f"{_cell(spec.get('description', '')) if isinstance(spec, dict) else ''} |"
            for name, spec in (config.get("settings") or {}).items()
        ]
        source = _source(files[key]) if key in files else f"{REPO_PREFIX}/workflows"
        text = [
            _front_matter(title=config.get("title", key), source_url=source, source_revision=__version__),
            f"# Workflow `{key}`: {config.get('title', key)}",
            "",
            _prose(config.get("description")),
            *([f"Also called: {', '.join(config['aliases'])}."] if config.get("aliases") else []),
            *(
                [f"Optional dataset roles: {', '.join(config['optional_roles'])}."]
                if config.get("optional_roles")
                else []
            ),
            "",
            *(["## Baseline steps", "", *steps("baseline"), ""] if config.get("baseline") else []),
            *(["## Steps of each round", "", *steps("round"), ""] if config.get("round") else []),
            *(["## Steps", "", *steps("steps"), ""] if config.get("steps") else []),
            *(
                ["## Settings", "", "| Setting | Default | Meaning |", "| --- | --- | --- |", *settings, ""]
                if settings
                else []
            ),
            *([f"The loop stops on: {', '.join(config['stops'])}."] if config.get("stops") else []),
        ]
        docs.append(
            KnowledgeDoc(
                f"khai:workflows/{key}", "khai-workflows", f"workflows/{key}.md", "\n".join(text) + "\n"
            )
        )
    return docs


def _block_lines(prefix: str, model: type, values: Mapping[str, Any]) -> list[str]:
    """One line per field of a request block: its path, whether it is required, its type, meaning and
    KHAI's default (``values``, by path)."""
    from khai.core.cv.validation import inline_refs

    properties = inline_refs(model.model_json_schema()).get("properties", {})
    lines = []
    for name, field in model.model_fields.items():
        key = field.alias or name
        path = f"{prefix}.{key}" if prefix else key
        meaning = _prose(_field_meaning(model, name) or _block_doc(field.annotation))
        lines.append(
            f"- `{path}` ({'required' if field.is_required() else 'optional'}; "
            f"{_field_type(properties.get(key, {}))}): "
            + (f"{meaning.rstrip('.')}." if meaning else "")
            + (f" KHAI default {_cell(values[path])}." if path in values else "")
        )
    return lines


def _block_doc(annotation: Any) -> str:
    """The docstring of the request block a field holds (``Optional[Kpi]`` → ``Kpi``'s), else empty."""
    from typing import get_args

    for kind in (annotation, *get_args(annotation)):
        if isinstance(kind, type) and hasattr(kind, "model_fields") and kind.__doc__:
            return kind.__doc__
    return ""


def _intent_doc() -> KnowledgeDoc:
    """A workflow composed from what the user asked (``workflow: {intent: {...}}``) on a short card of its
    own: each intent field and its rule, from ``INTENT_SCHEMA``."""
    from khai.harness.cv.planner.compose import INTENT_SCHEMA

    text = [
        _front_matter(
            title="Composed workflow intent",
            source_url="khai/harness/cv/planner/compose.py",
            source_revision=__version__,
        ),
        "# A workflow composed from the user's ask: `workflow: {intent: {...}}`",
        "",
        "When the user describes the steps (score the model, analyze its failures, train it, keep the better "
        "checkpoint, mine the pool) instead of naming a predefined workflow, the request gives "
        "`workflow: {intent: {...}}` and KHAI composes the workflow (its id is `user_<digest>`). The intent "
        "must ask for at least one of evaluate, analyze, train or mine. Its fields:",
        "",
        *(
            f"- `{name}` ({_field_type(spec)}): {spec.get('description', '')}"
            for name, spec in INTENT_SCHEMA["properties"].items()
        ),
    ]
    return KnowledgeDoc(
        "khai:workflows/intent", "khai-workflows", "workflows/intent.md", "\n".join(text) + "\n"
    )


def _request_doc(defaults: Mapping[str, Any]) -> KnowledgeDoc:
    """How a plan request is written: each block and field with its meaning and KHAI's default, the fields
    nothing fills, the dataset roles, a workflow composed from the user's ask and the steps it can use.
    From this release's request schema and CV defaults; a site's file may fill more (``catalog.planning``
    shows the site's own)."""
    from khai.core.cv.schema.common import Budget, Deployment
    from khai.core.cv.schema.request import Dataset, Kpi, Model, Objective, Requirements
    from khai.core.cv.vocab import PoolSource
    from khai.core.cv.workflows.steps import steps
    from khai.harness.cv.runner.gears import builder as step_builder
    from khai.harness.cv.runner.gears.common.base import not_built_reason

    planner = defaults.get("planner", {})
    selection = planner.get("selection", {})
    values = {
        **{f"budget.{key}": value for key, value in (planner.get("budget") or {}).items()},
        **({"model.max_candidates": selection["k"]} if "k" in selection else {}),
        **({"model.orientation": selection["orientation"]} if "orientation" in selection else {}),
    }
    unfilled = [
        path
        for path in ("deployment.device", "deployment.runtime", "budget.gpu_hours")
        if path not in values
    ]
    by_gear = sorted((planner.get("workflows") or {}).items())
    workflows = ", ".join(f"{gear} `{name}`" for gear, name in by_gear)
    aliases: dict[str, list[str]] = {}
    for alias, role in ROLE_ALIASES.items():
        aliases.setdefault(role.value, []).append(alias)
    roles = [
        f"- `{role.value}`: {_comments(CORE / 'vocab.py').get(('Role', role.name), '')}"
        + (f" (also: {', '.join(f'`{a}`' for a in aliases[role.value])})" if role.value in aliases else "")
        for role in Role
    ]
    step_lines = []
    for name, kind in sorted(steps().items()):
        reason = not_built_reason(step_builder(name))
        step_lines.append(
            f"- `{name}` ({kind.gear or 'any gear'}): {_prose(kind.describe(name).get('summary'))}"
            + (f" Not built yet: {_prose(reason)}" if reason else "")
        )
    blocks = [
        ("## Top-level fields", _block_lines("", Requirements, values)),
        ("## `model`", _block_lines("model", Model, values)),
        ("## `data`", _block_lines("data.<role>", Dataset, values)),
        ("## `kpi`", _block_lines("kpi", Kpi, values) + _block_lines("kpi.objectives[]", Objective, values)),
        ("## `deployment`", _block_lines("deployment", Deployment, values)),
        ("## `budget`", _block_lines("budget", Budget, values)),
    ]
    text = [
        _front_matter(
            title="Plan request",
            source_url=f"{REPO_PREFIX}/schema/request.py",
            source_revision=__version__,
        ),
        "# How a plan request is written",
        "",
        "A plan starts from a CV request (`request.v1`): the CV agent drafts it with `task_draft`, which "
        "fills what the user left out from KHAI's and the site's defaults and the model's task profile, "
        "then proposes it. Dataset paths and URIs are used exactly as the user gave them, never invented; "
        "`data_root` names a folder whose role folders (`proxy/`, `mining_pool/`, ...) become the `data` "
        "block. A settings block named after a predefined workflow (`deft_mining: {...}`) sets that "
        "workflow's settings.",
        "",
        "## Defaults and what nothing fills",
        "",
        f"KHAI's budget default: {_cell(planner.get('budget', MISSING))}. "
        f"The workflow by gear when the request names none: {workflows or MISSING}. "
        f"Nothing in KHAI's defaults fills {', '.join(f'`{path}`' for path in unfilled) or 'no field'}: "
        "the user gives them, or the site file's request defaults do (`catalog` shows the site's). A plan "
        "with no deployment gives `deployment: null`.",
        *[line for title, lines in blocks for line in ("", title, "", *lines)],
        "",
        "## Dataset roles",
        "",
        "The keys of `data`. Only the mining pool may be split by source: "
        + ", ".join(f"`{source.value}`" for source in PoolSource)
        + ".",
        "",
        *roles,
        "",
        "## A workflow composed from the user's ask",
        "",
        "Instead of a predefined workflow, `workflow: {intent: {...}}` composes one from what the user "
        "asked: card khai:workflows/intent.",
        "",
        "## Steps",
        "",
        "The step types a plan's Data Gear runs; a plan whose workflow uses a step that is not built fails "
        "before any Job runs.",
        "",
        *step_lines,
    ]
    return KnowledgeDoc(
        "khai:workflows/request", "khai-workflows", "workflows/request.md", "\n".join(text) + "\n"
    )


# --- Recipes
# ----------------------------------------------------------------------------------------------------


def _preset_doc(pack: str, model: str, name: str, spec: Mapping[str, Any]) -> KnowledgeDoc:
    """One preset of a model pack on its own card, short enough to be retrieved whole (a preset's settings
    split across two passages were found apart)."""
    default = " (the default)" if spec.get("default") else ""
    text = [
        _front_matter(
            model=model,
            title=f"{model} preset {name}",
            source_url=f"{REPO_PREFIX}/config/models/{pack}/catalog.yaml",
            source_revision=__version__,
        ),
        f"# Preset `{name}` of the model pack `{model}`{default}",
        "",
        _prose(spec.get("description")),
    ]
    return KnowledgeDoc(
        f"khai:recipes/{model}/presets/{name}",
        "khai-recipes",
        f"recipes/{model}/presets/{name}.md",
        "\n".join(text) + "\n",
    )


def _flatten(value: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """``{"a": {"b": 1}}`` → ``{"a.b": 1}``; lists and empty mappings stay values."""
    flat: dict[str, Any] = {}
    for key, item in value.items():
        path = f"{prefix}{key}"
        if isinstance(item, Mapping) and item:
            flat.update(_flatten(item, f"{path}."))
        else:
            flat[path] = item
    return flat


def _schema_fields(schema: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    """Every settable leaf of a JSON schema as ``(dotted path, its resolved schema)``, in schema order."""
    definitions = schema.get("$defs", {})

    def resolve(node: Mapping[str, Any]) -> Mapping[str, Any]:
        while "$ref" in node:
            rest = {key: value for key, value in node.items() if key != "$ref"}
            node = {**definitions[node["$ref"].rpartition("/")[2]], **rest}
        if len(node.get("allOf", ())) == 1:
            node = {**resolve(node["allOf"][0]), **{k: v for k, v in node.items() if k != "allOf"}}
        return node

    fields: list[tuple[str, Mapping[str, Any]]] = []

    def walk(node: Mapping[str, Any], path: tuple[str, ...]) -> None:
        node = resolve(node)
        objects = [resolve(option) for option in node.get("anyOf", ()) if resolve(option).get("properties")]
        if node.get("properties"):
            for key, child in node["properties"].items():
                walk(child, (*path, key))
        elif objects:
            walk({**objects[0], "description": node.get("description")}, path)
        else:
            fields.append((".".join(path), {**node, "anyOf": [resolve(o) for o in node.get("anyOf", ())]}))

    walk(schema, ())
    return fields


def _option_type(option: Mapping[str, Any]) -> str:
    if "enum" in option:
        return "one of " + ", ".join(map(_cell, option["enum"]))
    kind = option.get("type", "any")
    return kind if isinstance(kind, str) else "/".join(kind)


def _field_type(node: Mapping[str, Any]) -> str:
    kinds = [_option_type(option) for option in node.get("anyOf") or [node]]
    named = [kind for kind in kinds if kind != "null"]
    return " or ".join(dict.fromkeys(named)) + (", or none" if "null" in kinds else "")


def _field_line(
    path: str, node: Mapping[str, Any], default: Any, presets: dict[str, Any], shown: bool
) -> str:
    limits = [
        f"{label} {_cell(node[key])}"
        for key, label in (
            ("minimum", "at least"),
            ("exclusiveMinimum", "above"),
            ("maximum", "at most"),
            ("exclusiveMaximum", "below"),
        )
        if key in node
    ]
    values = [f"KHAI default {_cell(default)}"]
    values += [f"preset `{name}` {_cell(value)}" for name, value in presets.items()]
    kind = _field_type(node) + ("; " + ", ".join(limits) if limits else "")
    return (
        f"- `{path}` ({kind}): "
        + (f"{_prose(node.get('description')).rstrip('.')}. " if node.get("description") else "")
        + "; ".join(values)
        + "."
        + (" Shown in a plan proposal." if shown else "")
    )


def _config_doc(pack: str, model: str, manifest: Mapping[str, Any]) -> KnowledgeDoc | None:
    """Every setting of a model pack a request can give under ``model.config``: its dotted path, type and
    limits, meaning, KHAI's default and each preset's value, one section per parent object so a retrieved
    passage carries its path. Generated from this release's pack; a site's binding may change it (the
    ``model`` tool reads the site's own schema)."""
    schema = manifest.get("config_schema")
    if not schema:
        return None
    defaults = _flatten(manifest.get("defaults") or {})
    preset_values = {
        name: _flatten(spec.get("config") or {}) for name, spec in sorted(manifest.get("presets", {}).items())
    }
    shown = tuple(manifest.get("shown_config") or ())
    sections: dict[str, list[str]] = {}
    for path, node in _schema_fields(schema):
        parent = path.rpartition(".")[0]
        presets = {name: values[path] for name, values in preset_values.items() if path in values}
        visible = any(path == item or path.startswith(f"{item}.") for item in shown)
        sections.setdefault(parent, []).append(
            _field_line(path, node, defaults.get(path, node.get("default")), presets, visible)
        )
    text = [
        _front_matter(
            model=model,
            title=f"{model} configuration",
            source_url=f"{REPO_PREFIX}/config/models/{pack}/default_config.py",
            source_revision=__version__,
        ),
        f"# Configuration of the model pack `{model}`",
        "",
        "Every setting a request can give under `model.config`, by its dotted path: "
        '`{"model": {"config": {"dataset": {"train": {"batch_size": 32}}}}}` sets '
        "`dataset.train.batch_size`. "
        "A preset's values apply first (`model.preset`), the request's own win, and the rest keep KHAI's "
        "default. A site's binding can change this schema; the `model` tool shows the site's own.",
    ]
    for parent, lines in sections.items():
        text += ["", f"## `{parent}`" if parent else "## Top-level settings", "", *lines]
    return KnowledgeDoc(
        f"khai:recipes/{model}/config",
        "khai-recipes",
        f"recipes/{model}/config.md",
        "\n".join(text) + "\n",
    )


def _capability_lines(manifest: Mapping[str, Any]) -> list[str]:
    """What a model pack can run (its operations) and what its gear environment needs."""
    requirements = manifest.get("requirements") or {}
    return [
        *(
            [f"Operations: {', '.join(f'`{op}`' for op in manifest['operations'])}."]
            if manifest.get("operations")
            else []
        ),
        *(
            [
                f"Runs on `{requirements.get('device', MISSING)}`"
                + (f" with {', '.join(requirements['modules'])}" if requirements.get("modules") else "")
                + "."
            ]
            if requirements
            else []
        ),
    ]


def _metric_lines(tasks: list[str]) -> list[str]:
    """Each task's metrics, as its profile defines them: meaning, direction, unit and bounds; a KPI names
    one of them (``kpi.objectives[].metric``)."""
    profiles = task_profiles()
    lines = []
    for task_id in tasks:
        profile = profiles.get(task_id)
        if profile is None:
            continue
        profile = profile.model_dump(mode="json") if hasattr(profile, "model_dump") else profile
        protocol = profile.get("protocol", MISSING)
        lines.append(f"- Task `{task_id}` ({_prose(profile.get('title'))}), protocol `{protocol}`:")
        for metric in profile.get("metrics") or ():
            bounds = metric.get("bounds")
            better = {"maximize": "higher is better", "minimize": "lower is better"}
            lines.append(
                f"  - `{metric['id']}`: {_prose(metric.get('description'))} "
                + better.get(metric.get("direction"), metric.get("direction") or "")
                + (f", {metric['unit']}" if metric.get("unit") else "")
                + (f", from {bounds[0]} to {bounds[1]}" if bounds else "")
                + "."
            )
    return lines or ["None."]


def _recipe_docs(registry: Registry) -> list[KnowledgeDoc]:
    docs = []
    for pack, manifest in sorted(model_manifests().items()):
        model = manifest["id"]
        presets = sorted(manifest.get("presets", {}).items())
        docs += [_preset_doc(pack, model, name, spec) for name, spec in presets]
        configuration = _config_doc(pack, model, manifest)
        docs += [configuration] if configuration else []
        preset_lines = [
            f"- `{name}`{' (default)' if spec.get('default') else ''}: "
            f"{_prose(spec.get('description')).partition(':')[0]} (card khai:recipes/{model}/presets/{name})"
            for name, spec in presets
        ]
        licence = registry.licence(model)
        facts = [
            fact
            for kind in (
                FactKind.BENCHMARK,
                FactKind.ALTERNATIVE,
                FactKind.HPARAM_FINDING,
                FactKind.DEPLOY_SUPPORT,
            )
            for fact in registry.facts(kind, model=model)
        ]
        lines = []
        for fact in facts:
            entry = fact.entry
            if fact.kind is FactKind.BENCHMARK:
                baseline = entry.get("baseline")
                lines.append(
                    f"- Measured ({fact.id}): {entry['metric']} {entry['value']} on {entry['dataset']} "
                    f"({entry['split']})"
                    + (f" with preset {entry['preset']}" if entry.get("preset") else "")
                    + (f", against {baseline['value']} for {baseline['label']}" if baseline else "")
                    + f". Conditions: {_prose(entry['conditions'])}"
                )
            elif fact.kind is FactKind.ALTERNATIVE:
                lines.append(
                    f"- Alternative ({fact.id}): {entry['kind']} `{entry['target']}`, "
                    f"when {_prose(entry['when'])}"
                )
            elif fact.kind is FactKind.HPARAM_FINDING:
                lines.append(
                    f"- Finding ({fact.id}) on `{entry['parameter']}`: {_prose(entry['effect'])} "
                    f"Conditions: {_prose(entry['conditions'])}"
                )
            else:
                lines.append(
                    f"- Deploy ({fact.id}): {entry['runtime']} {entry['precision']} on {entry['platform']}: "
                    f"{'supported' if entry['supported'] else 'not supported'}"
                    + (f". {_prose(entry['notes'])}" if entry.get("notes") else "")
                )
        methods = manifest.get("methods") or {}
        text = [
            _front_matter(
                model=model,
                title=manifest.get("title", model),
                source_url=f"{REPO_PREFIX}/config/models/{pack}/catalog.yaml",
                source_revision=__version__,
            ),
            f"# Model pack `{model}`: {manifest.get('title', model)}",
            "",
            _prose(manifest.get("description")),
            f"Family: {manifest.get('family', MISSING)}. "
            f"Data format: {manifest.get('data_format', MISSING)}. "
            f"Tasks: {', '.join(manifest.get('tasks', [])) or MISSING}.",
            *(
                [
                    "Default methods of this model: "
                    + ", ".join(f"{k} `{v}`" for k, v in sorted(methods.items()))
                    + "."
                ]
                if methods
                else []
            ),
            *_capability_lines(manifest),
            "",
            "## Tasks and metrics",
            "",
            *_metric_lines(manifest.get("tasks", [])),
            "",
            "## Presets",
            "",
            *(preset_lines or ["None."]),
            *(
                [
                    "",
                    "A request names a preset as `model.preset`; its own `model.config` settings win "
                    "over it.",
                ]
                if preset_lines
                else []
            ),
            *(
                [
                    "",
                    "Every setting, with its path (`dataset.train.batch_size`), KHAI's default and each "
                    f"preset's value: card khai:recipes/{model}/config.",
                ]
                if configuration
                else []
            ),
            "",
            "## Variants",
            "",
            ", ".join(f"`{name}`" for name in manifest.get("variants") or ()) or "None.",
            "",
            "## Licence",
            "",
            (
                f"{licence['licence_id']} ({licence['id']}); commercial use: {licence['commercial_use']}. "
                + _prose(licence.get("derivatives"))
                + " "
                + _prose(licence.get("attribution"))
            ).strip()
            if licence
            else "The knowledge registry has no licence for this model.",
            "",
            "## Knowledge registry facts",
            "",
            *(lines or ["None."]),
        ]
        docs.append(
            KnowledgeDoc(
                f"khai:recipes/{model}", "khai-recipes", f"recipes/{model}.md", "\n".join(text) + "\n"
            )
        )
    return docs


# --- Error codes and findings
# -----------------------------------------------------------------------------------


def _error_docs() -> list[KnowledgeDoc]:
    """One card per error code (its meaning and fix, from the comment on ``ErrorCode``), so a search for a
    code finds its whole meaning, and one card that lists every code."""
    source = {"source_url": f"{REPO_PREFIX}/vocab.py", "source_revision": __version__}
    codes = ", ".join(f"`{code.value}`" for code in ErrorCode)
    docs = [
        KnowledgeDoc(
            "khai:errors",
            "khai-errors",
            "errors.md",
            "\n".join(
                [
                    _front_matter(title="KHAI error codes", **source),
                    "# KHAI error codes",
                    "",
                    "Every error a CV component raises and every issue it reports has one of these stable "
                    "codes; each code has its own card (error:<code>) with its meaning and how to fix it.",
                    "",
                    codes,
                ]
            )
            + "\n",
        )
    ]
    for code in ErrorCode:
        meaning = _vocab_comment(ErrorCode, code.name)
        text = [
            _front_matter(title=f"error {code.value}", **source),
            f"# Error code `{code.value}`",
            "",
            f"Reference: error:{code.value}.",
            "",
            _prose(meaning) or MISSING,
        ]
        docs.append(
            KnowledgeDoc(
                f"khai:errors/{code.value}", "khai-errors", f"errors/{code.value}.md", "\n".join(text) + "\n"
            )
        )
    return docs


def _finding_docs() -> list[KnowledgeDoc]:
    return [
        KnowledgeDoc(
            f"khai:findings/{path.stem}",
            "khai-findings",
            f"findings/{path.name}",
            path.read_text(encoding="utf-8"),
        )
        for path in sorted(FINDINGS_DIR.glob("*.md"))
    ]
