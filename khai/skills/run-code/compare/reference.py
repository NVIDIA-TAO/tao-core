# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inspect selected references without importing them. Append a probe(request) call."""

import sys

# Check isolation before importing anything that a scratch file could shadow.
if __name__ == "__main__" and not sys.flags.isolated:
    raise SystemExit("Reference inspection requires isolated Python (python3 -I).")

# ruff: noqa: E402
import ast
import hashlib
import json
import os
import re
import stat
import warnings
from collections.abc import Iterator
from importlib.machinery import PathFinder

_MAX_BYTES = 1024 * 1024
_SCOPES = {
    "resolved", "config", "model", "train", "training", "eval", "evaluate", "evaluation", "inference",
    "scoring", "preprocessing", "runtime", "settings", "cuda", "matmul", "cudnn", "dataloader",
    "result", "script_reported",
}
_DTYPES = {
    "float64", "float32", "float16", "bfloat16", "float8", "fp64", "fp32", "fp16", "bf16", "mixed",
    "int8", "int4",
}
_PRECISION_KEYS = {"dtype", "precision", "scoring_precision", "torch_dtype"}
_FLAGS = {"allow_tf32", "matmul_tf32", "cudnn_tf32", "canonicalize_text", "normalize", "deterministic"}
_SIZES = {"batch_size", "text_batch_size", "image_batch_size", "max_length", "text_max_length", "image_size"}
_SETTINGS = _PRECISION_KEYS | _FLAGS | _SIZES | {"seed"}
_CALLS = {
    "predict", "forward", "encode", "encode_text", "encode_image", "normalize", "norm", "softmax",
    "sorted", "sort", "argsort", "topk", "dot", "matmul", "cosine_similarity", "score_all", "metrics",
    "autocast", "DataLoader", "tokenize", "preprocess", "resize",
}


def _setting(key: str, value: object) -> bool:
    if key in _PRECISION_KEYS:
        return isinstance(value, str) and value in _DTYPES
    if key in _FLAGS:
        return isinstance(value, bool)
    if key == "seed":
        return type(value) is int and 0 <= value < 2**64
    return key in _SIZES and type(value) is int and 1 <= value < 2**31


def _config_object(pairs: list[tuple[str, object]]) -> dict:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate reference key")
    return values


def _config_items(config: dict, scope: str = "") -> Iterator[dict]:
    for key, value in config.items():
        if key in _SCOPES and isinstance(value, dict):
            yield from _config_items(value, scope + key + ".")
        elif _setting(key, value):
            yield {"key": scope + key, "value": value}


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _literal(key: str, node: ast.AST) -> str:
    if isinstance(node, ast.Constant) and _setting(key, node.value):
        return f"{key}={node.value}"
    if key in _PRECISION_KEYS and _name(node) in _DTYPES:
        return f"{key}={_name(node)}"
    return key


def _hints(node: ast.AST, items: tuple[str, ...]) -> Iterator[str]:
    if isinstance(node, ast.Call):
        name = _name(node.func)
        if name in _CALLS:
            if any(isinstance(arg, ast.Name) and arg.id in items for arg in node.args):
                yield name + "(loop item)"
            else:
                yield name + "()"
        if name == "argsort" and node.args and isinstance(node.args[0], ast.UnaryOp):
            if isinstance(node.args[0].op, ast.USub):
                yield "negated sort input"
        if name == "get" and node.args and isinstance(node.args[0], ast.Constant):
            key = node.args[0].value
            if key in _SETTINGS:
                yield "reads " + key
        for kw in node.keywords:
            if kw.arg in _SETTINGS:
                yield _literal(kw.arg, kw.value)
            elif name in ("argsort", "sorted", "sort") and isinstance(kw.value, ast.Constant):
                if kw.arg == "kind" and kw.value.value == "stable":
                    yield "kind=stable"
                elif kw.arg in ("descending", "stable", "reverse") and isinstance(kw.value.value, bool):
                    yield f"{kw.arg}={kw.value.value}"
    elif isinstance(node, ast.Assign):
        for target in node.targets:
            key = _name(target)
            if key in _SETTINGS:
                prefix = ""
                if key == "allow_tf32" and isinstance(target, ast.Attribute):
                    backend = _name(target.value)
                    if backend in ("cudnn", "matmul"):
                        prefix = backend + "."
                yield prefix + _literal(key, node.value)
    elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        if isinstance(node.slice, ast.Constant) and node.slice.value in _SETTINGS:
            yield "reads " + node.slice.value
    elif isinstance(node, ast.Attribute) and node.attr in _DTYPES:
        module = _name(node.value)
        if module in ("torch", "np", "numpy"):
            yield module + "." + node.attr
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
        yield "@"


def _source_items(node: ast.AST, items: tuple[str, ...] = ()) -> Iterator[tuple[int, str]]:
    # A loop variable passed directly to predict is evidence about the call site, not a batch size.
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
        items = ()
    body_items = items
    if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
        body_items += (node.target.id,)
    if isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)):
        body_items += tuple(g.target.id for g in node.generators if isinstance(g.target, ast.Name))
    for hint in _hints(node, items):
        yield node.lineno, hint
    for field, value in ast.iter_fields(node):
        members = body_items if field in ("body", "elt", "key", "value") else items
        for child in value if isinstance(value, list) else [value]:
            if isinstance(child, ast.AST):
                yield from _source_items(child, members)


def _bounded(observations: Iterator[dict]) -> dict:
    # Leave room for four reports within the sandbox's stdout window.
    results = []
    size = 2
    for item in observations:
        size += len(json.dumps(item)) + 2
        if size > 1300:
            return {"observations": results, "truncated": True}
        results.append(item)
    return {"observations": results}


def evidence(data: bytes, kind: str) -> dict:
    """Read scoped settings or source locations. Never import the reference or emit its free text."""
    text = data.decode("utf-8-sig")
    if kind == "json":
        config = json.loads(text, object_pairs_hook=_config_object)
        if not isinstance(config, dict):
            raise ValueError("Expected a configuration object")
        return _bounded(_config_items(config))
    if kind != "python":
        raise ValueError("Unsupported reference format")
    # Parsing warnings can include lines from the reference.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree = ast.parse(text)
    return _bounded({"line": line, "hint": hint} for line, hint in _source_items(tree))


def _module_path(name: str) -> str:
    """Locate a source module without importing it or running parent package initializers."""
    search = sys.path
    parts = name.split(".")
    for index in range(len(parts)):
        spec = PathFinder.find_spec(".".join(parts[:index + 1]), search)
        if spec is None:
            raise FileNotFoundError
        search = spec.submodule_search_locations
        if index < len(parts) - 1 and search is None:
            raise FileNotFoundError
    if not spec.origin or not spec.origin.endswith(".py"):
        raise FileNotFoundError
    if os.path.realpath(spec.origin) != spec.origin:
        raise FileNotFoundError
    return spec.origin


def _read_file(root: str, relative: str) -> bytes:
    """Open a bounded regular file. Never follow links in a granted directory."""
    parts = relative.split("/")
    directory = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open(root, directory)
    try:
        for part in parts[:-1]:
            child = os.open(part, directory, dir_fd=parent)
            os.close(parent)
            parent = child
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(parts[-1], flags, dir_fd=parent)
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise FileNotFoundError
            return stream.read(_MAX_BYTES + 1)
    finally:
        os.close(parent)


def _inspect(name: str, input_index: int | None) -> dict:
    kind = "json" if input_index is not None and name.endswith(".json") else "python"
    try:
        if input_index is None:
            root, name = os.path.split(_module_path(name))
        else:
            grants = json.loads(os.environ.get("KHAI_INPUTS_JSON", "[]"))
            if not isinstance(grants, list):
                return {"status": "unavailable"}
            root = grants[input_index]
            if not isinstance(root, str) or not os.path.isabs(root):
                return {"status": "unavailable"}
        data = _read_file(root, name)
    except (OSError, ValueError, IndexError, KeyError, TypeError, ImportError):
        return {"status": "unavailable"}
    if len(data) > _MAX_BYTES:
        return {"status": "too_large"}
    try:
        result = evidence(data, kind)
    except (ValueError, SyntaxError, RecursionError, OverflowError):
        return {"status": "invalid"}
    return {"status": "inspected", "kind": kind, "sha256": hashlib.sha256(data).hexdigest(), **result}


def _valid(request: dict) -> bool:
    if not isinstance(request, dict) or request.keys() - {"files", "modules", "input_index"}:
        return False
    for key in ("files", "modules"):
        if key in request and (not isinstance(request[key], list) or not request[key]):
            return False
    files, modules = request.get("files", []), request.get("modules", [])
    if not 1 <= len(files) + len(modules) <= 4:
        return False
    index = request.get("input_index")
    if files:
        if type(index) is not int or index < 0:
            return False
    elif "input_index" in request:
        return False
    if any(not isinstance(s, str) or not 1 <= len(s) <= 256 or not s.isprintable() for s in files + modules):
        return False
    for path in files:
        if not path.endswith((".py", ".json")) or "\\" in path:
            return False
        if any(part in ("", ".", "..") for part in path.split("/")):
            return False
    return all(re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", name) for name in modules)


def probe(request: dict) -> None:
    """Results are positional. Do not echo paths, module names, exceptions or source."""
    if not _valid(request):
        raise SystemExit("Invalid reference request. Select one to four granted files or installed modules.")
    print(json.dumps({
        "files": [_inspect(path, request["input_index"]) for path in request.get("files", [])],
        "modules": [_inspect(name, None) for name in request.get("modules", [])],
    }, separators=(",", ":")))
