# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ownership report: for every module of ``khai.core.cv``, ``khai.op`` and
``khai.harness.cv``, which repos' source code names it.

A name imported from a package ``__init__`` is attributed to the module that defines it.
Reads the *tracked* Python files of each repo checkout (``git ls-files``), so untracked
scratch files do not change the result. Sibling checkouts default to
``../tao-data-services``, ``../tao-pytorch`` and ``../tao-deploy`` beside tao-khai;
``--repo NAME=PATH`` repeats to override or add one. The ``khai.core.cv`` files themselves are not
counted (they are the contract the report audits); ``khai.op`` files count as ``opsvc`` and
``khai.harness`` files as ``host`` for every tracked package, their own included.

Besides the per-module table it prints two lists:

- "move out": modules named by exactly one gear repo's *source* and by no tao-core
  source (``khai.harness/src`` or ``khai.op/src``). Tests never count: a module
  named only by test files is not "named" for this purpose. ``EXTENSION_POINTS``
  (today: ``config.spec``) are excluded — gear repos name them on purpose.
- "not allowed": gear-repo source files that import another gear repo's package,
  except ``tao-pytorch``'s ops importing ``khai_data_services.ops``.

``test_ownership.py`` consumes :func:`build_report` and fails when a gear-to-gear import
appears. ``ownership_pending.txt`` lists the move-out modules by hand, with their reasons; no test
compares it with the computed list.
"""

import argparse
import ast
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
# The shared packages the report tracks, as tao-khai-relative source dirs -> import prefixes.
PACKAGES = {
    "khai/core/cv": "khai.core.cv",
    "khai/op": "khai.op",
    "khai/harness/cv": "khai.harness.cv",
}
PREFIX = "khai.core.cv"
GEAR_REPOS = ("tao-data-services", "tao-pytorch", "tao-deploy", "tao-automl")
GEAR_PACKAGES = {
    "tao-data-services": "khai_data_services",
    "tao-pytorch": "khai_pytorch",
    "tao-deploy": "khai_deploy",
    "tao-automl": "khai_automl",
}
ORDER = ("host", "opsvc", "data", "pytorch", "deploy", "automl")

# Modules every gear repo is meant to name: extension points, not move-out candidates.
EXTENSION_POINTS = {
    "config.spec": "the ``ConfigSpec`` declaration contract: tao-pytorch's not-yet-moved model "
    "configurations name it, and its suites install their declaration with it",
    "config.tuning": "the hyperparameter-search contract (``Tunable`` marks, trial configs) the "
    "model gear's marks and the hpo gear name",
}
GEAR_COLUMNS = ("data", "pytorch", "deploy", "automl")
GEAR_OF_COLUMN = {"data": "tao-data-services", "pytorch": "tao-pytorch", "deploy": "tao-deploy",
                  "automl": "tao-automl"}


def tracked_python_files(repo: Path) -> list[str]:
    """Repo-relative paths of the tracked ``*.py`` files of ``repo``."""
    out = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "-z", "--", "*.py"],
        check=True, capture_output=True, text=True,
    )
    return [rel for rel in out.stdout.split("\0") if rel]


# The KHAI folder of each gear repo (the folder is the package).
GEAR_FOLDERS = {
    "tao-data-services": "khai_data_services",
    "tao-pytorch": "khai_pytorch",
    "tao-deploy": "khai_deploy",
    "tao-automl": "khai_automl",
}


def side(repo: str, rel: str) -> str | None:
    """The ownership column a file of ``repo`` counts under, or None for the cv source itself."""
    is_test = "/tests/" in rel
    if repo == "tao-khai":
        if rel == "khai/core/cv" or rel.startswith("khai/core/cv/"):
            return None
        if rel.startswith("khai/tests/"):
            return "T:host"
        if rel.startswith("khai/op/"):
            return "opsvc"
        if rel.startswith("khai/"):
            return "host"
        return "T:core"
    short = {"tao-data-services": "data", "tao-pytorch": "pytorch", "tao-deploy": "deploy",
             "tao-automl": "automl"}.get(repo)
    if short is None:
        return f"T:{repo}"
    folder = GEAR_FOLDERS.get(repo)
    if folder is None or not (rel == folder or rel.startswith(folder + "/")):
        return f"T:{repo}"  # TAO's own tree never counts as gear source
    return f"T:{short}" if is_test else short


def group(module: str) -> str:
    """The report row a module belongs to: ``khai.core.cv`` modules group by area; the
    ``khai.op`` and ``khai.harness.cv`` modules are their own rows."""
    if module != PREFIX and not module.startswith(PREFIX + "."):
        return module
    name = module.removeprefix(PREFIX + ".")
    parts = name.split(".")
    if name == "config.models.loader" or name == "config":
        return "config.models.loader (load_model)"
    if parts[:2] == ["config", "models"]:
        return "config.models." + parts[2] if len(parts) > 2 else "config.models"
    if parts[0] == "catalog":
        return "catalog"
    return name


@dataclass
class OwnershipReport:
    """The computed ownership data the test and the CLI share."""

    readers: dict[str, dict[str, set[str]]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(set))
    )
    modules: set[str] = field(default_factory=set)  # every tracked module found
    move_out: dict[str, str] = field(default_factory=dict)  # module group -> owning gear repo
    cross_gear: list[str] = field(default_factory=list)  # "repo:path: imported package"
    missing: list[str] = field(default_factory=list)  # repo names whose checkout is absent


def _package_of_module(name: str) -> str | None:
    """The tracked package an import name belongs to, or None."""
    for prefix in PACKAGES.values():
        if name == prefix or name.startswith(prefix + "."):
            return prefix
    return None


def _module_files(package_root: Path, prefix: str) -> dict[str, Path]:
    files = {}
    for path in sorted(package_root.rglob("*.py")):
        rel = path.relative_to(package_root).with_suffix("")
        parts = [p for p in rel.parts if p != "__init__"]
        dotted = ".".join([prefix, *parts]) if parts else prefix
        files[dotted] = path
    return files


def _absolute(node: ast.ImportFrom, own: str, is_package: bool) -> str:
    base = node.module or ""
    if node.level:
        package = own.split(".") if is_package else own.split(".")[:-1]
        package = package[: len(package) - (node.level - 1)]
        base = ".".join([*package, base]) if base else ".".join(package)
    return base


_TREES: dict[Path, ast.Module] = {}


def _tree(path: Path) -> ast.Module:
    """The parsed module of ``path``, cached (the export walk revisits files often)."""
    if path not in _TREES:
        _TREES[path] = ast.parse(path.read_text(encoding="utf-8"))
    return _TREES[path]


def _exports(module: str, prefix: str, files: dict[str, Path], seen: tuple = ()) -> dict[str, str]:
    """name -> defining module, for the names a package module re-exports from other modules of it."""
    modules = set(files)
    if module in seen or module not in files:
        return {}
    path = files[module]
    table = {}
    for node in _tree(path).body:
        if not isinstance(node, ast.ImportFrom):
            continue
        base = _absolute(node, module, path.name == "__init__.py")
        if not (base == prefix or base.startswith(prefix + ".")):
            continue
        for alias in node.names:
            name = alias.asname or alias.name
            candidate = f"{base}.{alias.name}"
            if candidate in modules:
                table[name] = candidate
            else:
                table[name] = _exports(base, prefix, files, (*seen, module)).get(alias.name, base)
    return table


def _defining(base: str, name: str, files: dict[str, Path], exports: dict[str, dict[str, str]]) -> str:
    candidate = f"{base}.{name}"
    modules = set(files)
    if candidate in modules:
        return candidate
    while base not in modules and "." in base:
        base = base.rsplit(".", 1)[0]
    return exports.get(base, {}).get(name, base)


def _named(path: Path, packages: dict[str, dict[str, Path]],
           exports: dict[str, dict[str, dict[str, str]]]) -> set[str]:
    """The tracked modules a file's import statements name."""
    try:
        tree = _tree(path)
    except (SyntaxError, UnicodeDecodeError):
        return set()
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                prefix = _package_of_module(alias.name)
                if prefix is None:
                    continue
                files = packages[prefix]
                base = alias.name
                while base not in files and "." in base:
                    base = base.rsplit(".", 1)[0]
                found.add(base)
        elif isinstance(node, ast.ImportFrom) and not node.level:
            base = node.module or ""
            prefix = _package_of_module(base)
            if prefix is None:
                continue
            for alias in node.names:
                found.add(_defining(base, alias.name, packages[prefix], exports[prefix]))
    return found


def _gear_imports(repo: str, rel: str, name: str) -> bool:
    """Whether ``name`` is another gear repo's package imported by ``repo``'s source."""
    for other_repo, package in GEAR_PACKAGES.items():
        if other_repo == repo or package is None:
            continue
        if name != package and not name.startswith(package + "."):
            continue
        if repo == "tao-pytorch" and rel.startswith("khai_pytorch/ops/") and (
            name == "khai_data_services" or name.startswith("khai_data_services.ops")
        ):
            continue
        return True
    return False


def _imported_modules(path: Path) -> list[str]:
    try:
        tree = _tree(path)
    except (SyntaxError, UnicodeDecodeError):
        return []
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
    return names


def build_report(repos: dict[str, Path]) -> OwnershipReport:
    """Compute the ownership table, the move-out list and the gear-to-gear imports.

    ``repos`` maps a repo name to its checkout; a missing directory lands in
    ``report.missing`` and is skipped.
    """
    report = OwnershipReport()
    khan_root = repos.get("tao-khai")
    packages: dict[str, dict[str, Path]] = {}
    for directory, prefix in PACKAGES.items():
        package_root = khan_root / directory if khan_root else None
        packages[prefix] = (
            _module_files(package_root, prefix)
            if package_root is not None and package_root.is_dir() else {}
        )
    if not any(packages.values()):
        report.missing.append("tao-khai")
        report.missing.extend(
            repo for repo, root in repos.items()
            if repo != "tao-khai" and (root is None or not root.is_dir())
        )
        return report
    report.modules = {module for files in packages.values() for module in files}
    exports = {
        prefix: {module: _exports(module, prefix, files) for module in files}
        for prefix, files in packages.items()
    }

    for repo, repo_root in repos.items():
        if repo_root is None or not repo_root.is_dir():
            report.missing.append(repo)
            continue
        try:
            rels = tracked_python_files(repo_root)
        except subprocess.CalledProcessError:
            report.missing.append(repo)
            continue
        for rel in rels:
            where = side(repo, rel)
            path = repo_root / rel
            if where is None or not path.exists():
                continue
            for module in _named(path, packages, exports):
                report.readers[group(module)][where].add(rel)
            folder = GEAR_FOLDERS.get(repo)
            if folder is not None and (rel == folder or rel.startswith(folder + "/")) \
                    and not rel.startswith(folder + "/tests/"):
                for name in _imported_modules(path):
                    if _gear_imports(repo, rel, name):
                        report.cross_gear.append(f"{repo}:{rel}: {name}")

    for module, counts in report.readers.items():
        if module in PACKAGES.values() or module in EXTENSION_POINTS:
            continue  # the package roots are the namespaces; extension points are named on purpose
        gear_hits = {column for column in GEAR_COLUMNS if counts.get(column)}
        if len(gear_hits) == 1 and not (counts.get("host") or counts.get("opsvc")):
            column = next(iter(gear_hits))
            report.move_out[module] = GEAR_OF_COLUMN[column]
    return report


def _parse_repos(pairs: list[str]) -> dict[str, Path]:
    repos = {"tao-khai": ROOT}
    repos.update({name: ROOT.parent / name for name in GEAR_REPOS})
    for pair in pairs or []:
        name, _, path = pair.partition("=")
        repos[name.strip()] = Path(path.strip()).expanduser()
    return repos


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--repo", action="append", metavar="NAME=PATH",
        help="repo checkout to scan; repeatable. Defaults to the three sibling checkouts.",
    )
    args = parser.parse_args(argv)
    report = build_report(_parse_repos(args.repo))

    for repo in report.missing:
        print(f"(missing checkout: {repo})", file=sys.stderr)

    print(f"{'module':44s} " + " ".join(f"{s:>7s}" for s in ORDER) + "   gear repos naming it")
    for module in sorted(report.readers):
        counts = report.readers[module]
        gear_repos = [c for c in ORDER if c in GEAR_COLUMNS and counts.get(c)]
        row = " ".join(f"{len(counts.get(s, ())):>7d}" for s in ORDER)
        print(f"{module:44s} {row}   {len(gear_repos)}: {', '.join(gear_repos) or '-'}")

    silent = sorted({group(m) for m in report.modules} - set(report.readers))
    print("\ntracked modules not named by any file (source or tests):", ", ".join(silent))

    print("\n== move out (named by exactly one gear repo, no tao-core source) ==")
    for module in sorted(report.move_out):
        print(f"{module:44s} -> {report.move_out[module]}")
    if not report.move_out:
        print("(none)")

    print("\n== extension points (named by gear repos on purpose) ==")
    for module in sorted(EXTENSION_POINTS):
        if any(report.readers.get(module, {}).get(column) for column in GEAR_COLUMNS):
            print(f"{module:44s}  {EXTENSION_POINTS[module]}")

    print("\n== gear-to-gear imports (not allowed) ==")
    for line in report.cross_gear:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
