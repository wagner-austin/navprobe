"""Fail when a module in a project's packages is imported by none of its declared entrypoints.

Run from a project directory (the root, harness/, stage4/ or stage5/) in that project's environment:

    uv run --locked python <repo>/tools/check_reachability.py reachability.toml

The declaration lists the stage's top-level packages and every module that is launched
directly (``python -m`` from a job contract, an operator command or another module's
subprocess), each with what launches it. A module counts as reached when a reached
module imports it, or when it is a parent package of a reached module: importing
``a.b.c`` runs ``a/__init__.py`` and ``a/b/__init__.py``, and their imports run with
them. Imports under ``if TYPE_CHECKING:`` never run and do not count.

The declared entrypoints must also be exactly the modules that can be launched: every
module with a top-level ``if __name__ == "__main__":`` block (or named ``__main__``) is
declared, and every declared module has one, since ``python -m`` on a module without it
runs nothing. Source files are found from each package's import spec without importing
any package, so the check never runs package code.

A shared package that other projects import (the harness, imported by stage4 and stage5)
declares those projects as ``[[consumers]]``: each names the consumer's own
reachability.toml and the source root its packages live under, both relative to the
declaring file. The graph then spans the shared packages and every consumer's packages,
the roots are the shared package's own entrypoints plus every consumer's, and a shared
module counts as reached when any consumer reaches it. Only the shared packages are
judged here; each consumer's own check judges its packages, so a package is checked by
exactly one declaration.

This is a static check. It cannot see a launch by string, which is why every launch is
declared, and it does not show that a reached module runs correctly: each stage's
tests and command-line smoke runs do that.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

import grimp

USAGE = "usage: check_reachability.py <reachability.toml>"


class DeclarationError(ValueError):
    """The declaration file does not parse, or names its packages or entrypoints wrongly."""


@dataclass(frozen=True)
class Entrypoint:
    """A module launched directly, and what launches it."""

    module: str
    launched_by: str


@dataclass(frozen=True)
class Consumer:
    """A project that imports the declared packages: its declaration file and its source root."""

    declaration: Path
    source_root: Path


@dataclass(frozen=True)
class Declaration:
    """One project's packages, the modules launched directly from them, and who imports them."""

    packages: tuple[str, ...]
    entrypoints: tuple[Entrypoint, ...]
    consumers: tuple[Consumer, ...]


def _text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DeclarationError(f"{where} must be a non-empty string")
    return value


def parse_declaration(text: str, source: str) -> Declaration:
    """Parse a reachability.toml, refusing unknown keys, empty fields and duplicate modules."""
    try:
        raw: object = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise DeclarationError(f"{source}: {exc}") from exc
    if not isinstance(raw, dict):
        raise DeclarationError(f"{source}: expected a table")
    unknown = sorted(set(raw) - {"packages", "entrypoints", "consumers"})
    if unknown:
        raise DeclarationError(f"{source}: unknown keys {unknown}")

    packages_raw: object = raw.get("packages")
    if not isinstance(packages_raw, list) or not packages_raw:
        raise DeclarationError(f"{source}: packages must be a non-empty list")
    packages = tuple(_text(p, f"{source}: packages[{i}]") for i, p in enumerate(packages_raw))

    consumers_raw: object = raw.get("consumers", [])
    if not isinstance(consumers_raw, list):
        raise DeclarationError(f"{source}: consumers must be an array of tables")
    consumers: list[Consumer] = []
    for i, entry in enumerate(consumers_raw):
        where = f"{source}: consumers[{i}]"
        if not isinstance(entry, dict) or set(entry) != {"declaration", "source_root"}:
            raise DeclarationError(f"{where} must have exactly the keys declaration and source_root")
        consumers.append(
            Consumer(
                declaration=Path(_text(entry["declaration"], f"{where}.declaration")),
                source_root=Path(_text(entry["source_root"], f"{where}.source_root")),
            )
        )

    entries_raw: object = raw.get("entrypoints", [])
    if not isinstance(entries_raw, list):
        raise DeclarationError(f"{source}: entrypoints must be an array of tables")
    if not entries_raw and not consumers:
        raise DeclarationError(f"{source}: declares no entrypoints and no consumers, so nothing can reach its modules")
    entrypoints: list[Entrypoint] = []
    for i, entry in enumerate(entries_raw):
        where = f"{source}: entrypoints[{i}]"
        if not isinstance(entry, dict) or set(entry) != {"module", "launched_by"}:
            raise DeclarationError(f"{where} must have exactly the keys module and launched_by")
        entrypoints.append(
            Entrypoint(
                module=_text(entry["module"], f"{where}.module"),
                launched_by=_text(entry["launched_by"], f"{where}.launched_by"),
            )
        )
    modules = [e.module for e in entrypoints]
    repeated = sorted({m for m in modules if modules.count(m) > 1})
    if repeated:
        raise DeclarationError(f"{source}: entrypoints declared more than once: {repeated}")
    return Declaration(packages=packages, entrypoints=tuple(entrypoints), consumers=tuple(consumers))


def load_consumers(declaration: Declaration, base: Path) -> tuple[tuple[Declaration, ...], tuple[Path, ...]]:
    """Each consumer's declaration and source root, resolved against the declaring file's directory."""
    loaded: list[Declaration] = []
    roots: list[Path] = []
    for consumer in declaration.consumers:
        path = (base / consumer.declaration).resolve()
        source_root = (base / consumer.source_root).resolve()
        if not path.is_file():
            raise DeclarationError(f"consumer declaration {path} does not exist")
        if not source_root.is_dir():
            raise DeclarationError(f"consumer source root {source_root} is not a directory")
        parsed = parse_declaration(path.read_text(encoding="utf-8"), str(path))
        if parsed.consumers:
            raise DeclarationError(f"{path}: a consumer declares consumers of its own; declare each shared package once")
        shared = sorted(set(parsed.packages) & set(declaration.packages))
        if shared:
            raise DeclarationError(f"{path}: also checks {shared}; each package is checked by exactly one declaration")
        loaded.append(parsed)
        roots.append(source_root)
    return tuple(loaded), tuple(roots)


def reached_modules(graph: grimp.ImportGraph, roots: tuple[str, ...]) -> set[str]:
    """Every module the roots import, directly or not, with every parent package of each."""
    reached: set[str] = set()
    pending = list(roots)
    while pending:
        module = pending.pop()
        if module in reached:
            continue
        reached.add(module)
        parts = module.split(".")
        pending.extend(
            parent for parent in (".".join(parts[:i]) for i in range(1, len(parts))) if parent in graph.modules
        )
        pending.extend(graph.find_modules_directly_imported_by(module))
    return reached


def package_directories(packages: tuple[str, ...]) -> dict[str, Path]:
    """Each top-level package's directory, found from its import spec without importing it."""
    directories: dict[str, Path] = {}
    for package in packages:
        spec = importlib.util.find_spec(package)
        if spec is None or spec.submodule_search_locations is None:
            raise DeclarationError(f"package {package!r} is not an importable package in this environment")
        directories[package] = Path(next(iter(spec.submodule_search_locations)))
    return directories


def module_source(directories: dict[str, Path], module: str) -> Path:
    """The file that defines a module of one of the declared packages."""
    top, *rest = module.split(".")
    base = directories[top].joinpath(*rest)
    return base / "__init__.py" if base.is_dir() else base.with_suffix(".py")


def has_main_block(module: str, source: str) -> bool:
    """Whether running the module with ``python -m`` does anything of its own."""
    if module.rsplit(".", 1)[-1] == "__main__":
        return True
    for node in ast.parse(source).body:
        test = node.test if isinstance(node, ast.If) else None
        if (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Name)
            and test.left.id == "__name__"
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)
            and len(test.comparators) == 1
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value == "__main__"
        ):
            return True
    return False


def check(declaration: Declaration, consumers: tuple[Declaration, ...] = ()) -> tuple[list[str], str]:
    """Return the failure lines (empty when every declared module is reached) and the summary line."""
    consumer_packages = tuple(p for c in consumers for p in c.packages)
    graph = grimp.build_graph(
        *declaration.packages, *consumer_packages, exclude_type_checking_imports=True, cache_dir=None
    )
    own_roots = tuple(e.module for e in declaration.entrypoints)
    consumer_roots = tuple(e.module for c in consumers for e in c.entrypoints)
    roots = own_roots + consumer_roots
    packages = ", ".join(declaration.packages)
    missing = sorted(m for m in roots if m not in graph.modules)
    if missing:
        all_packages = ", ".join(declaration.packages + consumer_packages)
        return [f"declared entrypoint is not a module of {all_packages}: {m}" for m in missing], ""
    own_modules = {m for m in graph.modules if m.split(".", 1)[0] in declaration.packages}
    directories = package_directories(declaration.packages)
    launchable = {
        m for m in own_modules if has_main_block(m, module_source(directories, m).read_text(encoding="utf-8"))
    }
    failures = [
        f"declared entrypoint has no __main__ block, so launching it runs nothing: {m}"
        for m in sorted(set(own_roots) - launchable)
    ]
    failures += [
        f"undeclared entrypoint: {m} has a __main__ block; declare what launches it or remove the block"
        for m in sorted(launchable - set(own_roots))
    ]
    reached = reached_modules(graph, roots)
    for module in sorted(own_modules - reached):
        importers = sorted(graph.find_modules_that_directly_import(module))
        via = f" (imported only by unreached {', '.join(importers)})" if importers else ""
        failures.append(f"unreached module: {module}{via}")
    summary = (
        f"REACHABILITY OK: all {len(own_modules)} modules of {packages} "
        f"are reached from {len(roots)} declared entrypoints"
    )
    if consumers:
        summary += f" ({len(consumer_roots)} of them in consumers {', '.join(consumer_packages)})"
    return failures, summary


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(USAGE, file=sys.stderr)
        return 2
    path = Path(argv[0])
    try:
        declaration = parse_declaration(path.read_text(encoding="utf-8"), str(path))
        consumers, source_roots = load_consumers(declaration, path.resolve().parent)
        # Consumer packages are found by their source roots, since this environment does not install them.
        sys.path[:0] = [str(root) for root in source_roots]
        failures, summary = check(declaration, consumers)
    except DeclarationError as exc:
        print(f"REACHABILITY DECLARATION INVALID: {exc}", file=sys.stderr)
        return 2
    if failures:
        print(f"REACHABILITY FAILED: {len(failures)} problem(s) in {path}", file=sys.stderr)
        for line in failures:
            print(f"  {line}", file=sys.stderr)
        return 1
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
