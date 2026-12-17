"""tools/check_reachability.py, run as the check runs it: a child process over a synthetic package."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

GUARD = pathlib.Path(__file__).resolve().parents[1] / "tools" / "check_reachability.py"

# app.cli -> app.core -(relative)-> app.util. app.plugins.entry is reached as a root, which
# runs app/plugins/__init__.py, whose import is the only route to app.plugins.registered.
# app.core imports app.typed_only under TYPE_CHECKING only, which never runs.
LIVE_TREE: dict[str, str] = {
    "app/__init__.py": "",
    "app/cli.py": "import app.core\n",
    "app/core.py": (
        "from typing import TYPE_CHECKING\n"
        "from . import util\n"
        "if TYPE_CHECKING:\n"
        "    from app import typed_only\n"
    ),
    "app/util.py": "",
    "app/plugins/__init__.py": "from app.plugins import registered\n",
    "app/plugins/registered.py": "",
    "app/plugins/entry.py": "",
}

ROOTS = (
    ("app.cli", "the operator"),
    ("app.plugins.entry", "a job contract"),
)


def _declaration(roots: tuple[tuple[str, str], ...]) -> str:
    entries = "".join(f'\n[[entrypoints]]\nmodule = "{m}"\nlaunched_by = "{why}"\n' for m, why in roots)
    return f'packages = ["app"]\n{entries}'


def _run(tmp_path: pathlib.Path, files: dict[str, str], declaration: str) -> subprocess.CompletedProcess[str]:
    for rel, body in files.items():
        path = tmp_path / "pkgs" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    decl = tmp_path / "reachability.toml"
    decl.write_text(declaration, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path / "pkgs")
    return subprocess.run(
        [sys.executable, str(GUARD), str(decl)],
        capture_output=True, text=True, check=False, env=env, cwd=tmp_path, timeout=120,
    )


def test_every_module_reached_through_imports_relative_imports_and_parent_packages(tmp_path: pathlib.Path) -> None:
    files = dict(LIVE_TREE)
    files["app/typed_only.py"] = "import app.util\n"
    files["app/cli.py"] = "import app.core\nimport app.typed_only\n"
    proc = _run(tmp_path, files, _declaration(ROOTS))
    assert proc.returncode == 0, proc.stderr
    # app, app.cli, app.core, app.util, app.typed_only, app.plugins, .registered, .entry
    assert proc.stdout.strip() == (
        "REACHABILITY OK: all 8 modules of app are reached from 2 declared entrypoints"
    )
    assert proc.stderr == ""


def test_module_imported_only_by_tests_or_type_checking_is_unreached(tmp_path: pathlib.Path) -> None:
    files = dict(LIVE_TREE)
    files["app/typed_only.py"] = ""
    files["app/orphan.py"] = "import app.orphan_helper\n"
    files["app/orphan_helper.py"] = ""
    # A test importing a module does not make it reachable: tests are not in the package.
    files["../tests/test_orphan.py"] = "import app.orphan\n"
    proc = _run(tmp_path, files, _declaration(ROOTS))
    assert proc.returncode == 1
    assert proc.stdout == ""
    assert proc.stderr.splitlines()[1:] == [
        "  unreached module: app.orphan",
        "  unreached module: app.orphan_helper (imported only by unreached app.orphan)",
        # The TYPE_CHECKING import is not in the graph at all, so no importer is named.
        "  unreached module: app.typed_only",
    ]


def test_parent_package_imports_count_only_when_a_child_is_reached(tmp_path: pathlib.Path) -> None:
    # Without app.plugins.entry as a root, nothing loads app.plugins, so its __init__ import
    # of registered never runs and the whole plugins package is unreached.
    proc = _run(tmp_path, LIVE_TREE, _declaration(ROOTS[:1]))
    assert proc.returncode == 1
    assert "  unreached module: app.plugins.registered (imported only by unreached app.plugins)" in (
        proc.stderr.splitlines()
    )
    assert "  unreached module: app.plugins.entry" in proc.stderr.splitlines()


def test_declared_entrypoint_that_does_not_exist_fails(tmp_path: pathlib.Path) -> None:
    proc = _run(tmp_path, LIVE_TREE, _declaration((*ROOTS, ("app.clii", "a typo"))))
    assert proc.returncode == 1
    assert proc.stderr.splitlines()[1:] == ["  declared entrypoint is not a module of app: app.clii"]


def test_malformed_declaration_is_refused_before_any_graph_is_built(tmp_path: pathlib.Path) -> None:
    duplicate = _declaration((*ROOTS, ROOTS[0]))
    proc = _run(tmp_path, LIVE_TREE, duplicate)
    assert proc.returncode == 2
    assert "entrypoints declared more than once: ['app.cli']" in proc.stderr

    missing_reason = 'packages = ["app"]\n[[entrypoints]]\nmodule = "app.cli"\n'
    proc = _run(tmp_path, LIVE_TREE, missing_reason)
    assert proc.returncode == 2
    assert "must have exactly the keys module and launched_by" in proc.stderr
