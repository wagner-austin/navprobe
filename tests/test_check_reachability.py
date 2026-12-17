"""tools/check_reachability.py, run as the check runs it: a child process over a synthetic package."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

GUARD = pathlib.Path(__file__).resolve().parents[1] / "tools" / "check_reachability.py"

# app.cli -> app.core -(relative)-> app.util. app.plugins.entry is reached as a root, which
# runs app/plugins/__init__.py, whose import is the only route to app.plugins.registered.
# app.core imports app.typed_only under TYPE_CHECKING only, which never runs. Both roots
# have the __main__ block that makes `python -m` run them.
MAIN_BLOCK = 'if __name__ == "__main__":\n    raise SystemExit(0)\n'
LIVE_TREE: dict[str, str] = {
    "app/__init__.py": "",
    "app/cli.py": "import app.core\n" + MAIN_BLOCK,
    "app/core.py": (
        "from typing import TYPE_CHECKING\n"
        "from . import util\n"
        "if TYPE_CHECKING:\n"
        "    from app import typed_only\n"
    ),
    "app/util.py": "",
    "app/plugins/__init__.py": "from app.plugins import registered\n",
    "app/plugins/registered.py": "",
    "app/plugins/entry.py": MAIN_BLOCK,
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
    files["app/cli.py"] = "import app.core\nimport app.typed_only\n" + MAIN_BLOCK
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


def test_a_main_block_outside_the_declaration_is_an_undeclared_entrypoint(tmp_path: pathlib.Path) -> None:
    # app.tool is reached through app.core, but its own command line is launched by nothing declared.
    files = dict(LIVE_TREE)
    files["app/tool.py"] = "import app.util\n" + MAIN_BLOCK
    files["app/core.py"] = "from . import util, tool\n"
    proc = _run(tmp_path, files, _declaration(ROOTS))
    assert proc.returncode == 1
    assert proc.stderr.splitlines()[1:] == [
        "  undeclared entrypoint: app.tool has a __main__ block; declare what launches it or remove the block",
    ]


def test_a_declared_entrypoint_without_a_main_block_runs_nothing(tmp_path: pathlib.Path) -> None:
    files = dict(LIVE_TREE)
    files["app/plugins/entry.py"] = "def main() -> None:\n    pass\n"
    proc = _run(tmp_path, files, _declaration(ROOTS))
    assert proc.returncode == 1
    assert proc.stderr.splitlines()[1:] == [
        "  declared entrypoint has no __main__ block, so launching it runs nothing: app.plugins.entry",
    ]


def test_a_package_main_module_is_launchable_without_a_main_block(tmp_path: pathlib.Path) -> None:
    files = dict(LIVE_TREE)
    files["app/__main__.py"] = "import app.cli\n"
    proc = _run(tmp_path, files, _declaration((*ROOTS, ("app.__main__", "python -m app"))))
    assert proc.returncode == 0, proc.stderr
    # The seven LIVE_TREE modules and app.__main__.
    assert proc.stdout.strip() == "REACHABILITY OK: all 8 modules of app are reached from 3 declared entrypoints"


# A shared package lib, imported by a consumer project svc whose source sits outside this
# environment's path: svc.cli uses lib.used, svc.orphan is svc's own business, and nothing
# imports lib.spare.
SHARED_TREE: dict[str, str] = {
    "lib/__init__.py": "",
    "lib/used.py": "",
    "lib/stage.py": MAIN_BLOCK,
}
CONSUMER_TREE: dict[str, str] = {
    "svc/__init__.py": "",
    "svc/cli.py": "import lib.used\n" + MAIN_BLOCK,
    "svc/orphan.py": "",
}
SHARED_DECLARATION = (
    'packages = ["lib"]\n'
    '[[entrypoints]]\nmodule = "lib.stage"\nlaunched_by = "the operator"\n'
    '[[consumers]]\ndeclaration = "consumer/reachability.toml"\nsource_root = "consumer/src"\n'
)


def _run_shared(
    tmp_path: pathlib.Path, shared: dict[str, str], consumer_declaration: str, declaration: str = SHARED_DECLARATION
) -> subprocess.CompletedProcess[str]:
    for rel, body in CONSUMER_TREE.items():
        path = tmp_path / "consumer" / "src" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    (tmp_path / "consumer" / "reachability.toml").write_text(consumer_declaration, encoding="utf-8")
    return _run(tmp_path, shared, declaration)


CONSUMER_DECLARATION = 'packages = ["svc"]\n[[entrypoints]]\nmodule = "svc.cli"\nlaunched_by = "the operator"\n'


def test_a_shared_module_reached_only_through_a_consumer_is_reached(tmp_path: pathlib.Path) -> None:
    # svc.orphan is unreached, but svc is its own check's business, not the shared package's.
    proc = _run_shared(tmp_path, SHARED_TREE, CONSUMER_DECLARATION)
    assert proc.returncode == 0, proc.stderr
    # lib, lib.used, lib.stage; roots lib.stage and svc.cli.
    assert proc.stdout.strip() == (
        "REACHABILITY OK: all 3 modules of lib are reached from 2 declared entrypoints (1 of them in consumers svc)"
    )


def test_a_shared_module_no_consumer_imports_is_unreached(tmp_path: pathlib.Path) -> None:
    proc = _run_shared(tmp_path, {**SHARED_TREE, "lib/spare.py": ""}, CONSUMER_DECLARATION)
    assert proc.returncode == 1
    assert proc.stderr.splitlines()[1:] == ["  unreached module: lib.spare"]


def test_a_package_checked_by_both_a_consumer_and_its_shared_declaration_is_refused(tmp_path: pathlib.Path) -> None:
    overlapping = CONSUMER_DECLARATION.replace('["svc"]', '["svc", "lib"]')
    proc = _run_shared(tmp_path, SHARED_TREE, overlapping)
    assert proc.returncode == 2
    assert "also checks ['lib']; each package is checked by exactly one declaration" in proc.stderr

    nested = CONSUMER_DECLARATION + '[[consumers]]\ndeclaration = "x.toml"\nsource_root = "src"\n'
    proc = _run_shared(tmp_path, SHARED_TREE, nested)
    assert proc.returncode == 2
    assert "a consumer declares consumers of its own" in proc.stderr

    no_roots = 'packages = ["lib"]\n'
    proc = _run_shared(tmp_path, SHARED_TREE, CONSUMER_DECLARATION, no_roots)
    assert proc.returncode == 2
    assert "declares no entrypoints and no consumers" in proc.stderr


def test_malformed_declaration_is_refused_before_any_graph_is_built(tmp_path: pathlib.Path) -> None:
    duplicate = _declaration((*ROOTS, ROOTS[0]))
    proc = _run(tmp_path, LIVE_TREE, duplicate)
    assert proc.returncode == 2
    assert "entrypoints declared more than once: ['app.cli']" in proc.stderr

    missing_reason = 'packages = ["app"]\n[[entrypoints]]\nmodule = "app.cli"\n'
    proc = _run(tmp_path, LIVE_TREE, missing_reason)
    assert proc.returncode == 2
    assert "must have exactly the keys module and launched_by" in proc.stderr
