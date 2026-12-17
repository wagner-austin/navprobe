"""The sha256sum-format reader shared by staged harness manifests and sealed archives."""

from __future__ import annotations

import pathlib

import pytest
from navprobe_harness.sha256sums import (
    Sha256SumsEntry,
    Sha256SumsError,
    parse_sha256sums,
    render_sha256sums,
)


def test_rendered_entries_read_back_sorted_by_path(tmp_path: pathlib.Path) -> None:
    entries = [Sha256SumsEntry(sha256="b" * 64, rel="src/b.py"), Sha256SumsEntry(sha256="a" * 64, rel="pyproject.toml")]
    path = tmp_path / "SHA256SUMS.txt"
    path.write_bytes(render_sha256sums(entries))
    assert path.read_text(encoding="utf-8") == f"{'a' * 64}  pyproject.toml\n{'b' * 64}  src/b.py\n"
    assert parse_sha256sums(path) == sorted(entries, key=lambda e: e.rel)


def test_blank_lines_are_skipped(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "SHA256SUMS.txt"
    path.write_text(f"\n{'c' * 64}  run/cell_record.json\n\n", encoding="utf-8")
    assert parse_sha256sums(path) == [Sha256SumsEntry(sha256="c" * 64, rel="run/cell_record.json")]


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("abc  src/a.py", "Malformed sha256sum line"),
        (f"{'A' * 64}  src/a.py", "Malformed sha256sum line"),
        (f"{'a' * 64}", "Malformed sha256sum line"),
        (f"{'a' * 64}  /etc/passwd", "absolute, escapes the root or repeats"),
        (f"{'a' * 64}  src/../../x.py", "absolute, escapes the root or repeats"),
        (f"{'a' * 64}  src/a.py\n{'b' * 64}  src/a.py", "absolute, escapes the root or repeats"),
        ("\n\n", "No entries in"),
    ],
)
def test_a_line_that_breaks_the_format_is_refused(tmp_path: pathlib.Path, text: str, reason: str) -> None:
    path = tmp_path / "SHA256SUMS.txt"
    path.write_text(text + "\n", encoding="utf-8")
    with pytest.raises(Sha256SumsError, match=reason):
        parse_sha256sums(path)
