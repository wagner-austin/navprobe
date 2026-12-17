"""Files in sha256sum's format: one `<lowercase hex SHA-256>  <relative path>` line per file.

A staged harness copy lists its files this way, and every sealed run archive is sealed by a
SHA256SUMS.txt in the same format.
"""

from __future__ import annotations

import pathlib
from collections.abc import Sequence
from dataclasses import dataclass

_HEX_CHARS = frozenset("0123456789abcdef")


class Sha256SumsError(ValueError):
    """A sha256sum file with a malformed line, an absolute, escaping or repeated path, or no entries."""


@dataclass(frozen=True)
class Sha256SumsEntry:
    sha256: str
    rel: str


def render_sha256sums(entries: Sequence[Sha256SumsEntry]) -> bytes:
    """The file's bytes, its lines sorted by path."""
    return "".join(f"{e.sha256}  {e.rel}\n" for e in sorted(entries, key=lambda e: e.rel)).encode("utf-8")


def parse_sha256sums(path: pathlib.Path) -> list[Sha256SumsEntry]:
    """Every line of the file, in order; blank lines are skipped and any other line that breaks the format is refused."""
    entries: list[Sha256SumsEntry] = []
    seen: set[str] = set()
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        parts = ln.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64 or any(ch not in _HEX_CHARS for ch in parts[0]):
            raise Sha256SumsError(f"Malformed sha256sum line in {path}: {ln!r}")
        rel = parts[1].strip()
        rel_path = pathlib.PurePosixPath(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts or rel in seen:
            raise Sha256SumsError(f"Path is absolute, escapes the root or repeats in {path}: {rel!r}")
        seen.add(rel)
        entries.append(Sha256SumsEntry(sha256=parts[0], rel=rel))
    if not entries:
        raise Sha256SumsError(f"No entries in {path}")
    return entries
