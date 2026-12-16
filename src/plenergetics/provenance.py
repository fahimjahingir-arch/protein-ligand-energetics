"""A machine-readable record of what a run actually read and ran on.

The AP-Net source, its pretrained weights and its dimer pickles state no licence upstream, so
none of them may be committed here. That is the whole reason this module exists: the inputs to
every result in this repository live outside it, and a reader who wants to check a number has
to be able to establish that they fetched the same bytes. A manifest of checksums, the pinned
commit and the interpreter versions is the substitute for vendoring the data.

Nothing here invents a provenance claim. Where a fact cannot be established from the files on
disk - whether the shipped weights are the ones the paper reported, for instance - the manifest
records what was checked and leaves the claim unmade.
"""
from __future__ import annotations

import hashlib
import os
import platform
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

#: Read in blocks: the AP-Net tarball is ~32 MB and the dimer pickles are larger still.
_BLOCK = 1 << 20


def sha256(path: str | Path) -> str:
    """Hex SHA-256 of a file, streamed rather than loaded."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(_BLOCK):
            h.update(chunk)
    return h.hexdigest()


def sha256_matches(path: str | Path, expected: str) -> bool:
    """Case-insensitive comparison, because checksums get pasted in either case."""
    return sha256(path).lower() == expected.strip().lower()


@dataclass(frozen=True)
class FileRecord:
    """One input file: which tree it came from, where inside it, its size and its digest.

    The path is stored relative to a named root rather than absolutely. An absolute path here
    would publish whoever ran it and their directory layout, and would be useless to a reader
    reproducing on another machine: what identifies the input is the root it belongs to, the
    path inside that root, and the digest. Where no root applies, the path is kept as given.
    """
    role: str
    path: str
    bytes: int
    sha256: str
    exists: bool = True
    root: str = ""

    @classmethod
    def of(cls, role: str, path: str | Path, *, root: str | Path = "",
           root_label: str = "") -> "FileRecord":
        p = Path(path)
        shown = str(p)
        if root:
            try:
                shown = Path(p).resolve().relative_to(Path(root).resolve()).as_posix()
            except ValueError:
                # Not under the root it was declared against: say so rather than silently
                # falling back to an absolute path that leaks the layout.
                shown = f"<outside {root_label or 'root'}>/{p.name}"
        if not p.is_file():
            return cls(role=role, path=shown, bytes=0, sha256="", exists=False,
                       root=root_label)
        return cls(role=role, path=shown, bytes=p.stat().st_size, sha256=sha256(p),
                   root=root_label)


def interpreter() -> dict:
    """Versions that can change a number: the interpreter and the libraries that touch data."""
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("numpy", "pandas", "scipy", "matplotlib", "yaml"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            out[name] = "absent"
    return out


def manifest(files: list[FileRecord], *, pinned_commit: str = "",
             expected: dict[str, str] | None = None, notes: str = "") -> dict:
    """Assemble the record, and state for each expected checksum whether it was met.

    ``expected`` maps a role to the checksum that role is supposed to have. A role with no
    expectation is reported as ``unverified`` rather than as a pass: silence is not a check.
    """
    expected = expected or {}
    checks = {}
    by_role = {f.role: f for f in files}
    for role, want in expected.items():
        got = by_role.get(role)
        if got is None or not got.exists:
            checks[role] = {"status": "missing", "expected": want, "got": ""}
        elif got.sha256.lower() == want.strip().lower():
            checks[role] = {"status": "ok", "expected": want, "got": got.sha256}
        else:
            checks[role] = {"status": "MISMATCH", "expected": want, "got": got.sha256}
    for role in by_role:
        checks.setdefault(role, {"status": "unverified", "expected": "", "got": by_role[role].sha256})
    return {
        "pinned_commit": pinned_commit,
        "files": [asdict(f) for f in files],
        "checksum_checks": checks,
        "all_expected_met": all(c["status"] == "ok" for c in checks.values() if c["expected"]),
        "unverified_roles": sorted(r for r, c in checks.items() if c["status"] == "unverified"),
        "environment": interpreter(),
        "notes": notes,
    }


def expand_env(value: str) -> str:
    """Substitute ``${NAME}`` from the environment, raising on an unset one.

    Config paths are written against an environment variable so no machine's folder layout, or
    its user name, is committed. An unset variable has to stop the run: expanding it to an empty
    string would send the read somewhere real and confusing, like ``/src/...``.
    """
    missing = [m for m in re.findall(r"\$\{(\w+)\}", str(value)) if m not in os.environ]
    if missing:
        raise KeyError(f"config path {value!r} needs {missing} in the environment; "
                       "set it to where the run-time download landed")
    return re.sub(r"\$\{(\w+)\}", lambda m: os.environ[m.group(1)], str(value))
