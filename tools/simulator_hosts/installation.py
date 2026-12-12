"""Checks a simulator host runs before it serves: its installed packages against its pins, and the machine's cores."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from importlib import metadata
from pathlib import Path

from packaging.version import InvalidVersion, Version


def pins(constraints: str) -> dict[str, str]:
    """Each `name==version` line of a pin file by its normalized name; lines starting with # are comments."""
    pinned = {}
    for line in constraints.splitlines():
        if line.strip() and not line.startswith("#"):
            name, version = line.split("==")
            pinned[_normalized(name)] = version.strip()
    return pinned


def installed_mismatches(pinned: dict[str, str], installed_version: Callable[[str], str | None]) -> list[str]:
    """Each pinned package whose installed version differs, ignoring a local label such as +cpu.

    Versions compare as pip compares them: a package may record 0.1.1-2209072238 for the pinned 0.1.1.post2209072238.
    """
    mismatches = []
    for name, version in pinned.items():
        installed = installed_version(name)
        if installed is None or _public(installed) != _public(version):
            mismatches.append(f"{name}: installed {installed or 'nothing'}, pinned {version}")
    return mismatches


def installed_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def physical_cores() -> int:
    """The machine's physical cores, counting each group of hyperthreads once."""
    groups = {path.read_text().strip()
              for path in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology/core_cpus_list")}
    return len(groups) or os.cpu_count() or 1


def _public(version: str) -> str:
    try:
        return Version(version).public
    except InvalidVersion:
        return version.split("+")[0]


def _normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip()).lower()
