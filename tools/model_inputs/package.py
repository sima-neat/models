"""Present the exact files selected by a benchmark as one extracted model package."""

from __future__ import annotations

import re
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

# naming-conventions.yaml: a build names its archive <model_id>_<variant_id>[_<component_id>]_mpk.tar.gz,
# and every variant ID starts with a precision token such as w8a8.
BUILD_ARCHIVE = re.compile(r"(?P<model_id>.+?)_w\d+a\d+(?:_.+)?_mpk\.tar\.gz")


def runtime_directory(
    mpk: Path, resources: Path | None, *, component: str, folder: str, marker: str
) -> Path:
    """Find runtime files in the supplied resources, installed package or local build."""
    # A stage may receive only licenses under --resources. A local build splits MPKs by component.
    roots = [resources, mpk.parent]
    if mpk.parent.name == component:
        roots.append(mpk.parent.parent)
    for root in roots:
        if root is not None:
            for candidate in (root / folder, root):
                if (candidate / marker).is_file():
                    return candidate
    raise FileNotFoundError(f"no {marker} in resources {resources} or beside {mpk}")


@contextmanager
def model_package(
    model_id: str, mpks: Mapping[str, Path], runtime_dirs: Mapping[str, Path] | None = None
) -> Iterator[Path]:
    """Keep the package available through the last measurement, including lazy file reads.

    An installed package already has the right layout. Stage jobs may supply
    renamed components or separate runtime directories. Link only those inputs
    into a private directory so an adjacent build cannot change the selection.
    """
    if not mpks:
        raise ValueError(f"{model_id} needs at least one component")
    archives = {}
    selected = {}
    prefixes = set()
    all_named = True
    for role, path in mpks.items():
        if Path(role).name != role or Path(model_id).name != model_id:
            raise ValueError(f"invalid package entry: {model_id}/{role}")
        path = Path(path).absolute()
        if not path.is_file():
            raise FileNotFoundError(f"missing {role} archive: {path}")
        # Staging renames every archive, so check here what the original name says.
        for other_role, other in selected.items():
            if path.samefile(other):
                raise ValueError(f"{model_id} {other_role} and {role} use the same archive: {path}")
        build = BUILD_ARCHIVE.fullmatch(path.name)
        if build and build["model_id"] != model_id:
            raise ValueError(f"{model_id} {role} archive belongs to {build['model_id']}: {path}")
        suffix = "_mpk.tar.gz" if len(mpks) == 1 else f"_{role}_mpk.tar.gz"
        if path.name.startswith(f"{model_id}_") and path.name.endswith("_mpk.tar.gz"):
            if not path.match(f"{model_id}_?*{suffix}"):
                raise ValueError(f"unexpected {model_id} {role} archive: {path}")
            prefixes.add(path.name.removesuffix(suffix))
        else:
            # Explicit --mpk paths may have local names, including encoder_mpk.tar.gz.
            all_named = False
        archives[f"{model_id}_staged{suffix}"] = selected[role] = path
    if len(prefixes) > 1:
        raise ValueError(f"{model_id} components belong to different builds: {sorted(prefixes)}")

    assets = {name: Path(path).absolute() for name, path in (runtime_dirs or {}).items()}
    for name, path in assets.items():
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError(f"invalid package entry: {name!r}")
        if not path.is_dir():
            raise FileNotFoundError(f"missing {name} directory: {path}")
    root = next(iter(archives.values())).parent
    if (
        all_named
        and set(root.glob("*_mpk.tar.gz")) == set(archives.values())
        and all(root / name == path for name, path in assets.items())
    ):
        yield root
        return

    with tempfile.TemporaryDirectory() as folder:
        package_dir = Path(folder)
        for name, source in {**archives, **assets}.items():
            (package_dir / name).symlink_to(source)
        yield package_dir
