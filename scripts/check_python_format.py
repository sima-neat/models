#!/usr/bin/env python3
"""Check whole Python files changed since the branch split from the target.

Run from the repository root with the development dependencies installed:
    python scripts/check_python_format.py origin/develop [--fix]
"""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="target branch or commit")
    parser.add_argument("--fix", action="store_true", help="format the changed files in place")
    args = parser.parse_args()

    # Treat a rename as a deletion and an addition so only its destination is checked.
    changed = git_python_files("diff", "--name-only", "--no-renames", "--diff-filter=AMT", "--merge-base", args.base)
    # Ruff accepts explicitly named files even when .gitignore excludes them.
    ignored = git_python_files("ls-files", "--cached", "--ignored", "--exclude-per-directory=.gitignore")
    files = [path for path in sorted(changed - ignored) if not path.is_symlink() and path.is_file()]
    if not files:
        return 0

    command = [sys.executable, "-m", "ruff", "format", "--force-exclude"]
    if not args.fix:
        command.append("--check")

    result = subprocess.run([*command, "--", *files])
    if result.returncode == 1 and not args.fix:
        print(
            "To fix formatting, activate the development environment and run\n"
            f"  python scripts/check_python_format.py {shlex.quote(args.base)} --fix",
            file=sys.stderr,
        )

    return result.returncode


def git_python_files(*args: str) -> set[Path]:
    patterns = ["*.py", ":(exclude)skills/sima-compile-model/scripts/**"]
    result = subprocess.run(["git", *args, "-z", "--", *patterns], stdout=subprocess.PIPE)
    if result.returncode:
        raise SystemExit(result.returncode)

    return {Path(name) for name in os.fsdecode(result.stdout).split("\0") if name}


if __name__ == "__main__":
    sys.exit(main())
