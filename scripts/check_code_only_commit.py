#!/usr/bin/env python3
"""Refuse a Git commit payload that contains benchmark data or credentials."""

from __future__ import annotations

import subprocess
from pathlib import Path


FORBIDDEN_PREFIXES = (
    "GDVbench/data/",
    "GDVbench/sop/",
    "GDVbench/documents/content/",
    "GDVbench/documents/img/",
    "data/papersearchqa/",
    "data/retro/",
)
FORBIDDEN_FILES = {
    ".env",
    "GDVbench/checksums.sha256",
}
ALLOWED_PLACEHOLDERS = {
    "GDVbench/documents/content/.gitkeep",
    "GDVbench/documents/img/.gitkeep",
}
SECRET_SUFFIXES = {".key", ".pem"}


def git_lines(root: Path, *args: str) -> list[str]:
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    try:
        tracked = git_lines(root, "ls-files")
    except (subprocess.CalledProcessError, FileNotFoundError) as error:
        raise SystemExit(
            "RACE is not a Git repository yet. Run `git init -b main` first."
        ) from error

    forbidden = sorted(
        path
        for path in tracked
        if path not in ALLOWED_PLACEHOLDERS
        and (
            path in FORBIDDEN_FILES
            or path.endswith(tuple(SECRET_SUFFIXES))
            or path.startswith(FORBIDDEN_PREFIXES)
            or Path(path).name.startswith(".env.")
        )
    )
    if forbidden:
        print("Code-only check failed. These tracked files must not be pushed:")
        for path in forbidden:
            print(f"- {path}")
        raise SystemExit(1)

    print(f"Code-only check passed: {len(tracked)} tracked files, no dataset payload.")


if __name__ == "__main__":
    main()
