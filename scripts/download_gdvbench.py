#!/usr/bin/env python3
"""Download a GDVBench annotation release from Hugging Face."""

from __future__ import annotations

import argparse
from pathlib import Path


ALLOW_PATTERNS = [
    "README.md",
    "data/*.csv",
    "sop/*.md",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True, help="ORG_OR_USER/GDVbench")
    parser.add_argument("--output", type=Path, default=Path("GDVbench"))
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise SystemExit(
            'Install release dependencies with: python -m pip install -e ".[huggingface]"'
        ) from error

    result = snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=str(args.output),
        allow_patterns=ALLOW_PATTERNS,
    )
    print(f"Downloaded GDVBench to: {result}")


if __name__ == "__main__":
    main()
