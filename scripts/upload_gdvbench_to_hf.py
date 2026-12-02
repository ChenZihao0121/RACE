#!/usr/bin/env python3
"""Validate and upload the GDVBench release to a Hugging Face dataset repo."""

from __future__ import annotations

import argparse
from pathlib import Path

from validate_release import validate_checksums, validate_splits


UPLOAD_PATTERNS = [
    "README.md",
    "data/*.csv",
    "sop/*.md",
]


def build_parser() -> argparse.ArgumentParser:
    public_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True, help="ORG_OR_USER/GDVbench")
    parser.add_argument(
        "--source",
        type=Path,
        default=public_root / "GDVbench",
    )
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    errors = validate_splits(args.source)
    errors.extend(validate_checksums(args.source))
    if errors:
        for error in errors:
            print(f"- {error}")
        raise SystemExit("Refusing upload because validation failed.")

    visibility = "public" if args.public else "private"
    print(f"Repository: {args.repo_id}")
    print(f"Visibility: {visibility}")
    print(f"Source: {args.source.resolve()}")
    print("Included patterns:")
    for pattern in UPLOAD_PATTERNS:
        print(f"- {pattern}")

    if args.dry_run:
        print("Dry run complete; no network changes were made.")
        return

    if args.public and not args.yes:
        answer = input("Publish these files to a PUBLIC dataset? [y/N] ").strip().lower()
        if answer not in {"y", "yes"}:
            raise SystemExit("Public upload cancelled.")

    try:
        from huggingface_hub import HfApi
    except ImportError as error:
        raise SystemExit(
            'Install release dependencies with: python -m pip install -e ".[huggingface]"'
        ) from error

    api = HfApi()
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="dataset",
        private=True,
        exist_ok=True,
    )
    # Keep staging private while files are changing, including when reusing an
    # existing repository. Public visibility is applied only after upload.
    api.update_repo_settings(
        repo_id=args.repo_id,
        repo_type="dataset",
        private=True,
    )
    result = api.upload_folder(
        repo_id=args.repo_id,
        repo_type="dataset",
        folder_path=str(args.source),
        path_in_repo=".",
        allow_patterns=UPLOAD_PATTERNS,
        commit_message="Publish validated GDVBench release files",
    )
    if args.public:
        api.update_repo_settings(
            repo_id=args.repo_id,
            repo_type="dataset",
            private=False,
        )
    print(f"Upload complete: {result}")
    print(f"Final visibility: {visibility}")


if __name__ == "__main__":
    main()
