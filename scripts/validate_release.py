#!/usr/bin/env python3
"""Validate the code-only repository and optionally validate local datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import pandas as pd


EXPECTED = {
    "train": {"rows": 144, "inputs": 100, "papers": 92},
    "validation": {"rows": 143, "inputs": 100, "papers": 100},
    "test": {"rows": 276, "inputs": 200, "papers": 199},
}
# All three SOP names resolve to the same prompt in the paper's release.
SOP_SHA256 = "03e73665a9c8757d4ee97e5333cdfb78971bac1ff2ddfb0c31689eb7dc3ddbf5"
PAPER_FILE_SHA256 = {
    "data/train.csv": "0c3118bda661ed9eed524ccf6bb8c709ab2de881257b32d74e61783e2abe731b",
    "data/validation.csv": "b5e445ceddb6c7031da4a39a1d122547a77c0ce9f242d03244263a52a80dff8c",
    "data/test.csv": "1283b90a94443897aae1b7075d7e52f0d6a03b2bcd54f906d4a5d04af4d3085f",
    "sop/SOP9.md": SOP_SHA256,
    "sop/SOP10.md": SOP_SHA256,
    "sop/SOP11.md": SOP_SHA256,
}
KEY_COLUMNS = ["Gene", "Disease", "MOI", "Reference_PMID"]
REQUIRED_COLUMNS = {
    "Gene",
    "Disease",
    "Label",
    "Experimental_Category",
    "Reference_PMID",
    "Explanation",
    "Points",
    "Default_Points",
    "MOI",
    "SOP",
}
TEXT_SUFFIXES = {
    "",
    ".example",
    ".gitignore",
    ".json",
    ".md",
    ".py",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
PRIVATE_PATTERNS = {
    "macOS home path": re.compile("/" + r"Users/[^/\s]+/"),
    "Linux home path": re.compile("/" + r"home/[^/\s]+/"),
    "managed-workspace path": re.compile("model" + "arts", re.IGNORECASE),
    "private key": re.compile(r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY"),
    "API-key-shaped value": re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    "internal package name": re.compile(r"\b" + "my" + r"agent\b", re.IGNORECASE),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def input_keys(frame: pd.DataFrame) -> Set[Tuple[str, ...]]:
    normalized = frame[KEY_COLUMNS].fillna("").astype(str)
    return set(normalized.itertuples(index=False, name=None))


def validate_splits(gdvbench_root: Path) -> List[str]:
    errors: List[str] = []
    key_sets: Dict[str, Set[Tuple[str, ...]]] = {}

    for split, expected in EXPECTED.items():
        path = gdvbench_root / "data" / f"{split}.csv"
        if not path.is_file():
            errors.append(f"missing split: {path}")
            continue

        frame = pd.read_csv(path, dtype=str).fillna("")
        missing = REQUIRED_COLUMNS.difference(frame.columns)
        if missing:
            errors.append(f"{split}: missing columns {sorted(missing)}")
            continue

        keys = input_keys(frame)
        papers = frame["Reference_PMID"].astype(str).nunique()
        key_sets[split] = keys

        actual = {
            "rows": len(frame),
            "inputs": len(keys),
            "papers": int(papers),
        }
        for metric, expected_value in expected.items():
            if actual[metric] != expected_value:
                errors.append(
                    f"{split}: expected {metric}={expected_value}, got {actual[metric]}"
                )

    split_names = sorted(key_sets)
    for index, left in enumerate(split_names):
        for right in split_names[index + 1 :]:
            overlap = key_sets[left].intersection(key_sets[right])
            if overlap:
                errors.append(
                    f"{left}/{right}: {len(overlap)} overlapping benchmark inputs"
                )

    for sop_name in ("SOP9.md", "SOP10.md", "SOP11.md"):
        path = gdvbench_root / "sop" / sop_name
        if not path.is_file():
            errors.append(f"missing SOP: {path}")

    return errors


def iter_public_text_files(public_root: Path) -> Iterable[Path]:
    ignored_parts = {
        ".git",
        ".pytest_cache",
        ".venv",
        "__pycache__",
        "documents",
        "results",
    }
    local_only_prefixes = {
        ("GDVbench", "data"),
        ("GDVbench", "sop"),
        ("GDVbench", "documents", "content"),
        ("GDVbench", "documents", "img"),
        ("data", "papersearchqa"),
        ("data", "retro"),
    }
    for path in public_root.rglob("*"):
        if not path.is_file() or ignored_parts.intersection(path.parts):
            continue
        relative_parts = path.relative_to(public_root).parts
        if any(
            relative_parts[: len(prefix)] == prefix
            for prefix in local_only_prefixes
        ):
            continue
        if relative_parts == ("PORTING_NOTES.md",):
            continue
        if path.suffix.lower() in TEXT_SUFFIXES or path.name in {".gitignore"}:
            yield path


def scan_private_information(public_root: Path) -> List[str]:
    errors: List[str] = []
    for path in iter_public_text_files(public_root):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for label, pattern in PRIVATE_PATTERNS.items():
            match = pattern.search(text)
            if match:
                relative = path.relative_to(public_root)
                line = text.count("\n", 0, match.start()) + 1
                errors.append(f"{relative}:{line}: possible {label}")
    return errors


def validate_checksums(gdvbench_root: Path) -> List[str]:
    errors: List[str] = []
    for relative_name, expected_hash in PAPER_FILE_SHA256.items():
        path = gdvbench_root / relative_name
        if not path.is_file():
            errors.append(f"checksum target missing: {relative_name}")
            continue
        actual_hash = sha256(path)
        if actual_hash != expected_hash:
            errors.append(f"checksum mismatch: {relative_name}")
    return errors


def load_records(path: Path) -> List[dict]:
    if path.suffix == ".jsonl":
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"expected a list of records: {path}")
    return payload


def validate_external_splits(public_root: Path) -> List[str]:
    errors: List[str] = []
    task_specs = {
        "papersearchqa": {
            "train": ("train.json", 100),
            "validation": ("validation.json", 100),
            "test": ("test.json", 200),
        },
        "retro": {
            "train": ("train.jsonl", 50),
            "validation": ("validation.jsonl", 50),
            "test": ("test.jsonl", 100),
        },
    }

    for task, splits in task_specs.items():
        seen_identities: Dict[str, Set[str]] = {}
        identity_field = "target_molecule" if task == "retro" else "sample_id"
        for split, (filename, expected_count) in splits.items():
            path = public_root / "data" / task / filename
            if not path.is_file():
                errors.append(f"missing {task} split: {path}")
                continue
            try:
                records = load_records(path)
            except (ValueError, json.JSONDecodeError) as error:
                errors.append(f"{task}/{split}: {error}")
                continue
            if len(records) != expected_count:
                errors.append(
                    f"{task}/{split}: expected {expected_count} records, got {len(records)}"
                )
            sample_ids = {
                str(record.get("sample_id", "")).strip()
                for record in records
                if str(record.get("sample_id", "")).strip()
            }
            if len(sample_ids) != len(records):
                errors.append(f"{task}/{split}: missing or duplicate sample_id values")
            identities = {
                str(record.get(identity_field, "")).strip()
                for record in records
                if str(record.get(identity_field, "")).strip()
            }
            if len(identities) != len(records):
                errors.append(
                    f"{task}/{split}: missing or duplicate {identity_field} values"
                )
            seen_identities[split] = identities

        split_names = sorted(seen_identities)
        for index, left in enumerate(split_names):
            for right in split_names[index + 1 :]:
                overlap = seen_identities[left].intersection(seen_identities[right])
                if overlap:
                    errors.append(
                        f"{task} {left}/{right}: {len(overlap)} overlapping sample IDs"
                    )

    chembl_path = public_root / "data" / "retro" / "chembl_test.jsonl"
    if not chembl_path.is_file():
        errors.append(f"missing ChEMBL test split: {chembl_path}")
    else:
        chembl_records = load_records(chembl_path)
        if len(chembl_records) != 100:
            errors.append(
                f"retro/chembl_test: expected 100 records, got {len(chembl_records)}"
            )
    return errors


def build_parser() -> argparse.ArgumentParser:
    public_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gdvbench-root",
        type=Path,
        default=public_root / "GDVbench",
    )
    parser.add_argument(
        "--public-root",
        type=Path,
        default=public_root,
    )
    parser.add_argument(
        "--with-gdvbench-data",
        action="store_true",
        help="also validate local GDVBench splits, SOPs, and checksums",
    )
    parser.add_argument(
        "--with-external-data",
        action="store_true",
        help="also validate locally prepared PaperSearchQA and Retro-R1 splits",
    )
    parser.add_argument("--skip-code-scan", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    errors: List[str] = []
    if args.with_gdvbench_data:
        errors.extend(validate_splits(args.gdvbench_root))
        errors.extend(validate_checksums(args.gdvbench_root))
    if args.with_external_data:
        errors.extend(validate_external_splits(args.public_root))
    if not args.skip_code_scan:
        errors.extend(scan_private_information(args.public_root))

    if errors:
        print("Release validation failed:")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)

    print("Release validation passed.")
    print("- code/privacy scan: passed" if not args.skip_code_scan else "- code scan: skipped")
    if args.with_gdvbench_data:
        for split, expected in EXPECTED.items():
            print(
                f"- GDVBench {split}: {expected['inputs']} inputs, "
                f"{expected['rows']} rows, {expected['papers']} papers"
            )
    else:
        print("- GDVBench data validation: skipped (code-only mode)")
    if args.with_external_data:
        print("- external benchmark split validation: passed")
    else:
        print("- external benchmark data validation: skipped (code-only mode)")


if __name__ == "__main__":
    main()
