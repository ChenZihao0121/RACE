"""Compatibility exports for the canonical RACE training entry point."""

from .train import build_arg_parser, main, train

__all__ = ["build_arg_parser", "main", "train"]
