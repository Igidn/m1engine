"""Command-line packer/verifier for GGUF shard bundles.

Usage:
    python3 -m tools.q4m.cli pack <shard...> --out DIR
    python3 -m tools.q4m.cli verify DIR

``pack`` writes ``core_resident.bin``, ``experts_4k.bin``,
``expert_index.bin``, ``engram_ple.bin``, and ``manifest.json`` into
DIR.  ``verify`` re-checks a bundle directory against its manifest.
Both exit nonzero and print the reason to stderr on error.
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from .gguf_reader import GGUFError
from .layout import PackError
from .pack import pack, verify

__all__ = ["main"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tools.q4m.cli",
        description="Pack GGUF shards into a runtime bundle, or verify one.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    pack_parser = sub.add_parser("pack", help="pack GGUF shards into a bundle directory")
    pack_parser.add_argument("shards", nargs="+", help="one or more GGUF shard files")
    pack_parser.add_argument("--out", required=True, help="output bundle directory")

    verify_parser = sub.add_parser("verify", help="verify a packed bundle directory")
    verify_parser.add_argument("bundle", help="bundle directory containing manifest.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "pack":
            manifest = pack(args.shards, args.out)
            data = manifest.to_dict()
            print(
                f"packed {data['totals']['tensor_count']} tensors, "
                f"{len(data['experts'])} experts into {args.out}"
            )
            return 0
        manifest = verify(args.bundle)
        data = manifest.to_dict()
        print(
            f"bundle ok: {data['totals']['tensor_count']} tensors, "
            f"{len(data['experts'])} experts"
        )
        return 0
    except (PackError, GGUFError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
