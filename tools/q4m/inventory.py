"""Command-line tensor inventory for GGUF shards.

Usage:
    python3 -m tools.q4m.inventory <shard1> [<shard2> ...]

Prints a deterministic JSON inventory (indent 2, sorted keys) to
stdout.  Shards are reported by basename.  Only headers and tensor
tables are parsed; tensor payloads are never loaded.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .gguf_reader import GGUFError, inventory, read_all

__all__ = ["inventory", "main"]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tools.q4m.inventory",
        description=(
            "Print a JSON inventory of GGUF tensor names, quant types, "
            "shapes, sizes, and file offsets without loading tensor payloads."
        ),
    )
    parser.add_argument(
        "shards",
        nargs="+",
        help="one or more GGUF shard files",
    )
    args = parser.parse_args(argv)
    try:
        result = inventory(read_all(args.shards))
    except (GGUFError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
