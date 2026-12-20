#!/usr/bin/env python3
"""Repository entry point for the offline native Qwen2 bundle packer."""

from pathlib import Path
import sys


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from shieldtorch.pack_qwen2 import main as pack

    return pack()


if __name__ == "__main__":
    raise SystemExit(main())
