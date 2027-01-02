#!/usr/bin/env python3
"""Run the DeFoG baseline from the project root."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts.baselines.defog import DeFoGWrapper
from scripts.baselines.wrapper import main


if __name__ == "__main__":
    main(DeFoGWrapper)
