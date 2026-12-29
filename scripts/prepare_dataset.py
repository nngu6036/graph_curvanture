#!/usr/bin/env python3
"""Prepare and verify a dataset under the output data directory."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.graph_pipeline import main


if __name__ == "__main__":
    main("prepare", __doc__)
