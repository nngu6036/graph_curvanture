#!/usr/bin/env python3
"""Align source and target graphs by GW and train the configured flow."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.graph_pipeline import main


if __name__ == "__main__":
    main("train", __doc__)
