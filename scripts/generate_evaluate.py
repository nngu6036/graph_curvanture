#!/usr/bin/env python3
"""Restore a flow and its curvature MLP, save generated graphs and compute metrics."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.graph_pipeline import main


if __name__ == "__main__":
    main("evaluate", __doc__)
