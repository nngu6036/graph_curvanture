#!/usr/bin/env python3
"""Run AF4 preparation, training, generation and evaluation from a script.

Examples (run from the repository root):
    python scripts/run_af4_flow.py --help
    python scripts/run_af4_flow.py train --config configs/experiments/af4_batch.yaml \
        --run-dir outputs/af4/community_small_seed7
"""
from pathlib import Path
import sys


REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "src"))

from af4_flow.cli import main


if __name__ == "__main__":
    main()
