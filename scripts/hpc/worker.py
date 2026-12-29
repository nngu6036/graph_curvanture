#!/usr/bin/env python3
"""Scheduler-neutral worker. The phase index is zero-based."""
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.study import main


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print(
            "Usage: python scripts/hpc/worker.py ROOT --phase {validation,reporting} "
            "[--index N] [--device DEVICE] [--resume] [--replay]\n"
            "If omitted, the index comes from SLURM_ARRAY_TASK_ID."
        )
        sys.exit(0 if args else 2)
    if (
        not any(a == "--index" or a.startswith("--index=") for a in args)
        and "SLURM_ARRAY_TASK_ID" in os.environ
    ):
        args.extend(["--index", os.environ["SLURM_ARRAY_TASK_ID"]])
    main(["--root", args[0], "worker", *args[1:]])
