#!/usr/bin/env bash
# Slurm passes root and phase positionally. Run from the repository root.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export WANDB_MODE=disabled
python scripts/hpc/worker.py "$1" --phase "$2" --device cuda --resume
