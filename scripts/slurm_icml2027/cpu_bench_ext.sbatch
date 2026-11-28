#!/bin/bash
#SBATCH --job-name=c2tf-bench-cpu
#SBATCH --partition=c-80-255
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY="$PWD/.ext_venv/bin/python"

export PYTHONPATH="$PWD"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4

"$PY" -u scripts/slurm_icml2027/bench_ext_cpu.py
