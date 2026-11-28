#!/bin/bash
#SBATCH --job-name=c2tf-ext-dl
#SBATCH --partition=c-80-255
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY="$PWD/.ext_venv/bin/python"

export PYTHONPATH="$PWD"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false

WORKERS="${EXT_WORKERS:-28}"
"$PY" -u scripts/slurm_icml2027/export_ext_dl_baselines.py --model "${EXT_MODEL:-all}" --workers "$WORKERS" --threads-per-worker 2
