#!/bin/bash
#SBATCH --job-name=c2tf-pdb-650m
#SBATCH --partition=c-80-255
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY="$HOME/.conda/envs/rff/bin/python"

export PYTHONPATH="$PWD/deps:$PWD/third_party/RiNALMo-main:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false

"$PY" -u scripts/slurm_icml2027/eval_650m_pdb_cpu.py
