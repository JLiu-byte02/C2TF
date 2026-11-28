#!/bin/bash
#SBATCH --job-name=c2tf-pdb-ext
#SBATCH --partition=c-80-255
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY="$HOME/.conda/envs/rff/bin/python"

export PYTHONPATH="$PWD/deps:$PWD/third_party/RiNALMo-main:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false

echo "[1/4] Generating ViennaRNA thermodynamic .npz caches for PDB_test..."
"$PY" -u scripts/cache_thermo.py --inputs data/datasets/pdb_test.jsonl.gz --out data/thermo/unified --workers 32

echo "[2/4] Evaluating ViennaRNA & MXfold2 + installing sincfold / rna-fm..."
"$PY" -u scripts/slurm_icml2027/prep_pdb_and_ext_baselines.py
