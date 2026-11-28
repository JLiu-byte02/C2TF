#!/bin/bash
#SBATCH --job-name=c2tf-v2-gpu
#SBATCH --partition=g-3090-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY="$HOME/.conda/envs/rff/bin/python"

export PYTHONPATH="$PWD/deps:$PWD/third_party/RiNALMo-main:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TOKENIZERS_PARALLELISM=false
export RNA_EVAL_SKIP_PRETRAINED=1

nvidia-smi
"$PY" -u scripts/slurm_icml2027/run_v2_worker_queue.py --role mixed --runs-dir runs --dp-workers 6
