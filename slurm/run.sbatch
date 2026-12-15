#!/bin/bash
# Generic one-GPU job. Usage, from the repository root:
#   PYTHON=/path/to/python sbatch -J <name> slurm/run.sbatch experiments/run_fig1_right.py --prompt neutral --seed 0
# Use the transformers-4.x environment for Qwen experiments and the 5.x one for
# Gemma-4 / gpt-oss (experiments/run_mm*.py). Adjust partition/resources to your cluster.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export SERPER_TAG="${SLURM_JOB_NAME}"
export PYTHONUNBUFFERED=1
echo "job ${SLURM_JOB_ID} on $(hostname) gpu=${CUDA_VISIBLE_DEVICES:-?} start $(date)"
"${PYTHON:-python}" "$@"
echo "done $(date)"
