#!/bin/bash
# Train the Buffett model on Northeastern's Explorer cluster (one A100, gpu-short partition).
#
# One-time setup on a login node:
#   module load anaconda3/2024.06
#   conda create -y -p ~/envs/buffett python=3.11
#   ~/envs/buffett/bin/pip install torch tiktoken numpy requests tqdm matplotlib tensorflow-cpu yfinance pandas
#   put data/buffett-data.json in this folder (OnDemand Files app -> Upload); mkdir -p logs
#
# Submit (from this folder):   sbatch explorer_train.sbatch            # GPT-2 774M
#                              MODEL=355M sbatch explorer_train.sbatch
# Watch:                       squeue -u $USER ;  tail -f logs/train-<jobid>.out
#
# The trained model (buffett-gpt2-<size>.pth) loads in Colab on a T4 for testing.

#SBATCH --job-name=buffett-train
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:55:00
#SBATCH --output=logs/train-%j.out

set -euo pipefail
MODEL=${MODEL:-774M}
PY=~/envs/buffett/bin/python
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv

$PY update_dataset.py --data data/buffett-data.json
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY buffett_finetune.py \
    --data data/buffett-data.json --model "$MODEL" --epochs 1 --batch-size 2 --upsample 3 \
    --out "buffett-gpt2-$MODEL.pth"
$PY evaluate.py --model-path "buffett-gpt2-$MODEL.pth" | tee "results/eval-$MODEL-$SLURM_JOB_ID.txt"
