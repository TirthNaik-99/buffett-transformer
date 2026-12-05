#!/bin/bash
# Train the Buffett model on Northeastern's Explorer cluster (one A100, gpu-short partition).
#
# One-time setup on a login node:
#   module load anaconda3/2024.06
#   conda create -y -p ~/envs/buffett python=3.11
#   ~/envs/buffett/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128   # driver supports CUDA 12.8
#   ~/envs/buffett/bin/pip install tiktoken numpy requests tqdm matplotlib tensorflow-cpu yfinance pandas
#   (run the installs as a job, e.g. sbatch -p short --mem=16G --wrap "...": login nodes kill big installs)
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
PY=${PY:-~/envs/buffett/bin/python}   # PY=/path/to/python sbatch ... for another environment
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
export PYTHONUNBUFFERED=1   # show training progress in the log as it happens
$PY -c "import torch, sys; ok = torch.cuda.is_available(); print('CUDA available:', ok); sys.exit(0 if ok else 'PyTorch cannot use the GPU (check the CUDA version of the torch install)')"

$PY update_dataset.py --data data/buffett-data.json
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY buffett_finetune.py \
    --data data/buffett-data.json --model "$MODEL" --epochs 1 --batch-size 2 --upsample 3 \
    --out "buffett-gpt2-$MODEL.pth"
$PY evaluate.py --model-path "buffett-gpt2-$MODEL.pth" | tee "results/eval-$MODEL-$SLURM_JOB_ID.txt"
