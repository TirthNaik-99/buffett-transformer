#!/bin/bash
# Train the Buffett model on Northeastern's Explorer cluster (one A100, gpu-short partition).
#
# The job builds its own Python environment on the GPU node's local disk each time
# (a few minutes): installing PyTorch onto the shared home or /scratch drives takes
# hours and runs out of time.
#
# Before the first run: put data/buffett-data.json in this folder (OnDemand Files app ->
# Upload) and run `mkdir -p logs`.
#
# Submit (from this folder):   sbatch explorer_train.sbatch            # GPT-2 774M
#                              MODEL=355M sbatch explorer_train.sbatch
#                              EPOCHS=2 OUT=774M-2ep.pth TAG=774M-2ep sbatch explorer_train.sbatch
#                              MODEL=1558M SAVE_HALF=1 sbatch --gres=gpu:h200:1 explorer_train.sbatch   # GPT-2 XL
# Watch:                       squeue -u $USER ;  tail -f logs/train-<jobid>.out
#
# The trained model (buffett-gpt2-<size>.pth) loads in Colab on a T4 for testing.

#SBATCH --job-name=buffett-train
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:59:00
#SBATCH --output=logs/train-%j.out

set -euo pipefail
export PYTHONUNBUFFERED=1   # show progress in the log as it happens
MODEL=${MODEL:-774M}
EPOCHS=${EPOCHS:-1}
OUT=${OUT:-buffett-gpt2-$MODEL.pth}
TAG=${TAG:-$MODEL}
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "$(date +%T) building the environment on local disk"

module load anaconda3/2024.06
ENV=${TMPDIR:-/tmp}/buffett-env-$SLURM_JOB_ID
python -m venv "$ENV"
PY=$ENV/bin/python
# This cluster's GPU driver supports CUDA 12.8, so use the cu128 PyTorch build.
$PY -m pip install -q --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128
$PY -m pip install -q --no-cache-dir tiktoken numpy requests tqdm matplotlib tensorflow-cpu yfinance pandas
$PY -c "import torch, sys; ok = torch.cuda.is_available(); print('torch', torch.__version__, 'CUDA available:', ok); sys.exit(0 if ok else 'PyTorch cannot use the GPU')"
echo "$(date +%T) environment ready"

if [ -z "${EVAL_ONLY:-}" ]; then   # EVAL_ONLY=1 scores an existing $OUT without training
    $PY update_dataset.py --data data/buffett-data.json
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY buffett_finetune.py \
        --data data/buffett-data.json --model "$MODEL" --epochs "$EPOCHS" --batch-size 2 --upsample 3 \
        --train-seed "${TRAIN_SEED:-123}" ${SAVE_HALF:+--save-half} \
        --out "$OUT" --results-dir "results/$TAG"
    echo "$(date +%T) training done, scoring"
fi
SEED=${SEED:-1}
$PY evaluate.py --model-path "$OUT" --seed "$SEED" | tee "results/eval-$TAG-s$SEED-$SLURM_JOB_ID.txt"
$PY evaluate.py --model-path "$OUT" --fresh --seed "$SEED" | tee "results/eval-fresh-$TAG-s$SEED-$SLURM_JOB_ID.txt"
$PY evaluate.py --model-path "$OUT" --fresh2 --seed "$SEED" | tee "results/eval-fresh2-$TAG-s$SEED-$SLURM_JOB_ID.txt"
rm -rf "$ENV"
