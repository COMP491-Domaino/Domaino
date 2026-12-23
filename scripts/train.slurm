#!/usr/bin/env bash
#SBATCH --job-name=domaino-train
#SBATCH --partition=kutem_gpu
#SBATCH --account=kutem
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/train-%j.out
#
# Train one model from a config file. Both stages use this script:
#
#   # Stage 1: pretrain on TED (about 9 GPU hours on an A100)
#   CONFIG=configs/pretrain_ted.json sbatch scripts/train.slurm
#
#   # Stage 2: fine-tune on CATH from the stage-1 checkpoint (about 12 GPU
#   # hours with AlphaFold inputs, 4 without)
#   CONFIG=configs/finetune_cath_alphafold.json \
#   INIT=data/processed/ted_pretrain_v3/checkpoints_t41/<run-id>-best.pt \
#   SEED=20260405 sbatch scripts/train.slurm
#
# Variables:
#   CONFIG          config file (required)
#   INIT            checkpoint to initialise from (sets init_checkpoint)
#   SEED            run seed; the released runs used 20260404, 20260405, 20260406
#   NAME            run name for the log and W&B
#   MAX_RUN_HOURS   stop after the first epoch that ends past this many hours,
#                   so the run finishes cleanly before --time (default 22)
#   WANDB_PROJECT   log to Weights & Biases; add WANDB_MODE=offline on nodes
#                   without internet and run `wandb sync` from the login node
#   EXTRA           further domaino.train.run options, for example
#                   EXTRA="--set learning_rate=0.0001 --set attention_layers=4"
#   PYTHON          interpreter (default python3)
#   TORCH_HOME      cache holding the ESM-2 weights
#
# Run `python -m domaino.train.run --help` for every option. When the run ends,
# scripts/finish_checkpoint.slurm tunes its decoder and retrains its classifier.
set -euo pipefail
: "${CONFIG:?set CONFIG to a config file, e.g. configs/finetune_cath_alphafold.json}"
PYTHON="${PYTHON:-python3}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs

# The run record stores the git revision it was trained from.
source /etc/profile.d/lmod.sh 2>/dev/null || true
module load git/2.9.5 2>/dev/null || true
command -v git >/dev/null || echo "WARNING: git unavailable; the run record cannot name its revision"

# The 2-D structure branch allocates and frees large pair maps, so the cache
# fragments; expandable segments keep a long run from failing on a big batch.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "host:   $(hostname)"
echo "config: ${CONFIG}"
echo "init:   ${INIT:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo

PYTHONPATH=src "${PYTHON}" -m domaino.train.run \
    --config "${CONFIG}" --architecture pairwise \
    ${INIT:+--set "init_checkpoint=${INIT}"} \
    ${SEED:+--seed "${SEED}"} \
    ${NAME:+--name "${NAME}"} \
    --max-run-hours "${MAX_RUN_HOURS:-22}" \
    ${WANDB_PROJECT:+--wandb "${WANDB_PROJECT}"} \
    ${EXTRA:-}
