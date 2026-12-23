#!/usr/bin/env bash
# Launch one fine-tuning seed through scripts/train.slurm.
#
#   scripts/launch_seed.sh configs/finetune_timesplit_cathval.json \
#       data/processed/ted_pretrain_v3/checkpoints_t41/tedpre2-pairwise-21067f30e6f8-best.pt 1
#
# The run's name becomes <config prefix>-<seed>; the registry, checkpoint
# directory and dataset version all come from the config, so two configs never
# write over each other.
set -euo pipefail
CONFIG="${1:?config}"
INIT="${2:?init checkpoint}"
SEED="${3:?seed}"
NAME="${4:-$(basename "$CONFIG" .json)-$SEED}"
cd "$(dirname "$0")/.."
CONFIG="$CONFIG" INIT="$INIT" SEED="$SEED" NAME="$NAME" \
MAX_RUN_HOURS="${MAX_RUN_HOURS:-22}" WANDB_PROJECT="${WANDB_PROJECT:-domaino}" \
TORCH_HOME="${TORCH_HOME:-/scratch/erkmenerken22/torch_cache}" \
PYTHON="${PYTHON:-$HOME/.conda/envs/domaino/bin/python}" \
sbatch --parsable --job-name="$NAME" --export=ALL scripts/train.slurm
