#!/usr/bin/env bash
#SBATCH --job-name=ted-embed
#SBATCH --partition=kutem_gpu
#SBATCH --account=kutem
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/ted-embed-%j.out
#
# Frozen ESM-2 embeddings for both splits of the TED pretraining set.
#
#   TORCH_HOME=/path/to/torch_cache PYTHON=~/.conda/envs/domaino/bin/python \
#       sbatch scripts/ted_pretrain_embed.slurm
set -euo pipefail
PYTHON="${PYTHON:-python3}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
echo "host: $(hostname)"
for split in train validation; do
    PYTHONPATH=src "${PYTHON}" -m domaino.model.embed \
        --config "${CONFIG:-configs/pretrain_ted.json}" --split "${split}"
done
