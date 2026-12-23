#!/usr/bin/env bash
#SBATCH --job-name=ecod-score
#SBATCH --partition=kutem_gpu
#SBATCH --account=kutem
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=05:00:00
#SBATCH --output=logs/ecod-score-%j.out
set -uo pipefail
cd /scratch/erkmenerken22/Domaino/Domaino
export TORCH_HOME=/scratch/erkmenerken22/torch_cache
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
PY=~/.conda/envs/domaino/bin/python
CK=data/processed/dataset_v5/checkpoints

# The decoder-tuned segmentation checkpoints, not the -clf-tuned ones: the
# classifier head cannot be retrained against dataset_v5's ECOD validation
# split (no CATH labels there), and the ECOD benchmark scores boundaries only,
# so no classifier is needed to score it.
echo "=== scoring the time-split seeds and the released T4.6 on benchmark_ecod"
PYTHONPATH=src $PY -m domaino.train.evaluate_split \
  --config configs/finetune_timesplit.json --split benchmark_ecod \
  --checkpoint "$CK/tsft-pairwise-3d0c6e0d9053-best-tuned.pt" \
  --checkpoint "$CK/tsft-pairwise-8677e06c4762-best-tuned.pt" \
  --checkpoint /scratch/erkmenerken22/Domaino/release_v1.0/domaino_t46.pt \
  --out reports/benchmarks/ecod_v296
echo done
