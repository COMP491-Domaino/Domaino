#!/usr/bin/env bash
#SBATCH --job-name=v6-decoder
#SBATCH --partition=kutem_gpu
#SBATCH --account=kutem
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/v6-decoder-%j.out
set -uo pipefail
cd /scratch/erkmenerken22/Domaino/Domaino
export TORCH_HOME=/scratch/erkmenerken22/torch_cache
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
PY=~/.conda/envs/domaino/bin/python
CK=data/processed/dataset_v6/checkpoints
# The v6 decoder sweep chose `boundary` on a validation set that is far easier
# than the benchmark; T4.6 ships `likelihood`. Score the same weights both ways
# to separate a decoder effect from a model effect.
PYTHONPATH=src $PY -m domaino.train.evaluate_split \
  --config configs/finetune_timesplit_cathval.json --split benchmark_ecod \
  --checkpoint "$CK/v6ft-pairwise-2fef118a4f2d-best-clf-likelihood.pt" \
  --checkpoint "$CK/v6ft-pairwise-4eab9d44153e-best-clf-likelihood.pt" \
  --out reports/benchmarks/ecod_v296_v6likelihood
echo done
