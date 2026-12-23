#!/usr/bin/env bash
#SBATCH --job-name=dom-cath1363
#SBATCH --partition=kutem_gpu
#SBATCH --account=kutem
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/dom-cath1363-%j.out
set -uo pipefail
cd /scratch/erkmenerken22/Domaino/Domaino
export TORCH_HOME=/scratch/erkmenerken22/torch_cache
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
PY=~/.conda/envs/domaino/bin/python
# The released T4.6 on Chainsaw's own benchmark split, written as per-chain
# predictions so compare_methods can score it beside Chainsaw and UniDoc with
# one metric code path.
PYTHONPATH=src $PY -m domaino.train.evaluate_split \
  --config configs/finetune_cath_alphafold.json --split benchmark_chainsaw \
  --checkpoint /scratch/erkmenerken22/Domaino/release_v1.0/domaino_t46.pt \
  --out reports/benchmarks/cath1363
echo done
