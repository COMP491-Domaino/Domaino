#!/usr/bin/env bash
#SBATCH --job-name=retrieval-h
#SBATCH --partition=kutem_gpu
#SBATCH --account=kutem
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/retrieval-h-%j.out
set -uo pipefail
cd /scratch/erkmenerken22/Domaino/Domaino
export TORCH_HOME=/scratch/erkmenerken22/torch_cache
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
PY=~/.conda/envs/domaino/bin/python
# The jointly trained classifier inside -best.pt, not the retrained -clf.pt head,
# which the other job is still producing: the question here is retrieval versus a
# learned head, and the retrained head only shifts the `model` row.
PYTHONPATH=src $PY -m domaino.train.retrieval_classifier \
  --config configs/finetune_timesplit_cathval.json \
  --checkpoint data/processed/dataset_v6/checkpoints/v6ft-pairwise-2fef118a4f2d-best.pt \
  --sequence-hits reports/benchmarks/homology_classifier_v6/per_domain.jsonl \
  --out reports/benchmarks/retrieval_classifier
echo done
