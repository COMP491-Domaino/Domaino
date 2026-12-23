#!/usr/bin/env bash
#SBATCH --job-name=v6-val-prep
#SBATCH --partition=kutem_gpu
#SBATCH --account=kutem
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/v6-val-prep-%j.out
set -uo pipefail
cd /scratch/erkmenerken22/Domaino/Domaino
export TORCH_HOME=/scratch/erkmenerken22/torch_cache
PY=~/.conda/envs/domaino/bin/python
echo "=== embeddings for the CATH validation split"
PYTHONPATH=src $PY -m domaino.model.embed --config configs/finetune_timesplit_cathval.json --split validation
echo "=== AlphaFold mapping and features for it"
PYTHONPATH=src $PY -m domaino.data.afdb map --records data/processed/dataset_v6/chains.jsonl.gz \
    --manifest data/manifests/dataset_v6 --splits validation --out data/processed/afdb_v6_v6val
PYTHONPATH=src $PY -m domaino.data.afdb features --split validation \
    --data data/processed/afdb_v6_v6val --raw data/raw/afdb_v6 \
    --embeddings-root data/processed/dataset_v6/embeddings --allow-missing-pae
echo done
