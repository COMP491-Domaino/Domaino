#!/usr/bin/env bash
#SBATCH --job-name=ecod-features-bench
#SBATCH --partition=kutem_gpu
#SBATCH --account=kutem
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/ecod-features-bench-%j.out
set -uo pipefail
cd /scratch/erkmenerken22/Domaino/Domaino
PYTHONPATH=src ~/.conda/envs/domaino/bin/python -m domaino.data.afdb features --split benchmark_ecod \
    --data data/processed/afdb_v6_v5 --raw data/raw/afdb_v6 \
    --embeddings-root data/processed/dataset_v5/embeddings --allow-missing-pae
