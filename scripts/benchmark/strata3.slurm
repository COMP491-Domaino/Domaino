#!/usr/bin/env bash
#SBATCH --job-name=ecod-strata
#SBATCH --partition=kutem_gpu
#SBATCH --account=kutem
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/ecod-strata-%j.out
set -uo pipefail
cd /scratch/erkmenerken22/Domaino/Domaino
PYTHONPATH=src ~/.conda/envs/domaino/bin/python -m domaino.data.identity_strata \
  --records data/processed/ecod_v296/chains.ecod.jsonl.gz \
  --members data/manifests/ecod_v296/splits/benchmark_ecod.txt \
  --against ours=data/processed/dataset_v5/chains.jsonl.gz:data/manifests/dataset_v5/splits/train.txt \
  --against cath43_curated=data/processed/dataset_v5/chains.cath43_curated.jsonl.gz \
  --against ted_pretrain=data/processed/ted_pretrain_v2/chains.ted.jsonl.gz:data/manifests/ted_pretrain_v3/splits/train.txt \
  --out data/manifests/ecod_v296/strata_benchmark_ecod.json \
  --work /scratch/tmp/claude-1161763/-scratch-erkmenerken22/ff6abc07-15c4-4098-8204-ce87653de89a/scratchpad/strata_work \
  --mmseqs ~/.conda/envs/domaino/bin/mmseqs --threads 16
