#!/usr/bin/env bash
#SBATCH --job-name=afragmenter
#SBATCH --partition=kutem
#SBATCH --account=kutem
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/afragmenter-%j.out
set -uo pipefail
cd /scratch/erkmenerken22/Domaino/Domaino
AF=/scratch/tmp/claude-1161763/-scratch-erkmenerken22/ff6abc07-15c4-4098-8204-ce87653de89a/scratchpad/afrag
export OMP_NUM_THREADS=1
PYTHONPATH=src:$AF ~/.conda/envs/domaino/bin/python -m domaino.train.run_afragmenter \
  --members data/manifests/ecod_v296/splits/benchmark_ecod.txt \
  --mapping data/processed/afdb_v6_ecod/mapping.json \
  --afdb-root data/raw/afdb_v6 \
  --out data/processed/ecod_v296/results/afragmenter.tsv \
  --workers 16
