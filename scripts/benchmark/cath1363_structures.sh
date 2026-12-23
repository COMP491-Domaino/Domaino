#!/usr/bin/env bash
set -uo pipefail
cd /scratch/erkmenerken22/Domaino/Domaino
PYTHONPATH=src ~/.conda/envs/domaino/bin/python -m domaino.data.benchmark_structures \
  --records data/processed/dataset_v2/chains.cath.jsonl.gz \
  --members data/manifests/dataset_v3/splits/benchmark_chainsaw_test1363.txt \
  --out data/processed/cath1363/structures
