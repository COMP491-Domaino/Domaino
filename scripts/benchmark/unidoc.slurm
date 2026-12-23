#!/usr/bin/env bash
#SBATCH --job-name=unidoc-ecod
#SBATCH --partition=kutem
#SBATCH --account=kutem
#SBATCH --cpus-per-task=24
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/unidoc-ecod-%j.out
set -uo pipefail
cd /scratch/erkmenerken22/Domaino/Domaino
PY=~/.conda/envs/domaino/bin/python
BIN=/scratch/erkmenerken22/tools/UniDoc/bin
OUT=data/processed/ecod_v296/results

echo "=== UniDoc as its authors run it: the whole chain"
PYTHONPATH=src $PY -m domaino.train.run_unidoc \
  --structures data/processed/ecod_v296/structures --unidoc "$BIN" \
  --out "$OUT"/unidoc.tsv --workers 24

echo "=== UniDoc as TED runs it: Merizo's non-domain residues removed first"
PYTHONPATH=src $PY -m domaino.train.run_unidoc \
  --structures data/processed/ecod_v296/structures --unidoc "$BIN" \
  --trim-from "$OUT"/merizo.tsv \
  --out "$OUT"/unidoc_trimmed.tsv --workers 24
echo done
