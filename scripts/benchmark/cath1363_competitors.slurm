#!/usr/bin/env bash
#SBATCH --job-name=cath1363-comp
#SBATCH --partition=kutem
#SBATCH --account=kutem
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/cath1363-comp-%j.out
set -uo pipefail
ROOT=/scratch/erkmenerken22/Domaino/Domaino
cd "$ROOT"
PY=~/.conda/envs/domaino/bin/python
S="$ROOT"/data/processed/cath1363/structures
OUT=data/processed/cath1363/results
mkdir -p "$OUT"

echo "[$(date +%H:%M:%S)] Chainsaw on our own structure files"
(cd /scratch/erkmenerken22/tools/chainsaw && \
 ~/.conda/envs/merizo/bin/python get_predictions.py --structure_directory "$S" \
   --output "$ROOT/$OUT"/chainsaw.tsv) > logs/cath1363-chainsaw.log 2>&1
echo "[$(date +%H:%M:%S)] chainsaw rows: $(wc -l < "$OUT"/chainsaw.tsv)"

echo "[$(date +%H:%M:%S)] UniDoc"
PYTHONPATH=src $PY -m domaino.train.run_unidoc \
  --structures "$S" --unidoc /scratch/erkmenerken22/tools/UniDoc/bin \
  --out "$OUT"/unidoc.tsv --workers 24
echo done
