#!/usr/bin/env bash
#SBATCH --job-name=chainsaw-nopost
#SBATCH --partition=kutem
#SBATCH --account=kutem
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/chainsaw-nopost-%j.out
set -uo pipefail
ROOT=/scratch/erkmenerken22/Domaino/Domaino
cd "$ROOT"
# Chainsaw's own CATH1363 predictions were produced with --no_post_processing
# (stated in the file its repository ships beside them). Default post-processing
# trims every domain to its outermost secondary-structure residue and deletes
# domains that are short, disordered or have fewer than two SS components, so
# running it with defaults scores a different method from the one its paper
# reports. Re-run both benchmarks the way its authors ran it.
echo "[$(date +%H:%M:%S)] CATH1363, --no_post_processing"
(cd /scratch/erkmenerken22/tools/chainsaw && \
 ~/.conda/envs/merizo/bin/python get_predictions.py \
   --structure_directory "$ROOT"/data/processed/cath1363/structures \
   --no_post_processing --use_first_chain \
   --output "$ROOT"/data/processed/cath1363/results/chainsaw_nopost.tsv) \
  > logs/cath1363-chainsaw-nopost.log 2>&1
echo "[$(date +%H:%M:%S)] rows: $(wc -l < data/processed/cath1363/results/chainsaw_nopost.tsv)"

echo "[$(date +%H:%M:%S)] ECOD benchmark, --no_post_processing"
(cd /scratch/erkmenerken22/tools/chainsaw && \
 ~/.conda/envs/merizo/bin/python get_predictions.py \
   --structure_directory "$ROOT"/data/processed/ecod_v296/structures \
   --no_post_processing --use_first_chain \
   --output "$ROOT"/data/processed/ecod_v296/results/chainsaw_nopost.tsv) \
  > logs/ecod-chainsaw-nopost.log 2>&1
echo "[$(date +%H:%M:%S)] rows: $(wc -l < data/processed/ecod_v296/results/chainsaw_nopost.tsv)"
echo done
