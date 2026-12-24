#!/usr/bin/env bash
#SBATCH --job-name=struct-ablation
#SBATCH --partition=kutem_gpu
#SBATCH --account=kutem
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/structure-ablation-%j.out
#
# Does reading an AlphaFold model actually help T4.6?
#
# The with_alphafold / without_alphafold subsets already in the reports cannot
# answer that: they compare DIFFERENT chains, and the two benchmarks disagree
# about the sign (on CATH1363 the with-model chains score higher, on ECOD the
# without-model chains do). That is subset difficulty, not a structure effect.
#
# This scores the released T4.6 twice over the SAME 14,549 ECOD chains --
# once reading the AlphaFold input, once with it withheld (--no-structure,
# which makes the network build `missing_structure`, the sequence-only input it
# was trained to fall back to). Identical weights, identical chains; the only
# difference is the structure channels. The with_alphafold subset of the two
# runs is the controlled comparison.
set -uo pipefail
cd /scratch/erkmenerken22/Domaino/Domaino

export TORCH_HOME=/scratch/erkmenerken22/torch_cache
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
PY=~/.conda/envs/domaino/bin/python
CFG=configs/finetune_timesplit.json
SPLIT=benchmark_ecod
CKPT=/scratch/erkmenerken22/Domaino/release_v1.0/domaino_t46.pt
ROOT=data/processed/dataset_v5/embeddings
OUT=reports/benchmarks/ecod_v296_ablation

# A wall-clock stop of its own, inside the Slurm limit: if a stage wedges, the
# job gives the GPU back rather than holding it to the limit.
MAX_RUN_HOURS=7
START=$(date +%s)
guard() {
    local hours=$(( ( $(date +%s) - START ) / 3600 ))
    if (( hours >= MAX_RUN_HOURS )); then
        echo "[guard] ${hours}h elapsed, stopping before $1" >&2
        exit 1
    fi
}
step() { echo; echo "=== $(date '+%H:%M:%S') $*"; }

echo "host:   $(hostname)"
echo "gpu:    ${CUDA_VISIBLE_DEVICES:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

###############################################################################
# 1. ESM-2 embeddings for the benchmark split (the store was lost in the wipe)
###############################################################################
guard "embeddings"
if [[ -f "$ROOT/$SPLIT/index.json" ]]; then
    step "embeddings already built, skipping"
else
    step "building ESM-2 embeddings for $SPLIT"
    PYTHONPATH=src $PY -m domaino.model.embed --config "$CFG" --split "$SPLIT" || exit 1
fi

###############################################################################
# 2. AlphaFold structure features for the same split
###############################################################################
guard "structure features"
if [[ -f "$ROOT/structures/$SPLIT/index.json" ]]; then
    step "structure features already built, skipping"
else
    step "building AlphaFold structure features for $SPLIT"
    PYTHONPATH=src $PY -m domaino.data.afdb features --split "$SPLIT" \
        --data data/processed/afdb_v6_v5 --raw data/raw/afdb_v6 \
        --embeddings-root "$ROOT" --allow-missing-pae || exit 1
fi

###############################################################################
# 3 & 4. The same checkpoint, with the structure and without it
###############################################################################
guard "scoring with structure"
step "scoring WITH the AlphaFold input"
PYTHONPATH=src $PY -m domaino.train.evaluate_split \
    --config "$CFG" --split "$SPLIT" --checkpoint "$CKPT" \
    --out "$OUT/with_structure" || exit 1

guard "scoring without structure"
step "scoring WITHOUT the AlphaFold input (sequence alone)"
PYTHONPATH=src $PY -m domaino.train.evaluate_split \
    --config "$CFG" --split "$SPLIT" --checkpoint "$CKPT" --no-structure \
    --out "$OUT/without_structure" || exit 1

step "done after $(( ( $(date +%s) - START ) / 60 )) minutes"
