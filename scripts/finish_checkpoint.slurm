#!/usr/bin/env bash
#SBATCH --job-name=domaino-finish
#SBATCH --partition=kutem_gpu
#SBATCH --account=kutem
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/finish-%j.out
#
# Finish a fine-tuned checkpoint: tune the decoder thresholds on the validation
# split (domaino.train.tune_decoder), retrain the CATH classifier head on the
# frozen trunk (domaino.train.train_classifier_head), and combine both into
# <checkpoint>-clf-tuned.pt, the file to evaluate and release.
#
#   CONFIG=configs/finetune_cath_alphafold.json \
#   CHECKPOINT=data/processed/dataset_v3/checkpoints_t46/<run-id>-best.pt \
#   sbatch scripts/finish_checkpoint.slurm
#
# Without CHECKPOINT, the newest *-best.pt in CHECKPOINT_DIR is used.
set -euo pipefail
PYTHON="${PYTHON:-python3}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
: "${CONFIG:?set CONFIG to the config of the run}"
CHECKPOINT="${CHECKPOINT:-$(ls -t "${CHECKPOINT_DIR:?set CHECKPOINT or CHECKPOINT_DIR}"/*-best.pt | head -1)}"
echo "host: $(hostname)"
echo "checkpoint: ${CHECKPOINT}"
PYTHONPATH=src "${PYTHON}" -m domaino.train.tune_decoder --config "${CONFIG}" --checkpoint "${CHECKPOINT}"
PYTHONPATH=src "${PYTHON}" -m domaino.train.train_classifier_head --config "${CONFIG}" --checkpoint "${CHECKPOINT}"
BASE="${CHECKPOINT%.pt}" "${PYTHON}" - <<'PY'
import os, torch
base = os.environ["BASE"]
clf = torch.load(base + "-clf.pt", map_location="cpu", weights_only=False)
tuned = torch.load(base + "-tuned.pt", map_location="cpu", weights_only=False)
clf["config"]["decoder"] = tuned["config"]["decoder"]
torch.save(clf, base + "-clf-tuned.pt")
print("wrote", base + "-clf-tuned.pt", "| decoder", clf["config"]["decoder"],
      "| classifier", clf.get("classifier_head"))
PY
