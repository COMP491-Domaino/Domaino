#!/usr/bin/env bash
#SBATCH --job-name=v6-finish
#SBATCH --partition=kutem_gpu
#SBATCH --account=kutem
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/v6-finish-%j.out
set -uo pipefail
cd /scratch/erkmenerken22/Domaino/Domaino
export TORCH_HOME=/scratch/erkmenerken22/torch_cache
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
PY=~/.conda/envs/domaino/bin/python
CFG=configs/finetune_timesplit_cathval.json
CK=data/processed/dataset_v6/checkpoints

# dataset_v6's validation carries CATH labels, so unlike dataset_v5 the
# classifier head can be retrained here as well as the decoder tuned.
for run in v6ft-pairwise-2fef118a4f2d v6ft-pairwise-4eab9d44153e; do
  echo "=== finishing $run"
  PYTHONPATH=src $PY -m domaino.train.tune_decoder --config "$CFG" --checkpoint "$CK/$run-best.pt"
  PYTHONPATH=src $PY -m domaino.train.train_classifier_head --config "$CFG" --checkpoint "$CK/$run-best.pt"
  BASE="$CK/$run-best" $PY - <<'PY'
import os, torch
base = os.environ["BASE"]
clf = torch.load(base + "-clf.pt", map_location="cpu", weights_only=False)
tuned = torch.load(base + "-tuned.pt", map_location="cpu", weights_only=False)
clf["config"]["decoder"] = tuned["config"]["decoder"]
torch.save(clf, base + "-clf-tuned.pt")
print("wrote", base + "-clf-tuned.pt", "| decoder", clf["config"]["decoder"])
PY
done

echo "=== scoring both v6 seeds on the ECOD benchmark"
PYTHONPATH=src $PY -m domaino.train.evaluate_split --config "$CFG" --split benchmark_ecod \
  --checkpoint "$CK/v6ft-pairwise-2fef118a4f2d-best-clf-tuned.pt" \
  --checkpoint "$CK/v6ft-pairwise-4eab9d44153e-best-clf-tuned.pt" \
  --out reports/benchmarks/ecod_v296
echo done
