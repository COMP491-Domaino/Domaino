#!/usr/bin/env bash
#SBATCH --job-name=deepdom
#SBATCH --partition=kutem
#SBATCH --account=kutem
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/deepdom-%j.out
set -uo pipefail
ROOT=/scratch/erkmenerken22/Domaino/Domaino
cd "$ROOT"
OUT=data/processed/ecod_v296/results
mkdir -p "$OUT"

# DeepDom is legacy TensorFlow 1.15 and has no GPU build here, so it runs on
# CPU and does not need to share a job with DCTdomain.  dataprocess.pl cuts
# each sequence into 200-residue windows with stride 80 and pads the tail with
# '-'; predict.py returns one boundary score per residue, which
# run_sequence_parsers.py turns into domains.
export CUDA_VISIBLE_DEVICES=""
export TF_CPP_MIN_LOG_LEVEL=3

for split in validation benchmark; do
  echo "[$(date +%H:%M:%S)] DeepDom preprocessing $split"
  (cd /scratch/erkmenerken22/tools/DeepDom && \
   perl dataprocess.pl \
     -input_seq "$ROOT"/data/processed/ecod_v296/$split.fasta \
     -output_seq "$ROOT/$OUT"/deepdom_$split.processed) \
    > logs/deepdom-prep-$split.log 2>&1
  echo "[$(date +%H:%M:%S)] windows: $(grep -c '^>' "$OUT"/deepdom_$split.processed 2>/dev/null || echo 0)"

  echo "[$(date +%H:%M:%S)] DeepDom predicting $split"
  (cd /scratch/erkmenerken22/tools/DeepDom && \
   ~/.conda/envs/deepdom/bin/python predict.py \
     -input "$ROOT/$OUT"/deepdom_$split.processed \
     -output "$ROOT/$OUT"/deepdom_$split.scores \
     -model-prefix cpu_model.h5) \
    > logs/deepdom-$split.log 2>&1
  echo "[$(date +%H:%M:%S)] scored: $(grep -c '^>' "$OUT"/deepdom_$split.scores 2>/dev/null || echo 0)"
done
echo "[$(date +%H:%M:%S)] done"
