#!/usr/bin/env bash
#SBATCH --job-name=dctdomain
#SBATCH --partition=kutem_gpu
#SBATCH --account=kutem
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/dct-%j.out
set -uo pipefail
ROOT=/scratch/erkmenerken22/Domaino/Domaino
cd "$ROOT"
OUT=data/processed/ecod_v296/results
EXTRA=/scratch/tmp/erkmenerken22/claude-1161763/s/064898127533/scratchpad/dct_extra
export TORCH_HOME=/scratch/erkmenerken22/torch_cache
mkdir -p "$OUT"

# --maxlen is left at DCTdomain's published default of 500.  The flag is two
# knobs at once: yield_seqs() uses it as the residue budget for a batch, and
# embed_seq() splits any sequence longer than it into windows of that size with
# a hardcoded 200-residue overlap, stitching the contact maps back together in
# combine_contacts().  Raising it to 4200 to keep long chains whole asks ESM-2
# for every layer and head of an L x L attention stack, which needs about 40 GB
# at L = 4000: the run then dies of CUDA OOM on the longest chains and, because
# the output is written in ascending length order, silently keeps only the
# short ones.  500 is both what its authors ship and what fits in memory.
run_dct () {
  split=$1
  log=logs/dct-$split.log
  : > "$log"
  (cd /scratch/erkmenerken22/tools/DCTdomain && \
   PYTHONPATH=src:$EXTRA ~/.conda/envs/domaino/bin/python src/make_db.py \
     --fafile "$ROOT"/data/processed/ecod_v296/$split.fasta \
     --dbfile "$ROOT/$OUT"/dct_$split.db \
     --maxlen 500 --gpu 1 --cpu 16 --noindex --nonpz) >> "$log" 2>&1 &
  pid=$!
  # make_db.py has finished its work once it prints "Closing database", but its
  # worker pool does not reliably join: the parent is then left blocked on a
  # dead pipe at 0% CPU, holding the GPU until the job's time limit.  Wait for
  # that line, allow a minute to exit cleanly, then stop it.
  while kill -0 $pid 2>/dev/null; do
    if grep -q "Closing database" "$log" 2>/dev/null; then
      for _ in $(seq 60); do kill -0 $pid 2>/dev/null || break; sleep 1; done
      if kill -0 $pid 2>/dev/null; then
        echo "[$(date +%H:%M:%S)] $split: output complete, worker pool hung, stopping it"
        kill $pid 2>/dev/null
        sleep 5
        kill -9 $pid 2>/dev/null
      fi
      break
    fi
    sleep 20
  done
  wait $pid 2>/dev/null
}

for split in validation benchmark; do
  rm -f "$OUT"/dct_$split.db "$OUT"/dct_$split.db.dom
  echo "[$(date +%H:%M:%S)] DCTdomain on $split"
  run_dct $split
  total=$(grep -c '^>' "$ROOT"/data/processed/ecod_v296/$split.fasta)
  echo "[$(date +%H:%M:%S)] $split rows: $(wc -l < "$OUT"/dct_$split.db.dom 2>/dev/null || echo 0) / $total"
done
echo "[$(date +%H:%M:%S)] done"
