#!/usr/bin/env bash
#SBATCH --job-name=merizo-ecod
#SBATCH --partition=kutem
#SBATCH --account=kutem
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/merizo-ecod-%j.out
set -uo pipefail
ROOT=/scratch/erkmenerken22/Domaino/Domaino
cd "$ROOT"
OUT="$ROOT"/data/processed/ecod_v296/results
EXTRA=/scratch/tmp/claude-1161763/-scratch-erkmenerken22/ff6abc07-15c4-4098-8204-ce87653de89a/scratchpad/merizo_extra
export MPLBACKEND=Agg OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
# No GPU: the merizo env's torch is CPU-only, and under the domaino env's torch
# a chain segments in ~2.7 s on four threads, so six workers beat one GPU
# process. predict.py has its own try/except commented out, so one structure it
# cannot parse (a residue with no CA atom) kills every chain after it in the
# same invocation: each chunk is therefore retried from just past the last
# answer until its list is exhausted, which costs one network load per bad
# structure and loses only that structure.
mkdir -p "$OUT"/merizo_chunks
ls "$ROOT"/data/processed/ecod_v296/structures/*.pdb > "$OUT"/merizo_inputs.txt
split -l 100 -d -a 3 "$OUT"/merizo_inputs.txt "$OUT"/merizo_chunks/chunk.
chunks=("$OUT"/merizo_chunks/chunk.[0-9][0-9][0-9])
echo "[$(date +%H:%M:%S)] ${#chunks[@]} chunks of 100 structures, 6 workers"
worker() {
  local shard=$1 chunk remaining rows n skipped
  for ((i = shard; i < ${#chunks[@]}; i += 6)); do
    chunk="${chunks[$i]}"
    [ -f "$chunk.done" ] && continue
    remaining="$chunk.remaining"
    cp "$chunk" "$remaining"
    : > "$chunk.tsv"
    skipped=0
    while [ -s "$remaining" ]; do
      rows=$( (cd /scratch/erkmenerken22/tools/merizo && \
               PYTHONPATH="$EXTRA" ~/.conda/envs/domaino/bin/python -u predict.py \
                 -d cpu -t 4 -i $(cat "$remaining")) \
              2>> "$ROOT"/logs/merizo-ecod-stderr.$shard.log )
      n=$(printf '%s' "$rows" | grep -c . )
      [ "$n" -gt 0 ] && printf '%s\n' "$rows" >> "$chunk.tsv"
      # The input after the last answer is the one that raised: skip just it.
      tail -n +$((n + 2)) "$remaining" > "$remaining.next"
      [ -s "$remaining.next" ] && skipped=$((skipped + 1))
      mv "$remaining.next" "$remaining"
    done
    rm -f "$remaining"
    touch "$chunk.done"
    echo "[$(date +%H:%M:%S)] worker $shard: $(basename "$chunk") -> $(wc -l < "$chunk.tsv") rows, $skipped unreadable"
  done
}
for shard in 0 1 2 3 4 5; do worker "$shard" & done
wait
cat "$OUT"/merizo_chunks/chunk.[0-9][0-9][0-9].tsv > "$OUT"/merizo.tsv
echo "[$(date +%H:%M:%S)] merizo rows: $(wc -l < "$OUT"/merizo.tsv) of $(wc -l < "$OUT"/merizo_inputs.txt)"
