#!/usr/bin/env bash
#SBATCH --job-name=dombpred
#SBATCH --partition=kutem
#SBATCH --account=kutem
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=36:00:00
#SBATCH --output=logs/dombpred-%j.out
set -uo pipefail
ROOT=/scratch/erkmenerken22/Domaino/Domaino
cd "$ROOT"
TOOL=/scratch/erkmenerken22/tools/DomBpred
SDSL="$TOOL/data/SDSL/SDSL.txt"
WORK=data/processed/ecod_v296/dombpred
OUT=data/processed/ecod_v296/results
MEMBERS=data/manifests/ecod_v296/splits/benchmark_ecod.txt
JOBS=24

# DomBpred.pyc is compiled bytecode whose magic number is 3394, so it loads
# under Python 3.7 and nothing else; the deepdom env is the only 3.7 here.
PY37=~/.conda/envs/deepdom/bin/python
PY=~/.conda/envs/domaino/bin/python

mkdir -p "$WORK" "$OUT" "$WORK/../dombpred_results"
RESULTS=data/processed/ecod_v296/dombpred_results

###############################################################################
# 1. Sequence, secondary structure and distance map, from the AlphaFold model
###############################################################################
# Split the member list so several processes share the work. Each keeps its own
# model cache, so splitting costs some repeated reads of shared accessions but
# saves far more in stride calls run in parallel.
if [[ ! -f "$WORK/.inputs-done" ]]; then
    echo "[$(date +%H:%M:%S)] preparing inputs"
    rm -rf "$WORK/parts"; mkdir -p "$WORK/parts"
    split -n l/$JOBS -d --additional-suffix=.txt "$MEMBERS" "$WORK/parts/part-"
    ls "$WORK/parts"/part-*.txt | xargs -P $JOBS -I{} env PYTHONPATH=src "$PY" \
        -m domaino.train.run_dombpred inputs \
        --data data/processed/afdb_v6_v5 --raw data/raw/afdb_v6 \
        --members {} --out "$WORK/chains" \
        > logs/dombpred-inputs.log 2>&1
    touch "$WORK/.inputs-done"
fi
echo "[$(date +%H:%M:%S)] chains with inputs: $(ls "$WORK/chains" 2>/dev/null | wc -l)"

###############################################################################
# 2. jackhmmer against SDSL, then DomBpred itself
###############################################################################
# The alignment is not optional: it is the sole input to classify_single_multi,
# the step that decides whether a chain is cut at all. An empty or missing
# alignment makes every chain look as though it has no single-domain homologue.
# SDSL is only 56 MB, so a search costs about two seconds.
cat > "$WORK/one.sh" <<'EOF'
#!/usr/bin/env bash
set -uo pipefail
chain="$1"; dir="$2"; results="$3"; sdsl="$4"; tool="$5"; py37="$6"; jack="$7"
d="$dir/$chain"
[[ -f "$d/seq.fasta" ]] || exit 0
# DomBpred's clustering costs one to three minutes on a long chain, so the full
# benchmark does not fit in one sitting. Skipping a chain that already has a
# non-empty answer makes the job restartable: the prepared inputs and the
# jackhmmer alignments are both kept on disk, so a resumed run only pays for the
# chains still outstanding.
[[ -s "$results/$chain.txt" ]] && exit 0
if [[ ! -s "$d/$chain.txt" ]]; then
    "$jack" --notextw --cpu 1 -A "$d/$chain.txt" "$d/seq.fasta" "$sdsl" > /dev/null 2>&1
fi
# jackhmmer writes no alignment file at all when nothing hits, and DomBpred
# raises FileNotFoundError rather than treating that as "no homologue", so an
# empty alignment is written explicitly to keep the two cases distinguishable.
[[ -f "$d/$chain.txt" ]] || : > "$d/$chain.txt"
"$py37" "$tool/DomBpred.pyc" \
    -seq_path="$d/seq.fasta" -msa_path="$d/$chain.txt" \
    -ss2_path="$d/$chain.ss2" -dist_path="$d/$chain.npz" \
    > "$results/$chain.txt" 2>"$d/$chain.err"
EOF
chmod +x "$WORK/one.sh"

echo "[$(date +%H:%M:%S)] jackhmmer + DomBpred over $JOBS workers"
ls "$WORK/chains" | xargs -P $JOBS -I{} \
    "$WORK/one.sh" {} "$WORK/chains" "$RESULTS" "$SDSL" "$TOOL" "$PY37" \
    ~/.conda/envs/domaino/bin/jackhmmer
echo "[$(date +%H:%M:%S)] answers: $(ls "$RESULTS" 2>/dev/null | wc -l)"

###############################################################################
# 3. Collect into the chopping format compare_methods reads
###############################################################################
PYTHONPATH=src "$PY" -m domaino.train.run_dombpred collect \
    --results "$RESULTS" --out "$OUT/dombpred.jsonl"
echo "[$(date +%H:%M:%S)] done"
