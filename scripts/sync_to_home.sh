#!/usr/bin/env bash
# Top-up sync: everything made since the 2026-12-21 bulk copy.
set -uo pipefail
S=/scratch/erkmenerken22
D=/home/erkmenerken22
log() { echo "[$(date +%H:%M:%S)] $*"; }
R() { rsync -a --info=stats1 "$@"; }

log "1/6 repository: code, tests, manuscript, reports, scripts, docs, git"
R --exclude='data/processed/' --exclude='data/raw/' --exclude='wandb/' \
  --exclude='__pycache__/' --exclude='*.pyc' \
  "$S"/Domaino/Domaino/ "$D"/Domaino/Domaino/

log "2/6 checkpoints and record files (no embedding stores)"
R --exclude='embeddings/' --exclude='mmseqs_tmp/' --exclude='structures/' \
  --exclude='__pycache__/' \
  "$S"/Domaino/Domaino/data/processed/ "$D"/Domaino/Domaino/data/processed/

log "3/6 benchmark structures and every competitor's output"
for d in ecod_v296 cath1363; do
  mkdir -p "$D"/Domaino/Domaino/data/processed/$d
  R "$S"/Domaino/Domaino/data/processed/$d/ "$D"/Domaino/Domaino/data/processed/$d/
done

log "4/6 external tools, including the two new sequence parsers"
R "$S"/tools/ "$D"/tools/

log "5/6 python packages installed beside the envs, so the tools still run"
mkdir -p "$D"/tools-extra
A=/scratch/tmp/erkmenerken22/claude-1161763/s/064898127533/scratchpad
B=/scratch/tmp/claude-1161763/-scratch-erkmenerken22/ff6abc07-15c4-4098-8204-ce87653de89a/scratchpad
[ -d "$A"/dct_extra ]    && R "$A"/dct_extra/    "$D"/tools-extra/dct_extra/
[ -d "$B"/afrag ]        && R "$B"/afrag/        "$D"/tools-extra/afrag/
[ -d "$B"/merizo_extra ] && R "$B"/merizo_extra/ "$D"/tools-extra/merizo_extra/

log "6/6 the ESM-2 checkpoint DCTdomain needs, into the default torch cache"
mkdir -p "$D"/.cache/torch/hub/checkpoints
R "$S"/torch_cache/hub/checkpoints/esm2_t30_150M_UR50D*.pt \
  "$D"/.cache/torch/hub/checkpoints/ 2>/dev/null

log "done"
du -sh "$D"/Domaino "$D"/tools "$D"/tools-extra 2>/dev/null
