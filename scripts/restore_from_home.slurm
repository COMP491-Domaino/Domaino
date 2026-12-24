#!/usr/bin/env bash
#SBATCH --job-name=restore
#SBATCH --partition=kutem
#SBATCH --account=kutem
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/erkmenerken22/restore_logs/restore-%j.out
set -uo pipefail
H=/home/erkmenerken22
S=/scratch/erkmenerken22
log() { echo "[$(date +%H:%M:%S)] $*"; }

# Run as a batch job, not with setsid: an rsync started from the login shell
# takes SIGHUP when the session drops, which is how the first attempt died
# part-way through the repository.
log "1/4 repository, data, checkpoints and reports"
mkdir -p "$S/Domaino"
rsync -a --info=stats2 "$H/Domaino/" "$S/Domaino/"
log "  Domaino: $(du -sh "$S/Domaino" | cut -f1)"

log "2/4 external tools"
mkdir -p "$S/tools"
rsync -a --info=stats2 "$H/tools/" "$S/tools/"

log "3/4 python packages installed beside the envs"
mkdir -p "$S/tools-extra"
rsync -a "$H/tools-extra/" "$S/tools-extra/"

# Job scripts export TORCH_HOME=/scratch/erkmenerken22/torch_cache, so the ESM-2
# weights go back where they expect them rather than being re-downloaded.
log "4/4 ESM-2 weights into the torch cache the job scripts point at"
mkdir -p "$S/torch_cache/hub/checkpoints"
rsync -a "$H/.cache/torch/hub/checkpoints/" "$S/torch_cache/hub/checkpoints/"

log "sizes:"; du -sh "$S"/Domaino "$S"/tools "$S"/tools-extra "$S"/torch_cache
log "done"
