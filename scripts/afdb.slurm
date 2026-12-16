#!/usr/bin/env bash
#SBATCH --job-name=domaino-afdb
#SBATCH --partition=kutem
#SBATCH --account=kutem
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/afdb-%j.out
#
# AlphaFold DB structure inputs for the CATH chains (domaino.data.afdb).
# Run `python -m domaino.data.afdb map` first (seconds, no job needed), then:
#
#   PYTHON=~/.conda/envs/domaino/bin/python sbatch scripts/afdb.slurm download
#   PYTHON=... sbatch scripts/afdb.slurm features --split train
#
# The download needs outbound internet; on a cluster whose compute nodes are
# slow to reach EBI, running it on a login or transfer node is faster.
set -euo pipefail
PYTHON="${PYTHON:-python3}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
echo "host: $(hostname)"
PYTHONPATH=src "${PYTHON}" -m domaino.data.afdb "$@"
