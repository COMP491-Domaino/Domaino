#!/usr/bin/env bash
#SBATCH --job-name=ted-select
#SBATCH --partition=kutem
#SBATCH --account=kutem
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=logs/ted-select-%j.out
#
# Sample, sequences, leakage filter and records of the TED pretraining set
# (domaino.data.ted_pretrain; its defaults build ted_pretrain_v2). Run the
# uniref-index and candidates stages first. CPU only.
#
#   PYTHON=~/.conda/envs/domaino/bin/python MMSEQS=~/.conda/envs/domaino/bin/mmseqs \
#       sbatch scripts/ted_pretrain_select.slurm
#
# EXTRA passes further options, e.g. EXTRA="--size 500000 --out ... --manifest ...".
set -euo pipefail
PYTHON="${PYTHON:-python3}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
PYTHONPATH=src "${PYTHON}" -m domaino.data.ted_pretrain sample sequences leakage finalize \
    --mmseqs "${MMSEQS:-mmseqs}" --threads "${SLURM_CPUS_PER_TASK:-8}" ${EXTRA:-}
