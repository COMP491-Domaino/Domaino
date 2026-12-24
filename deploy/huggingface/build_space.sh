#!/usr/bin/env bash
# Assemble a Hugging Face Space directory from this repository.
#
#   bash deploy/huggingface/build_space.sh /scratch/erkmenerken22/domaino-space
#
# Writes a self-contained directory ready to upload to a Space. It does not touch
# git and never uploads: creating the Space and sending it are the maintainer's
# to do.
#
# Upload with the Hugging Face CLI rather than git -- this cluster has no
# git-lfs, and the 44 MB checkpoint is well over the 10 MB the Hub accepts as a
# plain git file:
#
#   hf upload spaces/<user>/domaino /scratch/erkmenerken22/domaino-space .
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TARGET="${1:?usage: build_space.sh <target-directory>}"

# The released T4.6 (release_v1.0): seed 20260405, best of three seeds on the
# validation split, with its tuned decoder and retrained classifier. This is the
# published artefact with a recorded checksum -- not one of the raw run
# checkpoints under data/processed, which differ.
CHECKPOINT="${DOMAINO_CHECKPOINT:-/scratch/erkmenerken22/Domaino/release_v1.0/domaino_t46.pt}"
CHECKSUM=d0acdff4ad23e546a234f5d7e14f05bcf41f8892b3f4d5697774623b170b5aa9

[[ -f "$CHECKPOINT" ]] || { echo "missing checkpoint: $CHECKPOINT" >&2; exit 1; }

# Publishing the wrong weights is silent -- the service starts and answers, just
# not with the model the paper reports -- so the checksum is checked here.
actual=$(sha256sum "$CHECKPOINT" | cut -d" " -f1)
if [[ "$actual" != "$CHECKSUM" ]]; then
    echo "checkpoint checksum mismatch for $CHECKPOINT" >&2
    echo "  expected $CHECKSUM" >&2
    echo "  actual   $actual" >&2
    exit 1
fi

mkdir -p "$TARGET"/{src,web,configs,checkpoints,docs/api}

# Only what the service imports. The training and data packages are not copied:
# they pull in matplotlib, pandas and the record readers, none of which a
# prediction touches, and each one is weight in an image that is rebuilt often.
rsync -a --delete \
      --exclude '__pycache__' --exclude '*.pyc' \
      --exclude 'train/' --exclude 'data/sources/' \
      "$ROOT/src/domaino/" "$TARGET/src/domaino/"

rsync -a --delete --exclude '__pycache__' "$ROOT/web/app/" "$TARGET/web/app/"

# The encoder block of this config is what the service reads; it must be the
# config the checkpoint was trained under or the encoder is built wrong.
cp "$ROOT/configs/finetune_cath_alphafold.json" "$TARGET/configs/"

cp "$CHECKPOINT" "$TARGET/checkpoints/domaino_t46.pt"

# Not documentation: the service reads this schema at startup and validates
# every response against it, so leaving it out breaks the server, not the docs.
cp "$ROOT/docs/api/domaino-api-v1.json" "$TARGET/docs/api/"

cp "$ROOT/deploy/huggingface/Dockerfile" \
   "$ROOT/deploy/huggingface/requirements.txt" \
   "$ROOT/deploy/huggingface/README.md" "$TARGET/"

# A 44 MB checkpoint is over the 10 MB the Hub accepts as a plain file.
cat > "$TARGET/.gitattributes" <<'ATTR'
*.pt filter=lfs diff=lfs merge=lfs -text
ATTR

echo "Space assembled in $TARGET"
du -sh "$TARGET"
