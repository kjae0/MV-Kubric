#!/usr/bin/env bash
set -euo pipefail

# EDIT
DEST_USER="cvlab15"
DEST_HOST="100.106.121.83"
ROOT_DIR="/media/ssd3/jaeyeong/MV-Kubric/output/09300100_8_chaining_azim1030_elev1030_frames24_res512_cammove0.0"           # on THIS (source) server
DEST_ROOT_DIR="/mnt/data1/datasets/kubric_training/09300100_8_chaining_azim1030_elev1030_frames24_res512_cammove0.0"   # on destination

# Optional checks
command -v rsync >/dev/null || { echo "rsync missing on source"; exit 1; }
ssh "${DEST_USER}@${DEST_HOST}" 'command -v rsync >/dev/null || { echo "rsync missing on destination"; exit 1; }'
ssh "${DEST_USER}@${DEST_HOST}" "mkdir -p '${DEST_ROOT_DIR}'"

# Transfer:
rsync -az --info=stats2 --human-readable --prune-empty-dirs \
  --include='frames' \
  --include='frames/*' \
  --include='frames/*/*' \
  --include='frames/*/*/*rgba*' \
  --include='tracks_proj/***' \
  --exclude='*' \
  "${ROOT_DIR}/" "${DEST_USER}@${DEST_HOST}:${DEST_ROOT_DIR}/"

echo "Done."
