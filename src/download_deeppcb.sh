#!/usr/bin/env bash
# Download DeepPCB (https://github.com/tangsanli5201/DeepPCB) into data/raw/deeppcb.
# Run from the project root:  bash src/download_deeppcb.sh
# Pinned to the commit used in this project; the clone history (~97 MB) is deleted afterwards.
set -euo pipefail
COMMIT=08e98c4db5922613fb97176eb3d6497d48260cb1
DEST=data/raw/deeppcb
if [ -d "$DEST/PCBData" ]; then echo "already present: $DEST"; exit 0; fi
mkdir -p data/raw
git clone --depth 1 -q https://github.com/tangsanli5201/DeepPCB.git "$DEST"
GOT=$(git -C "$DEST" rev-parse HEAD)
[ "$GOT" = "$COMMIT" ] || echo "WARNING: upstream HEAD is $GOT, expected $COMMIT"
rm -rf "$DEST/.git"
du -sh "$DEST"
