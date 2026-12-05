#!/usr/bin/env bash
# scripts/rsync_dataset.sh — sync local dataset to server
# Called from make.ps1 via: wsl bash scripts/rsync_dataset.sh <local_win_path> <server> <remote_dest>
set -euo pipefail

LOCAL_WSL="$1"   # WSL path e.g. /mnt/d/foo/bar
SERVER="$2"
REMOTE_DEST="$3"

rsync -avz --delete \
  --exclude='*.tmp' \
  "$LOCAL_WSL/" "${SERVER}:${REMOTE_DEST}/"
