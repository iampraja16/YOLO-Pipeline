#!/usr/bin/env bash
# scripts/rsync_code.sh — sync YOLO-Pipeline code to server
# Called from make.ps1 via: wsl bash scripts/rsync_code.sh <server> <remote_code>
set -euo pipefail

SERVER="$1"
REMOTE_CODE="$2"
LOCAL="/mnt/d/PEMROGRAMAN/YOLO-Pipeline"

rsync -avz --delete \
  --exclude='__pycache__' --exclude='*.pyc' \
  --exclude='.git' --exclude='.venv' --exclude='venv' \
  --exclude='Lib/' --exclude='Include/' --exclude='share/' \
  --exclude='.dvc' --exclude='graphify-out' \
  --exclude='runs/' --exclude='output/' \
  --exclude='*.pt' --exclude='*.onnx' --exclude='*.engine' \
  --exclude='dataset-test/' --exclude='output_images/' \
  --exclude='checkpoints/' \
  --exclude='*.exe' --exclude='*.bat' \
  "$LOCAL/" "${SERVER}:${REMOTE_CODE}/"
