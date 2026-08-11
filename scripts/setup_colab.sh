#!/usr/bin/env bash
# setup_colab.sh — First-time setup for Google Colab sessions
# Run at the start of every new Colab session (sessions are ephemeral).
#
# Usage:
#   !bash scripts/setup_colab.sh
#   (or: from google.colab import drive; drive.mount('/content/drive') first)

set -e

echo "=== Pothole Pipeline: Colab Setup ==="

# 1. Mount Google Drive (if not already mounted)
python3 -c "
import os
if not os.path.exists('/content/drive/MyDrive'):
    from google.colab import drive
    drive.mount('/content/drive')
    print('Drive mounted.')
else:
    print('Drive already mounted.')
"

# 2. Install dependencies
echo "Installing dependencies..."
pip install -q -r requirements.txt

# 3. Set up DVC
echo "Initialising DVC..."
if [ ! -d ".dvc" ]; then
    dvc init --no-scm
fi

# Configure DVC remote (GCS — must match on_prem config)
DVC_REMOTE="gs://my-pothole-dvc-remote"  # CHANGE THIS
dvc remote add -d pothole_remote "$DVC_REMOTE" 2>/dev/null || true
echo "DVC remote: $DVC_REMOTE"

# 4. Pull latest dataset version from DVC remote
echo "Pulling dataset from DVC..."
dvc pull || echo "WARNING: dvc pull failed — check remote credentials (gcloud auth)"

# 5. Verify environment
python3 -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
"

# 6. Quick smoke test (few-batch run to verify path/config/checkpoint resume works)
echo ""
echo "Run smoke test with:"
echo "  python tests/test_preprocessing.py"
echo "  python tests/test_splitter.py"
echo ""
echo "=== Colab setup complete ==="
