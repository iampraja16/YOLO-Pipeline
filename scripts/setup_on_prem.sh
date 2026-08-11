#!/usr/bin/env bash
# setup_on_prem.sh — First-time setup for on-premise server
#
# Assumptions:
#   - Python 3.10+ virtualenv or conda env already active
#   - CUDA drivers installed matching requirements.txt torch version
#   - DVC remote (GCS/S3) credentials configured (e.g., gcloud auth or AWS CLI)
#
# Usage:
#   bash scripts/setup_on_prem.sh

set -e

echo "=== Pothole Pipeline: On-Premise Setup ==="

# 1. Install Python dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# 2. Initialise DVC (if not already done)
if [ ! -d ".dvc" ]; then
    dvc init
    echo "DVC initialised."
else
    echo "DVC already initialised."
fi

# Configure DVC remote
DVC_REMOTE="gs://my-pothole-dvc-remote"  # CHANGE THIS to match colab.yaml
dvc remote add -d pothole_remote "$DVC_REMOTE" 2>/dev/null || echo "DVC remote already configured"

# 3. Pull dataset
echo "Pulling dataset from DVC remote..."
dvc pull || echo "WARNING: dvc pull failed — verify remote credentials"

# 4. Verify CUDA + PyTorch
python3 -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.version.cuda}')
print(f'CUDA available: {torch.cuda.is_available()}')
n_gpus = torch.cuda.device_count()
print(f'GPUs: {n_gpus}')
for i in range(n_gpus):
    print(f'  [{i}] {torch.cuda.get_device_name(i)}')
"

# 5. Run unit tests to confirm environment
echo ""
echo "Running unit tests..."
python tests/test_preprocessing.py
python tests/test_splitter.py
python tests/test_annotation_parser.py
python tests/test_nwd_loss.py

echo ""
echo "=== On-premise setup complete ==="
echo ""
echo "Next steps:"
echo "  1. Edit configs/environment/on_prem.yaml — set base_data_dir, base_output_dir"
echo "  2. Add your images to data/ and run: python scripts/validate_dataset.py --split all"
echo "  3. Update dataset_manifest.yaml with per-image metadata"
echo "  4. Run: dvc add data/ && dvc push"
