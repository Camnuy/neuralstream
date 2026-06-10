#!/bin/bash
# ==============================================================================
# Download BOLD Moments Dataset from OpenNeuro
# ==============================================================================
# Requires: awscli or datalad
# Dataset: https://openneuro.org/datasets/ds005165

set -e

BMD_DIR="./data/bmd_raw"
BMD_URL="https://openneuro.org/datasets/ds005165/versions/1.0.4/download"

echo "=== Downloading BOLD Moments Dataset ==="
echo "Dataset: 1,102 3-second videos × 10 subjects"
echo "Source: $BMD_URL"
echo "Target: $BMD_DIR"
echo ""

# Check if already downloaded
if [ -d "$BMD_DIR" ] && [ "$(ls -A $BMD_DIR 2>/dev/null)" ]; then
    echo "BMD data already exists at $BMD_DIR"
    echo "Skipping download. Remove $BMD_DIR to re-download."
    exit 0
fi

mkdir -p $BMD_DIR

# Option 1: Use datalad (recommended, handles large files well)
if command -v datalad &> /dev/null; then
    echo "Using datalad..."
    datalad install -d $BMD_DIR
    cd $BMD_DIR
    datalad get .
    cd -

# Option 2: Direct download (may be slow)
elif command -v aws &> /dev/null; then
    echo "Using AWS CLI..."
    aws s3 cp --no-sign-request --recursive \
        s3://openneuro.org/ds005165 $BMD_DIR/

# Option 3: wget fallback
else
    echo "Using wget (may be slow for large files)..."
    echo "For faster download, install datalad or awscli:"
    echo "  pip install datalad"
    echo "  # or"
    echo "  pip install awscli"

    # Download metadata first
    wget -P $BMD_DIR "$BMD_URL" -O $BMD_DIR/dataset_description.json 2>/dev/null || true

    echo ""
    echo "Full dataset download requires OpenNeuro credentials or S3 access."
    echo "Please visit: https://openneuro.org/datasets/ds005165"
    echo "Or use the OpenNeuro S3 bucket directly."
fi

echo ""
echo "=== Download complete (or instructions above) ==="
echo ""
echo "Next steps:"
echo "  1. Verify data: ls $BMD_DIR/"
echo "  2. Run preprocessing: python fmri_preproc/preprocess_bmd.py"
