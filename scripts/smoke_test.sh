#!/bin/bash
# ==============================================================================
# NeuralStream smoke test: verify model builds and data pipeline works
# ==============================================================================
#SBATCH --job-name=ns_smoke
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=0:30:00
#SBATCH --output=logs/ns_smoke_%j.out

export CUDA_VISIBLE_DEVICES=0

echo "=== NeuralStream Smoke Test ==="

python -c "
import torch
import sys; sys.path.insert(0, '.')
from models.neuralstream import NeuralStream

print('Building NeuralStream...')
model = NeuralStream(num_voxels=1000).cuda()

# Dummy BOLD input
bold = torch.randn(2, 1000, 4).cuda()
print(f'  Input BOLD: {bold.shape}')

out = model(bold)
print(f'  Output video: {out[\"video\"].shape}')
print(f'  Semantic: {out[\"semantic\"].shape}')
print(f'  Errors: {[e.shape for e in out[\"errors\"]]}')
print(f'  States: {[s.shape for s in out[\"states\"]]}')

params = sum(p.numel() for p in model.parameters()) / 1e6
print(f'Total params: {params:.1f}M')
print('All checks passed!')
"

echo ""
echo "=== Testing BMD dataset loading ==="

python -c "
from data.bmd_dataset import BMDDataset
ds = BMDDataset('./data/bmd_processed', split='train')
print(f'Train samples: {len(ds)}')
if len(ds) > 0:
    sample = ds[0]
    print(f'  BOLD shape: {sample[\"bold\"].shape}')
    print(f'  Video shape: {sample[\"video\"].shape}')
else:
    print('  No data found — run fmri_preproc/preprocess_bmd.py first')
"

echo ""
echo "=== Smoke test complete ==="
