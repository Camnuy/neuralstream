#!/bin/bash
# ==============================================================================
# NeuralStream: full pipeline training
# ==============================================================================
#SBATCH --job-name=neuralstream
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=72:00:00
#SBATCH --output=logs/neuralstream_%j.out

export CUDA_VISIBLE_DEVICES=0,1,2,3
export WANDB_PROJECT="neuralstream"

DATA_DIR="./data/bmd_processed"
OUTPUT_DIR="./output/neuralstream"

echo "=== Training NeuralStream ==="
echo "Data: $DATA_DIR"

python train.py \
    --data_dir $DATA_DIR \
    --output_dir $OUTPUT_DIR \
    --batch_size 8 \
    --epochs 100 \
    --lr 1e-4
