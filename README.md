# NeuralStream: fMRI-to-Video Visual Decoding

> Decoding dynamic visual experience from brain activity via hemodynamic deconvolution, hierarchical predictive coding, and temporal diffusion.

## Setup

```bash
conda create -n neuralstream python=3.10 -y
conda activate neuralstream
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install nibabel nilearn h5py scikit-learn scipy
pip install diffusers transformers accelerate
pip install opencv-python einops tensorboard wandb pyyaml tqdm
pip install lpips  # for perceptual metrics
```

## Data Preparation

```bash
# 1. Download BOLD Moments Dataset from OpenNeuro
bash scripts/download_bmd.sh

# 2. Preprocess fMRI data
python fmri_preproc/preprocess_bmd.py --data_dir data/bmd_raw --output_dir data/bmd_processed

# 3. Extract video frames from BMD stimuli
python fmri_preproc/extract_video_frames.py --data_dir data/bmd_raw --output_dir data/bmd_frames
```

## Quick Start

```bash
# 1. Train fMRI encoder
bash scripts/train_encoder.sh

# 2. Train full pipeline (encoder + video diffusion decoder)
bash scripts/train_full.sh
```

## Project Structure

```
neuralstream/
├── configs/              # YAML configs
├── models/               # Core model code
│   ├── hemo_deconv.py    # Hemodynamic deconvolution
│   ├── pc_encoder.py     # Predictive coding neural encoder
│   ├── diffusion_decoder.py  # Video diffusion decoder
│   └── neuralstream.py   # Full pipeline
├── fmri_preproc/         # fMRI preprocessing scripts
├── data/                 # Data loading & datasets
├── scripts/              # Launch scripts
├── utils/                # Metrics, visualization, logging
└── train.py              # Main training entry point
```
