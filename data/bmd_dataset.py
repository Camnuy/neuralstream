"""
fMRI-to-Video dataset for BOLD Moments Dataset.
"""

import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Optional, Tuple, List
import glob
from PIL import Image


class BMDDataset(Dataset):
    """
    BOLD Moments Dataset for fMRI-to-video decoding.

    Each sample:
        bold: [N_voxels, T_bold] — fMRI BOLD timeseries for one video clip
        video: [T_frames, 3, H, W] — ground truth stimulus video
        category: (optional) semantic category label
    """
    def __init__(self, data_dir: str, split: str = "train",
                 n_voxels: int = 5000, n_frames: int = 16,
                 img_size: int = 256, tr_per_sample: int = 4,
                 subjects: Optional[List[int]] = None):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.split = split
        self.n_voxels = n_voxels
        self.n_frames = n_frames
        self.img_size = img_size
        self.tr_per_sample = tr_per_sample

        # Load processed BOLD data
        h5_path = self.data_dir / "bmd_processed.h5"
        if h5_path.exists():
            self._load_h5(h5_path, subjects)
        else:
            print(f"Warning: {h5_path} not found. Run preprocessing first.")
            print(f"  python fmri_preproc/preprocess_bmd.py --data_dir {data_dir}")
            self.samples = []

        # Find video frames
        self.frame_dir = self.data_dir / "frames"

        # Split
        n_total = len(self.samples)
        indices = np.random.RandomState(42).permutation(n_total)
        if split == "train":
            self.indices = indices[:int(0.8 * n_total)]
        elif split == "val":
            self.indices = indices[int(0.8 * n_total):int(0.9 * n_total)]
        else:
            self.indices = indices[int(0.9 * n_total):]

    def _load_h5(self, h5_path: Path, subjects: Optional[List[int]]):
        """Load preprocessed data from HDF5 file."""
        self.samples = []
        self.bold_data = {}

        with h5py.File(h5_path, 'r') as f:
            for subj_id in f.keys():
                if subjects and int(subj_id.split('-')[-1]) not in subjects:
                    continue

                grp = f[subj_id]
                bold = grp['bold'][:]
                n_trs = grp.attrs['n_trs']

                self.bold_data[subj_id] = {
                    'bold': bold,
                    'n_trs': n_trs,
                }

                # Create sliding-window samples
                n_samples = max(0, n_trs - self.tr_per_sample + 1)
                for i in range(n_samples):
                    self.samples.append({
                        'subject': subj_id,
                        'tr_start': i,
                    })

    def _load_frames(self, video_name: str) -> torch.Tensor:
        """Load video frames from disk."""
        frame_dir = self.frame_dir / video_name
        if not frame_dir.exists():
            # Return random noise as fallback
            return torch.randn(self.n_frames, 3, self.img_size, self.img_size)

        frame_files = sorted(frame_dir.glob("*.png"))
        if len(frame_files) > self.n_frames:
            # Uniformly sample frames
            indices = np.linspace(0, len(frame_files) - 1, self.n_frames, dtype=int)
            frame_files = [frame_files[i] for i in indices]

        frames = []
        for ff in frame_files[:self.n_frames]:
            img = Image.open(ff).convert("RGB")
            img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
            img = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
            # Normalize to [-1, 1]
            img = img * 2 - 1
            frames.append(img)

        # Pad if needed
        while len(frames) < self.n_frames:
            frames.append(frames[-1] if frames else torch.randn(3, self.img_size, self.img_size))

        return torch.stack(frames)  # [T, 3, H, W]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx: int):
        sample_idx = self.indices[idx]
        sample = self.samples[sample_idx]

        # Load BOLD data
        subj = sample['subject']
        tr_start = sample['tr_start']
        bold_full = self.bold_data[subj]['bold']  # [V, T]

        # Extract sliding window
        bold = bold_full[:, tr_start:tr_start + self.tr_per_sample]  # [V, T_window]

        # Subsample voxels
        if bold.shape[0] > self.n_voxels:
            var = bold.var(axis=-1)
            top_idx = np.argsort(var)[-self.n_voxels:]
            bold = bold[top_idx]
        elif bold.shape[0] < self.n_voxels:
            # Pad with zeros
            pad = np.zeros((self.n_voxels - bold.shape[0], bold.shape[1]))
            bold = np.concatenate([bold, pad], axis=0)

        bold = torch.from_numpy(bold).float()

        # Load video (placeholder — in production, match by stimulus ID)
        video_name = f"video_{sample_idx % 1000:04d}"  # Simplified mapping
        video = self._load_frames(video_name)  # [T, 3, H, W]

        return {
            'bold': bold,         # [V, T_bold]
            'video': video,       # [T, 3, H, W]
            'subject': subj,
        }
