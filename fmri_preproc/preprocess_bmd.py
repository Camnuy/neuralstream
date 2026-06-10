"""
BOLD Moments Dataset Preprocessing

Steps:
1. Load raw BOLD fMRI data (NIfTI format)
2. Motion correction & slice timing
3. ROI extraction (visual cortex regions)
4. Convert to numpy format for training
5. Match stimulus videos to fMRI TRs
"""

import os
import sys
import argparse
import glob
import numpy as np
import h5py
from pathlib import Path
from tqdm import tqdm

# Optional: neuroimaging libraries
try:
    import nibabel as nib
    HAS_NIBABEL = True
except ImportError:
    HAS_NIBABEL = False
    print("Warning: nibabel not installed. Install with: pip install nibabel")

try:
    from nilearn import image, masking, signal
    HAS_NILEARN = True
except ImportError:
    HAS_NILEARN = False
    print("Warning: nilearn not installed. Install with: pip install nilearn")

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    print("Warning: opencv not installed. Install with: pip install opencv-python")


def parse_args():
    parser = argparse.ArgumentParser("BOLD Moments Dataset Preprocessing")
    parser.add_argument("--data_dir", type=str, default="./data/bmd_raw",
                        help="Raw BMD data directory")
    parser.add_argument("--output_dir", type=str, default="./data/bmd_processed",
                        help="Output directory for processed data")
    parser.add_argument("--subjects", type=int, nargs="+", default=None,
                        help="Subject IDs to process (default: all)")
    parser.add_argument("--roi_mask", type=str, default=None,
                        help="Path to visual cortex ROI mask (NIfTI)")
    parser.add_argument("--tr", type=float, default=2.0,
                        help="Repetition time in seconds")
    parser.add_argument("--video_duration", type=float, default=3.0,
                        help="Stimulus video duration in seconds")
    parser.add_argument("--n_voxels", type=int, default=5000,
                        help="Number of top voxels to keep (or -1 for all)")
    return parser.parse_args()


def load_bold_run(bold_path: str) -> np.ndarray:
    """Load a single BOLD run from NIfTI."""
    if not HAS_NIBABEL:
        raise ImportError("nibabel required for fMRI loading")

    img = nib.load(bold_path)
    data = img.get_fdata()  # [X, Y, Z, T]
    return data.astype(np.float32)


def extract_visual_roi(data: np.ndarray, mask_path: str = None) -> np.ndarray:
    """Extract visual cortex voxels."""
    if mask_path and os.path.exists(mask_path) and HAS_NILEARN:
        mask_img = nib.load(mask_path)
        mask_data = mask_img.get_fdata() > 0

        # Resample mask to data space if needed
        if mask_data.shape[:3] != data.shape[:3]:
            print(f"  Warning: mask shape {mask_data.shape} != data shape {data.shape}, skipping mask")
            # Fallback: take all voxels with variance > threshold
            var_map = data.var(axis=-1)
            threshold = np.percentile(var_map, 80)
            mask_data = var_map > threshold
    else:
        # No mask: use variance-based voxel selection
        var_map = data.var(axis=-1)
        threshold = np.percentile(var_map, 80)
        mask_data = var_map > threshold

    # Apply mask
    mask_flat = mask_data.flatten()
    data_flat = data.reshape(-1, data.shape[-1])
    roi_data = data_flat[mask_flat, :]

    return roi_data  # [N_voxels, T]


def preprocess_timeseries(ts: np.ndarray, tr: float = 2.0) -> np.ndarray:
    """Basic fMRI timeseries preprocessing."""
    # 1. Detrend
    from scipy import signal as scipy_signal
    ts = scipy_signal.detrend(ts, axis=-1)

    # 2. Normalize (z-score per voxel)
    mean = ts.mean(axis=-1, keepdims=True)
    std = ts.std(axis=-1, keepdims=True) + 1e-8
    ts = (ts - mean) / std

    # 3. Optional: bandpass filter (skip for now, can add later)

    return ts


def process_subject(subject_dir: str, args) -> dict:
    """Process all runs for a single subject."""
    subject_id = os.path.basename(subject_dir)
    print(f"\nProcessing subject {subject_id}...")

    # Find all BOLD NIfTI files
    bold_files = sorted(glob.glob(os.path.join(subject_dir, "**", "*bold*.nii*"), recursive=True))
    if not bold_files:
        bold_files = sorted(glob.glob(os.path.join(subject_dir, "**", "*.nii*"), recursive=True))

    print(f"  Found {len(bold_files)} BOLD files")

    all_data = []
    for bf in tqdm(bold_files, desc="  Loading runs"):
        try:
            data = load_bold_run(bf)
            roi_data = extract_visual_roi(data, args.roi_mask)
            roi_data = preprocess_timeseries(roi_data, args.tr)

            # Optionally subsample voxels
            if args.n_voxels > 0 and roi_data.shape[0] > args.n_voxels:
                # Keep top-variance voxels
                variances = roi_data.var(axis=-1)
                top_idx = np.argsort(variances)[-args.n_voxels:]
                roi_data = roi_data[top_idx]

            all_data.append(roi_data)
        except Exception as e:
            print(f"  Error loading {bf}: {e}")

    if not all_data:
        print(f"  No valid data for subject {subject_id}")
        return None

    # Concatenate runs (or keep separate based on experimental design)
    combined = np.concatenate(all_data, axis=-1)

    return {
        'subject_id': subject_id,
        'data': combined,
        'n_voxels': combined.shape[0],
        'n_trs': combined.shape[1],
    }


def extract_video_frames(video_dir: str, output_dir: str, size: int = 256):
    """Extract frames from stimulus videos."""
    if not HAS_CV2:
        print("Skipping video extraction: opencv not installed")
        return

    video_files = sorted(glob.glob(os.path.join(video_dir, "**", "*.mp4"), recursive=True))
    video_files += sorted(glob.glob(os.path.join(video_dir, "**", "*.avi"), recursive=True))
    video_files += sorted(glob.glob(os.path.join(video_dir, "**", "*.mov"), recursive=True))

    print(f"\nExtracting frames from {len(video_files)} videos...")

    for vf in tqdm(video_files):
        video_name = os.path.splitext(os.path.basename(vf))[0]
        frame_dir = os.path.join(output_dir, video_name)
        os.makedirs(frame_dir, exist_ok=True)

        cap = cv2.VideoCapture(vf)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        for i in range(frame_count):
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (size, size))
            frame_path = os.path.join(frame_dir, f"frame_{i:04d}.png")
            cv2.imwrite(frame_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        cap.release()

    print(f"  Frames saved to {output_dir}")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 60)
    print("BOLD Moments Dataset Preprocessing")
    print("=" * 60)

    # Find subject directories
    subject_dirs = sorted(glob.glob(os.path.join(args.data_dir, "sub-*")))
    if not subject_dirs:
        # Try subfolder structure
        subject_dirs = sorted(glob.glob(os.path.join(args.data_dir, "**", "sub-*"), recursive=True))
        subject_dirs = list(set([os.path.dirname(d) if os.path.isfile(d) else d for d in subject_dirs]))
        subject_dirs = [d for d in subject_dirs if os.path.isdir(d)]

    if args.subjects:
        subject_dirs = [d for d in subject_dirs
                        if any(f"sub-{s:02d}" in d or f"sub-{s}" in d for s in args.subjects)]

    print(f"Found {len(subject_dirs)} subjects")

    if not subject_dirs:
        print("\nNo subjects found. Checking data directory structure:")
        for root, dirs, files in os.walk(args.data_dir):
            level = root.replace(args.data_dir, '').count(os.sep)
            indent = ' ' * 2 * level
            print(f"{indent}{os.path.basename(root)}/")
            if level > 3:
                break
        print("\nPlease verify your data_dir path.")
        return

    # Process each subject
    all_subject_data = {}
    for sd in subject_dirs:
        result = process_subject(sd, args)
        if result:
            all_subject_data[result['subject_id']] = result

    # Save processed data
    output_path = os.path.join(args.output_dir, "bmd_processed.h5")
    print(f"\nSaving processed data to {output_path}...")

    with h5py.File(output_path, 'w') as f:
        for subj_id, subj_data in all_subject_data.items():
            grp = f.create_group(subj_id)
            grp.create_dataset('bold', data=subj_data['data'], compression='gzip')
            grp.attrs['n_voxels'] = subj_data['n_voxels']
            grp.attrs['n_trs'] = subj_data['n_trs']
            grp.attrs['tr'] = args.tr

        f.attrs['n_subjects'] = len(all_subject_data)
        f.attrs['video_duration'] = args.video_duration

    print(f"\nDone! Processed {len(all_subject_data)} subjects.")
    print(f"Output: {output_path}")

    # Optionally extract video frames
    video_dir = os.path.join(args.data_dir, "stimuli")
    if os.path.exists(video_dir):
        frame_dir = os.path.join(args.output_dir, "frames")
        extract_video_frames(video_dir, frame_dir)


if __name__ == "__main__":
    main()
