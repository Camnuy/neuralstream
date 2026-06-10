"""
NeuralStream training script.
"""

import os
import sys
import argparse
import yaml
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.neuralstream import NeuralStream
from data.bmd_dataset import BMDDataset


def parse_args():
    parser = argparse.ArgumentParser("NeuralStream Training")
    parser.add_argument("--data_dir", type=str, default="./data/bmd_processed")
    parser.add_argument("--output_dir", type=str, default="./output/neuralstream")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--resume", type=str, default=None)
    return parser.parse_args()


def build_model(args):
    return NeuralStream(
        num_voxels=5000,
        output_frames=16,
        img_size=256,
    )


class VideoLoss(nn.Module):
    """Combined video reconstruction loss."""
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()

    def forward(self, pred_video, gt_video):
        """
        pred_video: [B, 3, T, H, W]
        gt_video:   [B, T, 3, H, W] or [B, 3, T, H, W]
        """
        if gt_video.shape[2] == 3 and gt_video.dim() == 5:
            # [B, T, 3, H, W] → [B, 3, T, H, W]
            gt_video = gt_video.permute(0, 2, 1, 3, 4)

        # Pixel-level losses
        loss_mse = self.mse(pred_video, gt_video)
        loss_l1 = self.l1(pred_video, gt_video)

        # Temporal consistency: penalize large frame-to-frame changes
        frame_diffs_pred = pred_video[:, :, 1:] - pred_video[:, :, :-1]
        frame_diffs_gt = gt_video[:, :, 1:] - gt_video[:, :, :-1]
        loss_temporal = self.mse(frame_diffs_pred, frame_diffs_gt)

        return loss_mse + 0.5 * loss_l1 + 0.1 * loss_temporal


def train_epoch(model, loader, optimizer, scaler, loss_fn, device):
    model.train()
    total_loss = 0.0

    for batch in tqdm(loader, desc="Training"):
        bold = batch['bold'].to(device)   # [B, V, T_bold]
        video = batch['video'].to(device)  # [B, T, 3, H, W]

        with autocast():
            output = model(bold)
            pred_video = output['video']   # [B, 3, T, H, W]
            loss = loss_fn(pred_video, video)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0

    for batch in tqdm(loader, desc="Validation"):
        bold = batch['bold'].to(device)
        video = batch['video'].to(device)

        output = model(bold)
        pred_video = output['video']
        loss = loss_fn(pred_video, video)

        total_loss += loss.item()

    return total_loss / len(loader)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Data
    train_dataset = BMDDataset(args.data_dir, split="train")
    val_dataset = BMDDataset(args.data_dir, split="val")

    if len(train_dataset) == 0:
        print("No training data found. Run preprocessing first:")
        print("  python fmri_preproc/preprocess_bmd.py --data_dir <path>")
        return

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size * 2,
                            shuffle=False, num_workers=args.num_workers, pin_memory=True)

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    # Model
    model = build_model(args).to(device)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model params: {params:.1f}M")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler()
    loss_fn = VideoLoss()

    # Resume
    start_epoch = 0
    best_loss = float('inf')
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch'] + 1
        best_loss = checkpoint.get('best_loss', float('inf'))
        print(f"Resumed from epoch {start_epoch}")

    # Training
    for epoch in range(start_epoch, args.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, scaler, loss_fn, device)
        val_loss = validate(model, val_loader, loss_fn, device)
        scheduler.step()

        print(f"Epoch {epoch:3d}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}")

        # Save
        checkpoint = {
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'best_loss': min(val_loss, best_loss),
        }

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(checkpoint, os.path.join(args.output_dir, "best.pth"))
            print(f"  New best! Loss: {best_loss:.4f}")

        if epoch % 20 == 0:
            torch.save(checkpoint, os.path.join(args.output_dir, f"checkpoint_{epoch:03d}.pth"))

    print(f"\nTraining complete! Best val loss: {best_loss:.4f}")


if __name__ == "__main__":
    main()
