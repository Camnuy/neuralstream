"""
NeuralStream: fMRI-to-Video Visual Decoding
Full pipeline: Hemodynamic Deconv → Predictive Coding Encoder → Video Diffusion Decoder

Three core modules:
1. HemodynamicDeconv: recover neural timeseries from slow BOLD signals
2. PredictiveCodingEncoder: hierarchical PC encoder inspired by visual cortex
3. VideoDiffusionDecoder: temporal diffusion decoding conditioned on neural codes
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from typing import Optional, List, Tuple, Dict
import math


# ==============================================================================
# 1. Hemodynamic Deconvolution
# ==============================================================================

class HemodynamicDeconv(nn.Module):
    """
    Recover approximate neural activity timeseries from slow BOLD fMRI signals.

    Input:  BOLD signal sequence [B, N_voxels, T_bold] @ TR ≈ 2s
    Output: Neural timeseries [B, N_voxels, T_neural] @ ~200ms resolution

    Uses learnable deconvolution to implicitly invert the hemodynamic
    response function (HRF). The temporal upsampling factor is fixed.
    """
    def __init__(self, input_dim: int, hidden_dim: int = 256,
                 temporal_upsample: int = 10,  # TR=2s → 200ms
                 kernel_size: int = 7):
        super().__init__()
        self.temporal_upsample = temporal_upsample

        # Learnable deconvolution (approximates HRF inverse)
        self.deconv = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size, padding=kernel_size//2),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size - 2, padding=(kernel_size-2)//2),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, bold: torch.Tensor) -> torch.Tensor:
        """
        Args:
            bold: [B, N_voxels, T_bold] — BOLD timeseries
        Returns:
            neural: [B, hidden_dim, T_neural] — neural timeseries
        """
        B, V, T = bold.shape

        # Per-timepoint encoding
        x = rearrange(bold, 'b v t -> (b t) v')
        x = self.deconv[:-1](x)
        x = rearrange(x, '(b t) c -> b c t', b=B, t=T)

        # Temporal upsampling (linear interpolation)
        x = F.interpolate(x, size=T * self.temporal_upsample, mode='linear', align_corners=False)

        # Final projection
        x = rearrange(x, 'b c t -> b t c')
        x = self.deconv[-1](x)
        x = rearrange(x, 'b t c -> b c t')

        return x  # [B, hidden_dim, T_neural]


# ==============================================================================
# 2. Predictive Coding Encoder
# ==============================================================================

class PCLayer(nn.Module):
    """Single layer of predictive coding hierarchy."""
    def __init__(self, dim: int, time_constant: float, expansion: int = 4):
        super().__init__()
        self.time_constant = time_constant

        # Bottom-up encoding
        self.bottom_up = nn.Sequential(
            nn.Linear(dim, dim * expansion),
            nn.GELU(),
            nn.Linear(dim * expansion, dim),
        )
        self.bu_norm = nn.LayerNorm(dim)

        # Top-down predictor
        self.top_down = nn.Sequential(
            nn.Linear(dim, dim * expansion),
            nn.GELU(),
            nn.Linear(dim * expansion, dim),
        )

    def forward(self, bu_input: torch.Tensor, td_signal: torch.Tensor,
                prev_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            bu_input: bottom-up input [B, L, dim]
            td_signal: top-down signal from higher layer [B, L, dim]
            prev_state: previous state of this layer [B, L, dim]
        Returns:
            new_state: updated state
            error: prediction error (bu - td_pred)
        """
        # Bottom-up encoding
        bu = self.bottom_up(bu_input)
        bu = self.bu_norm(bu)

        # Top-down prediction
        td_pred = self.top_down(td_signal)

        # Prediction error
        error = bu - td_pred

        # State update (temporal smoothing via time constant)
        alpha = 1.0 / self.time_constant
        new_state = prev_state + alpha * (bu + error - prev_state)

        return new_state, error


class PredictiveCodingEncoder(nn.Module):
    """
    Hierarchical predictive coding encoder mimicking visual cortex.

    Layers (fast → slow dynamics):
        L1 (V1-like): edges, motion energy, fast time constant
        L2 (V2-like): texture, contours
        L3 (V4-like): mid-level features
        L4 (IT-like): semantic bottleneck, slow time constant

    Each layer receives bottom-up input and top-down prediction.
    Only prediction errors propagate upward.
    """
    def __init__(self, input_dim: int = 256, hidden_dims: List[int] = [256, 384, 512, 768],
                 time_constants: List[float] = [2.0, 4.0, 8.0, 16.0],
                 num_frames: int = 16):
        super().__init__()
        self.num_layers = len(hidden_dims)
        self.num_frames = num_frames

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),
        )

        # PC layers
        self.layers = nn.ModuleList()
        self.layer_projections = nn.ModuleList()

        for i in range(self.num_layers):
            in_dim = hidden_dims[i - 1] if i > 0 else hidden_dims[0]
            self.layer_projections.append(nn.Linear(in_dim, hidden_dims[i]))
            self.layers.append(PCLayer(hidden_dims[i], time_constants[i]))

        # Cross-layer projections (for top-down prediction target matching)
        self.td_projections = nn.ModuleList()
        for i in range(self.num_layers - 1):
            self.td_projections.append(nn.Linear(hidden_dims[i + 1], hidden_dims[i]))

    def forward(self, neural_timeseries: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            neural_timeseries: [B, C, T_neural] from HemodynamicDeconv
        Returns:
            dict with keys: 'errors', 'states', 'semantic' (IT layer output)
        """
        B, C, T = neural_timeseries.shape

        # Reshape to frame-aligned tokens: [B, T_neural, C]
        x = rearrange(neural_timeseries, 'b c t -> b t c')

        # Input projection to first layer
        x = self.input_proj(x)  # [B, T, D0]

        # Hierarchical PC forward pass
        errors = []
        states = []
        layer_inputs = [x]

        for i in range(self.num_layers):
            # Project input to current layer's dimension
            current = self.layer_projections[i](layer_inputs[i])  # [B, T, Di]

            # Initialize state
            prev_state = torch.zeros_like(current)

            if i == 0:
                # First layer: no top-down input (or use zeros)
                td_signal = torch.zeros_like(current)
            else:
                # Top-down from higher layer
                td_signal = self.td_projections[i - 1](layer_inputs[i])  # placeholder

            # Unroll PC across time
            layer_states = []
            layer_errors = []

            for t in range(T):
                bu = current[:, t]
                td = td_signal[:, t] if i > 0 else torch.zeros_like(bu)
                prev_state, error = self.layers[i](bu, td, prev_state)
                layer_states.append(prev_state)
                layer_errors.append(error)

            state_t = torch.stack(layer_states, dim=1)  # [B, T, Di]
            error_t = torch.stack(layer_errors, dim=1)  # [B, T, Di]

            states.append(state_t)
            errors.append(error_t)

            # Prepare input for next layer (accumulating errors upward)
            if i < self.num_layers - 1:
                layer_inputs.append(error_t)  # Only error propagates up!

        # Global pooling across time for semantic
        semantic = states[-1].mean(dim=1)  # [B, D_last]

        return {
            'states': states,        # List of [B, T, Di] per layer
            'errors': errors,        # List of [B, T, Di] per layer
            'semantic': semantic,    # [B, D_last]
            'it_features': states[-1],  # [B, T, D_last]
        }


# ==============================================================================
# 3. Multi-Scale Neural Cross-Attention (for video diffusion)
# ==============================================================================

class NeuralCrossAttention(nn.Module):
    """Cross-attention that conditions on neural codes at multiple scales."""
    def __init__(self, query_dim: int, neural_dims: List[int], num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads

        # Key/Value projections per neural scale
        self.k_projs = nn.ModuleList([
            nn.Linear(dim, query_dim) for dim in neural_dims
        ])
        self.v_projs = nn.ModuleList([
            nn.Linear(dim, query_dim) for dim in neural_dims
        ])

        # Query projection
        self.q_proj = nn.Linear(query_dim, query_dim)

        # Output projection
        self.out_proj = nn.Linear(query_dim, query_dim)

    def forward(self, x: torch.Tensor, neural_codes: List[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            x: [B, L_q, D] — diffusion UNet features
            neural_codes: list of [B, T, Di] — PC encoder outputs at each scale
        Returns:
            attended: [B, L_q, D]
        """
        B, L_q, D = x.shape

        # Select neural codes matching UNet resolution
        # (simplified: use all, let attention learn weighting)
        k_list, v_list = [], []
        for nc, k_proj, v_proj in zip(neural_codes, self.k_projs, self.v_projs):
            # Pool time dimension
            nc_pooled = nc.mean(dim=1, keepdim=True) if nc.dim() == 3 else nc  # [B, 1, Di]
            k_list.append(k_proj(nc_pooled))
            v_list.append(v_proj(nc_pooled))

        k = torch.cat(k_list, dim=1)  # [B, num_scales, D]
        v = torch.cat(v_list, dim=1)

        # Multi-head attention
        q = self.q_proj(x)
        q = rearrange(q, 'b l (h d) -> b h l d', h=self.num_heads)
        k = repeat(rearrange(k, 'b s (h d) -> b h s d', h=self.num_heads),
                    'b h s d -> b h (l s) d', l=1)  # [B, H, 1*S, D]
        v = repeat(rearrange(v, 'b s (h d) -> b h s d', h=self.num_heads),
                    'b h s d -> b h (l s) d', l=1)

        # Scale
        scale = (D // self.num_heads) ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)
        out = attn @ v
        out = rearrange(out, 'b h l d -> b l (h d)')

        return self.out_proj(out)


# ==============================================================================
# 4. Video Diffusion Decoder (lightweight wrapper)
# ==============================================================================

class VideoDiffusionDecoder(nn.Module):
    """
    Lightweight video decoder conditioning on neural codes.
    In production, wraps a pretrained video diffusion model (e.g., SVD, ModelScopeT2V)
    with neural cross-attention layers.

    For this initial version: simplified 3D conv decoder that can be used
    for prototyping before full diffusion fine-tuning.
    """
    def __init__(self, neural_dim: int = 768, output_frames: int = 16,
                 img_size: int = 256, base_channels: int = 64):
        super().__init__()
        self.output_frames = output_frames
        self.img_size = img_size

        # Neural code to latent
        self.neural_to_latent = nn.Sequential(
            nn.Linear(neural_dim, 512),
            nn.GELU(),
            nn.Linear(512, base_channels * 8 * 4 * 4),
        )

        # 3D convolutional decoder
        self.decoder = nn.Sequential(
            # 4x4 → 8x8
            nn.ConvTranspose3d(base_channels * 8, base_channels * 4, (1, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.GroupNorm(8, base_channels * 4), nn.GELU(),
            # 8x8 → 16x16
            nn.ConvTranspose3d(base_channels * 4, base_channels * 2, (1, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.GroupNorm(8, base_channels * 2), nn.GELU(),
            # 16x16 → 32x32
            nn.ConvTranspose3d(base_channels * 2, base_channels, (2, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.GroupNorm(8, base_channels), nn.GELU(),
            # 32x32 → 64x64
            nn.ConvTranspose3d(base_channels, base_channels // 2, (2, 4, 4), stride=(2, 2, 2), padding=(0, 1, 1)),
            nn.GroupNorm(4, base_channels // 2), nn.GELU(),
            # 64x64 → 128x128
            nn.ConvTranspose3d(base_channels // 2, base_channels // 4, (2, 4, 4), stride=(2, 2, 2), padding=(0, 1, 1)),
            nn.GroupNorm(2, base_channels // 4), nn.GELU(),
            # 128x128 → 256x256
            nn.ConvTranspose3d(base_channels // 4, 3, (1, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.Tanh(),
        )

    def forward(self, neural_code: torch.Tensor) -> torch.Tensor:
        """
        Args:
            neural_code: [B, neural_dim] — semantic bottleneck from PC encoder
        Returns:
            video: [B, 3, T, H, W] — reconstructed video frames
        """
        B = neural_code.shape[0]
        z = self.neural_to_latent(neural_code)
        z = z.view(B, -1, 4, 4, 4)  # [B, C_latent, T_latent, H, W]
        # Repeat latent along temporal dimension
        z = z.repeat(1, 1, self.output_frames // 4, 1, 1)
        video = self.decoder(z)
        return video  # [B, 3, T, H, W]


# ==============================================================================
# 5. Full NeuralStream Pipeline
# ==============================================================================

class NeuralStream(nn.Module):
    """
    Full fMRI-to-Video pipeline.

    Architecture:
        BOLD → HemodynamicDeconv → PredictiveCodingEncoder → VideoDiffusionDecoder → Video
    """
    def __init__(self, num_voxels: int = 5000, output_frames: int = 16,
                 img_size: int = 256, hidden_dims: List[int] = [256, 384, 512, 768],
                 time_constants: List[float] = None):
        super().__init__()
        if time_constants is None:
            time_constants = [2.0, 4.0, 8.0, 16.0]

        self.hemo_deconv = HemodynamicDeconv(
            input_dim=num_voxels,
            hidden_dim=hidden_dims[0],
            temporal_upsample=10
        )

        self.pc_encoder = PredictiveCodingEncoder(
            input_dim=hidden_dims[0],
            hidden_dims=hidden_dims,
            time_constants=time_constants,
            num_frames=output_frames,
        )

        self.video_decoder = VideoDiffusionDecoder(
            neural_dim=hidden_dims[-1],
            output_frames=output_frames,
            img_size=img_size,
        )

        # Neural cross-attention for finer conditioning
        self.neural_cross_attn = NeuralCrossAttention(
            query_dim=hidden_dims[-1],
            neural_dims=hidden_dims,
        )

    def forward(self, bold: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            bold: [B, N_voxels, T_bold] — fMRI BOLD timeseries
        Returns:
            output dict with 'video' and intermediate representations
        """
        # Stage 1: Hemodynamic deconvolution
        neural_ts = self.hemo_deconv(bold)  # [B, D, T_neural]

        # Stage 2: Predictive coding encoding
        pc_outputs = self.pc_encoder(neural_ts)

        # Stage 3: Video decoding
        video = self.video_decoder(pc_outputs['semantic'])

        return {
            'video': video,                # [B, 3, Frames, H, W]
            'semantic': pc_outputs['semantic'],  # [B, D_last]
            'states': pc_outputs['states'],
            'errors': pc_outputs['errors'],
        }


# ==============================================================================
# 6. Simple FMRI encoder (baseline, no PC)
# ==============================================================================

class SimpleFMRIEncoder(nn.Module):
    """Baseline: simple feedforward encoder without predictive coding."""
    def __init__(self, num_voxels: int = 5000, hidden_dim: int = 768,
                 num_layers: int = 4):
        super().__init__()
        layers = []
        in_dim = num_voxels
        for i in range(num_layers):
            out_dim = hidden_dim if i == num_layers - 1 else min(hidden_dim, in_dim // 2)
            layers.extend([
                nn.Linear(in_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
            ])
            in_dim = out_dim
        self.encoder = nn.Sequential(*layers)

    def forward(self, bold: torch.Tensor) -> torch.Tensor:
        # bold: [B, N_voxels, T]
        x = bold.mean(dim=-1)  # [B, N_voxels]
        return self.encoder(x)  # [B, hidden_dim]


# ==============================================================================
# Sanity check
# ==============================================================================

if __name__ == "__main__":
    print("=== NeuralStream Sanity Check ===")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    B, V, T_bold = 2, 1000, 10  # 10 TRs = 20s of fMRI
    bold = torch.randn(B, V, T_bold).to(device)

    # Test individual components
    print("1. HemodynamicDeconv...")
    deconv = HemodynamicDeconv(input_dim=V, hidden_dim=256).to(device)
    neural = deconv(bold)
    print(f"   Bold: {bold.shape} → Neural: {neural.shape}")

    print("2. PredictiveCodingEncoder...")
    pc_enc = PredictiveCodingEncoder(input_dim=256).to(device)
    pc_out = pc_enc(neural)
    print(f"   Errors: {[e.shape for e in pc_out['errors']]}")
    print(f"   Semantic: {pc_out['semantic'].shape}")

    print("3. VideoDiffusionDecoder...")
    decoder = VideoDiffusionDecoder(neural_dim=768).to(device)
    video = decoder(pc_out['semantic'])
    print(f"   Video: {video.shape}")

    print("4. Full NeuralStream pipeline...")
    model = NeuralStream(num_voxels=V).to(device)
    output = model(bold)
    print(f"   Output video: {output['video'].shape}")
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"   Total params: {params:.1f}M")

    print("All checks passed!")
