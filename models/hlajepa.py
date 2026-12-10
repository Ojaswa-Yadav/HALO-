"""
H-LAJEPA: Hierarchical Latent Action JEPA

Full forward pass:
  1. Encode frames with frozen backbone  → (B, T, N, D)
  2. Infer latent action code between frame pairs
  3. Low-level prediction:  z_t  + a      → ẑ_{t+1}   (frame level)
  4. High-level prediction: s_t  + a_seg  → ŝ_{t+T}   (segment level)
  5. JEPA losses — no pixels, no decoder

Design notes:
- Both branches share the same VQ codebook.
- Assignments from both branches are aggregated before a SINGLE EMA update,
  so the codebook snapshot is consistent within a forward pass.
- commitment_cost is applied inside VectorQuantizer; loss_weights.vq_commit
  should be 1.0 to avoid double-scaling.

forward() accepts either:
  - raw frames  (B, T, C, H, W)  → passes through frozen encoder
  - pre-encoded tokens (B, T, N, D)  → skips encoder (feature cache mode)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from dataclasses import dataclass

from .encoder import FrozenEncoder
from .action_inferrer import ActionInferrer
from .predictor import LowLevelPredictor, HighLevelPredictor


@dataclass
class HLAJEPAOutput:
    loss: torch.Tensor
    loss_low: torch.Tensor
    loss_high: torch.Tensor
    loss_vq: torch.Tensor
    action_indices: torch.Tensor   # (B, T-1) frame-level codebook indices


class HLAJEPA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.encoder = FrozenEncoder(cfg)
        self.action_inferrer = ActionInferrer(cfg)
        self.low_predictor = LowLevelPredictor(cfg)
        self.high_predictor = HighLevelPredictor(cfg)

        w = cfg.training.loss_weights
        self.w_low    = w.low_level
        self.w_high   = w.high_level
        # NOTE: vq_commit should be 1.0 in config — commitment_cost is already
        # applied inside VectorQuantizer. This weight is for overall VQ loss scaling only.
        self.w_commit = w.vq_commit

    def _get_tokens(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.dim() == 5:
            with torch.no_grad():
                return self.encoder(frames)
        elif frames.dim() == 4:
            return frames
        else:
            raise ValueError(f"Expected 4D or 5D input, got {frames.dim()}D")

    def forward(self, frames: torch.Tensor) -> HLAJEPAOutput:
        tokens = self._get_tokens(frames)   # (B, T, N, D)
        B, T, N, D = tokens.shape
        assert T >= 4, "Need at least 4 frames for hierarchical prediction"

        vq = self.action_inferrer.vq   # shared codebook

        # ── 1. Low-level: assign codes WITHOUT updating codebook yet ─────────
        z_t   = tokens[:, :-1]              # (B, T-1, N, D)
        z_tp1 = tokens[:, 1:]               # (B, T-1, N, D)

        z_t_flat   = rearrange(z_t,   "b t n d -> (b t) n d")
        z_tp1_flat = rearrange(z_tp1, "b t n d -> (b t) n d")

        # update_codebook=False: skip EMA here, we'll do one aggregated update below
        code_low, indices_low, vq_loss_low = self.action_inferrer(
            z_t_flat, z_tp1_flat, update_codebook=False
        )
        # cache low-level flat vectors BEFORE high-level call overwrites them
        flat_low = self.action_inferrer._last_flat.clone()

        pred_tp1 = self.low_predictor(z_t_flat, code_low)   # (B*(T-1), N, D)
        loss_low = F.mse_loss(pred_tp1, z_tp1_flat.detach())

        # ── 2. High-level: assign codes WITHOUT updating codebook yet ─────────
        seg_len = self.cfg.high_level_predictor.segment_len
        n_segs  = T // seg_len
        all_flat_high    = None
        all_indices_high = None
        vq_loss_high     = torch.tensor(0.0, device=tokens.device)
        loss_high        = torch.tensor(0.0, device=tokens.device)

        if n_segs >= 2:
            seg_tokens = tokens[:, : n_segs * seg_len]
            seg_tokens = rearrange(
                seg_tokens, "b (s l) n d -> b s l n d", s=n_segs, l=seg_len
            )
            seg_repr = seg_tokens.mean(dim=(2, 3))        # (B, n_segs, D)

            seg_t   = rearrange(seg_repr[:, :-1], "b s d -> (b s) d")
            seg_tp1 = rearrange(seg_repr[:, 1:],  "b s d -> (b s) d")

            code_seg, indices_seg, vq_loss_high = self.action_inferrer(
                seg_t.unsqueeze(1),
                seg_tp1.unsqueeze(1),
                update_codebook=False,
            )

            pred_seg = self.high_predictor(seg_t.unsqueeze(1), code_seg)
            loss_high = F.mse_loss(pred_seg, seg_tp1.unsqueeze(1).detach())

            all_flat_high    = self.action_inferrer._last_flat
            all_indices_high = indices_seg.flatten()

        # ── 3. Single aggregated EMA update ───────────────────────────────────
        if self.training and vq.use_ema:
            indices_low_ = indices_low.flatten()

            if all_flat_high is not None:
                all_flat    = torch.cat([flat_low, all_flat_high], dim=0)
                all_indices = torch.cat([indices_low_, all_indices_high], dim=0)
            else:
                all_flat    = flat_low
                all_indices = indices_low_

            vq.ema_update(all_flat, all_indices)
            vq._reset_dead_codes(all_flat)

        # ── 4. Total loss ─────────────────────────────────────────────────────
        vq_loss = vq_loss_low + vq_loss_high
        loss = (
            self.w_low    * loss_low
            + self.w_high   * loss_high
            + self.w_commit * vq_loss
        )

        return HLAJEPAOutput(
            loss=loss,
            loss_low=loss_low,
            loss_high=loss_high,
            loss_vq=vq_loss,
            action_indices=indices_low.reshape(B, T - 1),
        )
