"""
Hierarchical predictors — both operate entirely in latent space (no pixels).

LowLevelPredictor:   (z_t, a_k) → ẑ_{t+1}    frame-level, per-patch
HighLevelPredictor:  (s_t, a_seg) → ŝ_{t+T}   segment-level

Design fix (patch broadcasting):
  The old predictor pooled all N patch tokens to 1, ran a 3-token transformer,
  then expanded back to N — giving every spatial location the same prediction.

  The new LowLevelPredictor injects the action code into each patch token and
  runs a spatial transformer across all N tokens, so each patch can predict
  its own distinct future feature.

  HighLevelPredictor operates on a single segment vector (N=1), so the old
  3-token design is correct there and is kept as-is.
"""

import torch
import torch.nn as nn
import math


# ── High-level predictor (segment-level, N=1 always) ─────────────────────────

class _SegmentPredictor(nn.Module):
    """3-token transformer for segment-level prediction. Input N is always 1."""

    def __init__(self, in_dim: int, cond_dim: int, hidden: int,
                 n_layers: int, n_heads: int, out_dim: int, dropout: float):
        super().__init__()
        self.in_proj   = nn.Linear(in_dim, hidden)
        self.cond_proj = nn.Linear(cond_dim, hidden)
        self.pred_token = nn.Parameter(torch.randn(1, 1, hidden))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=n_heads, dim_feedforward=hidden * 4,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.out_proj = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, out_dim))

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B, N, _ = z.shape
        ctx      = self.in_proj(z.mean(dim=1, keepdim=True))   # (B, 1, H)
        cond_    = self.cond_proj(cond).unsqueeze(1)            # (B, 1, H)
        pred_tok = self.pred_token.expand(B, -1, -1)            # (B, 1, H)
        seq      = torch.cat([ctx, cond_, pred_tok], dim=1)     # (B, 3, H)
        out      = self.transformer(seq)                         # (B, 3, H)
        pred     = self.out_proj(out[:, -1:])                   # (B, 1, D_out)
        return pred.expand(-1, N, -1)


# ── Low-level predictor (frame-level, N=256 patches) ─────────────────────────

class _SpatialPredictor(nn.Module):
    """
    Per-patch prediction with action conditioning.

    Approach: inject action as an extra token prepended to the patch sequence,
    run a spatial transformer across all N+1 tokens, then read off the N patch outputs.
    This allows each spatial location to predict its own distinct future feature
    while still being conditioned on the global action code.
    """

    def __init__(self, in_dim: int, cond_dim: int, hidden: int,
                 n_layers: int, n_heads: int, out_dim: int, dropout: float,
                 max_patches: int = 256):
        super().__init__()
        self.in_proj   = nn.Linear(in_dim, hidden)
        self.cond_proj = nn.Linear(cond_dim, hidden)

        # learnable spatial positional embeddings for patch tokens
        self.pos_embed = nn.Parameter(torch.randn(1, max_patches, hidden) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=n_heads, dim_feedforward=hidden * 4,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.out_proj = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, out_dim))

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        z:    (B, N, D_in)   current frame patch tokens
        cond: (B, D_cond)    action code
        Returns:
            pred: (B, N, D_out)  predicted next frame patch tokens, one per patch
        """
        B, N, _ = z.shape

        # project patches + add positional embeddings
        x = self.in_proj(z) + self.pos_embed[:, :N]        # (B, N, H)

        # action token: projected action code, prepended to sequence
        a = self.cond_proj(cond).unsqueeze(1)               # (B, 1, H)
        seq = torch.cat([a, x], dim=1)                      # (B, N+1, H)

        out = self.transformer(seq)                          # (B, N+1, H)

        # discard action token, project each patch to output dim
        patch_out = out[:, 1:]                              # (B, N, H)
        return self.out_proj(patch_out)                     # (B, N, D_out)


# ── Public modules ────────────────────────────────────────────────────────────

class LowLevelPredictor(nn.Module):
    """
    Predicts the next frame's patch tokens given current tokens + action code.
    Each of the N spatial patches gets its own distinct prediction.
    """

    def __init__(self, cfg):
        super().__init__()
        feat_dim = cfg.backbone.feat_dim
        cond_dim = cfg.vq.code_dim
        hidden   = cfg.low_level_predictor.hidden_dim
        n_layers = cfg.low_level_predictor.num_layers
        n_heads  = cfg.low_level_predictor.num_heads
        dropout  = cfg.low_level_predictor.dropout

        # number of patches: (img_size / patch_size)^2
        max_patches = (cfg.data.img_size // cfg.backbone.patch_size) ** 2

        self.predictor = _SpatialPredictor(
            in_dim=feat_dim, cond_dim=cond_dim,
            hidden=hidden, n_layers=n_layers, n_heads=n_heads,
            out_dim=feat_dim, dropout=dropout,
            max_patches=max_patches,
        )

    def forward(self, z_t: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        z_t:    (B, N, D)  current frame patch tokens
        action: (B, code_dim)
        Returns:
            z_pred: (B, N, D)  predicted next frame patch tokens
        """
        return self.predictor(z_t, action)


class HighLevelPredictor(nn.Module):
    """
    Predicts future segment representation given current segment + segment action.
    Segment = mean-pooled frame tokens over segment_len frames → (B, 1, D).
    """

    def __init__(self, cfg):
        super().__init__()
        feat_dim = cfg.backbone.feat_dim
        cond_dim = cfg.vq.code_dim
        hidden   = cfg.high_level_predictor.hidden_dim
        n_layers = cfg.high_level_predictor.num_layers
        n_heads  = cfg.high_level_predictor.num_heads
        dropout  = cfg.high_level_predictor.dropout
        self.segment_len = cfg.high_level_predictor.segment_len

        self.predictor = _SegmentPredictor(
            in_dim=feat_dim, cond_dim=cond_dim,
            hidden=hidden, n_layers=n_layers, n_heads=n_heads,
            out_dim=feat_dim, dropout=dropout,
        )

    def forward(self, seg_t: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        seg_t:  (B, 1, D)  current segment token
        action: (B, code_dim)
        Returns:
            seg_pred: (B, 1, D)
        """
        return self.predictor(seg_t, action)
