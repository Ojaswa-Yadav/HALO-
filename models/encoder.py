"""
Frozen video encoder wrapper.

Supported backbones:
  - DINOv2 ViT-B/14  (Meta, via torch.hub) ← used in all training runs
  - VideoMAE ViT-B   (MCG-NJU, via HuggingFace)

NOTE: V-JEPA is NOT used. All training runs used DINOv2 ViT-B/14 with
patch_size=14, producing 256 patch tokens per frame at 224px resolution.

Output shape: (B, T, N, D)
  B = batch, T = frames, N = num_patches (256 for DINOv2 ViT-B/14 @ 224px), D = 768
"""

import torch
import torch.nn as nn
from einops import rearrange
from pathlib import Path


class FrozenEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.feat_dim = cfg.backbone.feat_dim
        self._build_backbone()
        self._freeze()

    def _build_backbone(self):
        name = self.cfg.backbone.name

        if name == "vjepa":
            raise ValueError(
                "V-JEPA backbone is not supported. "
                "All training runs use DINOv2 (backbone.name: dinov2). "
                "Update your config to use dinov2."
            )

        elif name == "dinov2":
            self.backbone = torch.hub.load(
                "facebookresearch/dinov2", "dinov2_vitb14"
            )
            # Verify output shape matches config
            expected_dim = self.cfg.backbone.feat_dim
            actual_dim = self.backbone.embed_dim
            if actual_dim != expected_dim:
                raise RuntimeError(
                    f"DINOv2 embed_dim={actual_dim} but config feat_dim={expected_dim}. "
                    "Set backbone.feat_dim: 768 in your config."
                )

        elif name == "videomae":
            from transformers import VideoMAEModel
            self.backbone = VideoMAEModel.from_pretrained("MCG-NJU/videomae-base")

        else:
            raise ValueError(f"Unknown backbone: {name}")

    def _freeze(self):
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

    def train(self, mode=True):
        # backbone stays frozen regardless of module train/eval mode
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Args:
            frames: (B, T, C, H, W)  float32, ImageNet-normalized
        Returns:
            tokens: (B, T, N, D)     patch tokens per frame
        """
        B, T, C, H, W = frames.shape

        if self.cfg.backbone.name == "videomae":
            # VideoMAE processes full clip at once
            out = self.backbone(frames).last_hidden_state  # (B, T*N, D)
            N = out.shape[1] // T
            return rearrange(out, "b (t n) d -> b t n d", t=T, n=N)

        # For image ViTs (V-JEPA, DINOv2): encode each frame independently
        flat = rearrange(frames, "b t c h w -> (b t) c h w")

        if self.cfg.backbone.name == "dinov2":
            # DINOv2 returns dict — patch tokens are under 'x_norm_patchtokens'
            out = self.backbone.forward_features(flat)
            tokens = out["x_norm_patchtokens"]              # (B*T, N, 768)
        else:
            tokens = self.backbone.forward_features(flat)   # (B*T, N, D)
            if tokens.dim() == 2:
                tokens = tokens.unsqueeze(1)

        return rearrange(tokens, "(b t) n d -> b t n d", b=B, t=T)
