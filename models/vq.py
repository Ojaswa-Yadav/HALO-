"""
Vector Quantizer with EMA codebook updates + codebook reset.
Straight-through estimator for gradients.

Design notes:
- commitment_cost lives here and is the ONLY place it's applied.
  hlajepa.py should use loss_weights.vq_commit=1.0 so there's no double scaling.
- EMA update is separated from forward() so hlajepa.py can aggregate assignments
  from both the low-level and high-level branches before doing a single update.

Input:  continuous vector z  (..., D)
Output: quantized vector z_q (..., D), indices (...,), commitment loss scalar
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        K = cfg.vq.codebook_size
        D = cfg.vq.code_dim
        self.K = K
        self.D = D
        self.commitment_cost = cfg.vq.commitment_cost
        self.use_ema = cfg.vq.ema_update
        self.decay = cfg.vq.ema_decay
        self.reset_threshold = cfg.vq.get("reset_threshold", 1.0)

        embed = torch.randn(K, D)
        nn.init.uniform_(embed, -1 / K, 1 / K)

        if self.use_ema:
            self.register_buffer("embed", embed)
            self.register_buffer("ema_cluster_size", torch.ones(K))
            self.register_buffer("ema_embed_sum", embed.clone())
        else:
            self.embed = nn.Parameter(embed)

    def forward(self, z: torch.Tensor, update_codebook: bool = True):
        """
        Args:
            z: (..., D)  continuous bottleneck vector
            update_codebook: if False, skip EMA update (use when aggregating
                             across multiple branches before a single update)
        Returns:
            z_q:        (..., D)  quantized (straight-through on backward)
            indices:    (...,)   codebook indices
            loss:       scalar   commitment loss only (no codebook loss here)
        """
        flat = z.reshape(-1, self.D)                          # (N, D)

        # L2 distances to codebook
        dist = (
            flat.pow(2).sum(1, keepdim=True)
            - 2 * flat @ self.embed.t()
            + self.embed.pow(2).sum(1)
        )                                                      # (N, K)
        indices = dist.argmin(1)                               # (N,)
        z_q_flat = self.embed[indices]                         # (N, D)

        if self.training and self.use_ema and update_codebook:
            self.ema_update(flat, indices)
            self._reset_dead_codes(flat)

        # commitment loss: push encoder outputs toward codebook entries
        # NOTE: coefficient is applied once here — do NOT multiply again in hlajepa.py
        loss = self.commitment_cost * F.mse_loss(z_q_flat.detach(), flat)
        if not self.use_ema:
            loss = loss + F.mse_loss(z_q_flat, flat.detach())

        # straight-through estimator
        z_q = z_q_flat.reshape(z.shape)
        z_q = z + (z_q - z).detach()

        indices = indices.reshape(z.shape[:-1])
        return z_q, indices, loss

    @torch.no_grad()
    def ema_update(self, flat: torch.Tensor, indices: torch.Tensor):
        """
        Perform one EMA update of the codebook.
        Can be called externally (from hlajepa.py) after aggregating assignments
        from multiple branches.

        flat:    (N, D)  encoder outputs
        indices: (N,)    corresponding codebook assignments
        """
        one_hot = F.one_hot(indices, self.K).float()          # (N, K)
        self.ema_cluster_size = (
            self.ema_cluster_size * self.decay
            + (1 - self.decay) * one_hot.sum(0)
        )
        self.ema_embed_sum = (
            self.ema_embed_sum * self.decay
            + (1 - self.decay) * one_hot.t() @ flat
        )
        n = self.ema_cluster_size.sum()
        smoothed = (self.ema_cluster_size + 1e-5) / (n + self.K * 1e-5) * n
        self.embed = self.ema_embed_sum / smoothed.unsqueeze(1)

    @torch.no_grad()
    def _reset_dead_codes(self, flat: torch.Tensor):
        """Reinitialize dead codes to random encoder outputs from current batch."""
        dead = self.ema_cluster_size < self.reset_threshold
        n_dead = dead.sum().item()
        if n_dead == 0:
            return
        idx = torch.randint(0, flat.shape[0], (n_dead,), device=flat.device)
        new_codes = flat[idx].float()
        self.embed[dead] = new_codes
        self.ema_embed_sum[dead] = new_codes
        self.ema_cluster_size[dead] = self.reset_threshold

    @property
    def codebook_utilization(self) -> float:
        """Rough proxy — use codebook_metrics() for accurate reporting."""
        if self.use_ema:
            return (self.ema_cluster_size > self.reset_threshold).float().mean().item()
        return 0.0


def codebook_metrics(indices: torch.Tensor, codebook_size: int = 512) -> dict:
    """
    Compute accurate codebook usage metrics from a set of assigned indices.

    Args:
        indices: (N,) or (B, T) integer tensor of codebook assignments
    Returns dict:
        active_codes:  number of distinct codes used (int)
        utilization:   active_codes / codebook_size  (float)
        perplexity:    exp(entropy) — max=K (uniform), min=1 (collapsed)
        counts:        (K,) assignment counts per code
    """
    flat = indices.flatten().long()
    counts = torch.bincount(flat, minlength=codebook_size).float()
    probs = counts / counts.sum().clamp_min(1)
    active = (counts > 0).sum().item()
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum()
    return {
        "active_codes": active,
        "utilization": active / codebook_size,
        "perplexity": entropy.exp().item(),
        "counts": counts,
    }
