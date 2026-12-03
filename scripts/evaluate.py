"""
Evaluation script for HALO.

Runs on the validation split and reports:
  1. Low-level and high-level prediction losses (held-out)
  2. Codebook utilization, perplexity, and per-code assignment counts
  3. Nearest-neighbor action-code visualization (which videos share the same code)

Usage:
    python scripts/evaluate.py \
        --config configs/base.yaml \
        --checkpoint /workspace/checkpoints/halo/step_0074000.pt \
        data.root=/workspace/ssv2

NOTE: Codebook EMA is NOT updated during evaluation.
"""

import argparse
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from rich.console import Console
from rich.table import Table

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import HLAJEPA
from models.vq import codebook_metrics
from data.ssv2 import SSv2Dataset

console = Console()


@torch.no_grad()
def evaluate(cfg, checkpoint: str, num_batches: int = 200):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    console.log(f"Device: {device}")

    # ── Model ────────────────────────────────────────────────────────────────
    model = HLAJEPA(cfg).to(device)

    ckpt = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    console.log(f"Loaded checkpoint: {checkpoint} (step {ckpt['step']})")

    model.eval()

    # ── Validation data ───────────────────────────────────────────────────────
    val_dataset = SSv2Dataset(cfg, split="validation")
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    # ── Accumulate metrics ────────────────────────────────────────────────────
    total_loss_low  = 0.0
    total_loss_high = 0.0
    total_loss_vq   = 0.0
    total_loss      = 0.0
    n_batches       = 0

    all_indices = []           # collect all VQ assignments
    code_to_videos = defaultdict(list)  # code → list of video_ids

    console.log(f"Evaluating on up to {num_batches} validation batches...")

    for batch in val_loader:
        if n_batches >= num_batches:
            break

        frames    = batch["frames"].to(device, non_blocking=True)
        video_ids = batch["video_id"]

        out = model(frames)

        total_loss_low  += out.loss_low.item()
        total_loss_high += out.loss_high.item()
        total_loss_vq   += out.loss_vq.item()
        total_loss      += out.loss.item()
        n_batches       += 1

        # Collect VQ indices — re-run action inferrer to get indices
        # (model forward already did this; we re-use the stored state)
        # Get tokens and re-run action inferrer to capture indices
        if frames.dim() == 5:
            tokens = model.encoder(frames)   # (B, T, N, D)
        else:
            tokens = frames

        B, T, N, D = tokens.shape
        z_t   = tokens[:, :-1].reshape(B * (T - 1), N, D)
        z_tp1 = tokens[:, 1:].reshape(B * (T - 1), N, D)

        _, indices, _ = model.action_inferrer(z_t, z_tp1)  # (B*(T-1),)
        all_indices.append(indices.cpu())

        # Map dominant code per video for visualization
        indices_per_video = indices.reshape(B, T - 1)
        for i, vid in enumerate(video_ids):
            dominant = indices_per_video[i].mode().values.item()
            code_to_videos[dominant].append(vid)

    # ── Losses ────────────────────────────────────────────────────────────────
    n = max(n_batches, 1)
    console.log(f"\nValidation results over {n_batches} batches:")

    loss_table = Table(title="Prediction Losses (held-out validation)")
    loss_table.add_column("Metric", style="cyan")
    loss_table.add_column("Value", style="green")
    loss_table.add_row("loss/total",    f"{total_loss / n:.4f}")
    loss_table.add_row("loss/low",      f"{total_loss_low / n:.4f}")
    loss_table.add_row("loss/high",     f"{total_loss_high / n:.4f}")
    loss_table.add_row("loss/vq",       f"{total_loss_vq / n:.4f}")
    console.print(loss_table)

    # ── Codebook metrics ──────────────────────────────────────────────────────
    all_indices_cat = torch.cat(all_indices)
    metrics = codebook_metrics(all_indices_cat, codebook_size=cfg.vq.codebook_size)

    vq_table = Table(title="Codebook Utilization (over validation set)")
    vq_table.add_column("Metric", style="cyan")
    vq_table.add_column("Value", style="green")
    vq_table.add_row("Active codes",  f"{metrics['active_codes']} / {cfg.vq.codebook_size}")
    vq_table.add_row("Utilization",   f"{metrics['utilization']:.3f}")
    vq_table.add_row("Perplexity",    f"{metrics['perplexity']:.1f} (max={cfg.vq.codebook_size})")
    console.print(vq_table)

    # ── Top-10 most used codes ─────────────────────────────────────────────────
    counts = metrics["counts"]
    top_vals, top_idx = counts.topk(10)
    top_table = Table(title="Top-10 Most Used Codes")
    top_table.add_column("Code", style="cyan")
    top_table.add_column("Assignments", style="green")
    top_table.add_column("Sample videos", style="dim")
    for code, count in zip(top_idx.tolist(), top_vals.tolist()):
        vids = code_to_videos.get(code, [])[:3]
        top_table.add_row(str(code), str(int(count)), ", ".join(str(v) for v in vids))
    console.print(top_table)

    # ── Action-free baseline ──────────────────────────────────────────────────
    # Predict next frame = current frame (no-op baseline)
    console.log("\nComputing action-free baseline (predict next = current)...")
    baseline_loss = 0.0
    n_base = 0
    for batch in val_loader:
        if n_base >= 50:
            break
        frames = batch["frames"].to(device, non_blocking=True)
        if frames.dim() == 5:
            tokens = model.encoder(frames)
        else:
            tokens = frames
        # predict z_{t+1} = z_t (copy baseline)
        z_t   = tokens[:, :-1]   # (B, T-1, N, D)
        z_tp1 = tokens[:, 1:]    # (B, T-1, N, D)
        # normalize before MSE to match JEPA loss
        z_t_n   = F.normalize(z_t.float(),   dim=-1)
        z_tp1_n = F.normalize(z_tp1.float(), dim=-1)
        baseline_loss += F.mse_loss(z_t_n, z_tp1_n).item()
        n_base += 1

    console.log(
        f"Action-free baseline loss (copy z_t → z_{{t+1}}): "
        f"{baseline_loss / max(n_base, 1):.4f}  "
        f"(HALO low-level: {total_loss_low / n:.4f})"
    )
    if (total_loss_low / n) < (baseline_loss / max(n_base, 1)):
        console.log("[green]HALO beats the action-free baseline ✓[/green]")
    else:
        console.log("[red]HALO does NOT beat the baseline — model may not be learning[/red]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",     default="configs/base.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_batches", type=int, default=200,
                        help="Number of validation batches to evaluate on")
    args, overrides = parser.parse_known_args()

    cfg = OmegaConf.load(args.config)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))

    evaluate(cfg, args.checkpoint, num_batches=args.num_batches)


if __name__ == "__main__":
    main()
