"""
Training entry point for H-LAJEPA.

Usage:
    python scripts/train.py --config configs/base.yaml
    python scripts/train.py --config configs/base.yaml training.batch_size=128
    python scripts/train.py --config configs/base.yaml --resume /path/to/step_0032000.pt
"""

import os
import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TimeElapsedColumn

import wandb

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import HLAJEPA
from models.vq import codebook_metrics
from data.ssv2 import SSv2Dataset

console = Console()


# ── Optimizer / scheduler ────────────────────────────────────────────────────

def build_optimizer(model: nn.Module, cfg) -> torch.optim.Optimizer:
    # only optimize non-frozen params
    params = [p for p in model.parameters() if p.requires_grad]
    console.log(f"Trainable params: {sum(p.numel() for p in params) / 1e6:.1f}M")
    return torch.optim.AdamW(
        params,
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
        betas=(0.9, 0.95),
    )


def cosine_lr_schedule(step: int, cfg) -> float:
    warmup    = cfg.training.warmup_steps
    total     = cfg.training.max_steps
    min_ratio = cfg.training.get("min_lr_ratio", 0.01)
    if step < warmup:
        return step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return min_ratio + (1 - min_ratio) * cosine


# ── Checkpoint helpers ───────────────────────────────────────────────────────

def load_checkpoint(path: str, model: nn.Module, optimizer, device) -> int:
    console.log(f"Resuming from checkpoint: {path}")
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    step = ckpt["step"] + 1
    console.log(f"Resumed at step {step}")
    return step


def keep_last_n_checkpoints(ckpt_dir: Path, n: int = 3):
    """Delete old checkpoints, keeping only the most recent n."""
    ckpts = sorted(ckpt_dir.glob("step_*.pt"))
    for old in ckpts[:-n]:
        old.unlink()
        console.log(f"Deleted old checkpoint: {old.name}")


# ── Validation ───────────────────────────────────────────────────────────────

@torch.no_grad()
def run_validation(model, val_loader, device, cfg, max_batches: int = 100) -> dict:
    """Run evaluation on held-out validation clips. No EMA updates."""
    model.eval()
    total = {"loss_total": 0.0, "loss_low": 0.0, "loss_high": 0.0, "loss_vq": 0.0}
    all_indices = []
    n = 0
    for batch in val_loader:
        if n >= max_batches:
            break
        frames = batch["frames"].to(device, non_blocking=True)
        out = model(frames)
        total["loss_total"] += out.loss.item()
        total["loss_low"]   += out.loss_low.item()
        total["loss_high"]  += out.loss_high.item()
        total["loss_vq"]    += out.loss_vq.item()
        all_indices.append(out.action_indices.cpu())
        n += 1

    for k in total:
        total[k] /= max(n, 1)

    metrics = codebook_metrics(torch.cat(all_indices), codebook_size=cfg.vq.codebook_size)
    total["active_codes"] = metrics["active_codes"]
    total["utilization"]  = metrics["utilization"]
    total["perplexity"]   = metrics["perplexity"]
    return total


# ── Main training loop ───────────────────────────────────────────────────────

def train(cfg, resume: str = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    console.log(f"Device: {device}")

    # ── Model ────────────────────────────────────────────────────────────────
    model = HLAJEPA(cfg).to(device)

    # ── Data ─────────────────────────────────────────────────────────────────
    train_dataset = SSv2Dataset(cfg, split="train")
    train_loader  = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_dataset = SSv2Dataset(cfg, split="validation")
    val_loader  = DataLoader(
        val_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    # ── Optimizer ────────────────────────────────────────────────────────────
    optimizer = build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: cosine_lr_schedule(s, cfg)
    )

    # ── Resume ───────────────────────────────────────────────────────────────
    start_step = 0
    if resume:
        start_step = load_checkpoint(resume, model, optimizer, device)
        # Fast-forward scheduler to match resumed step
        for _ in range(start_step):
            scheduler.step()

    # ── W&B ──────────────────────────────────────────────────────────────────
    wandb.init(
        project=cfg.logging.project,
        name=cfg.logging.run_name,
        config=OmegaConf.to_container(cfg, resolve=True),
        resume="allow",
    )

    # ── Checkpointing ────────────────────────────────────────────────────────
    ckpt_dir = Path(cfg.logging.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── Training ─────────────────────────────────────────────────────────────
    step = start_step
    model.train()

    with Progress(SpinnerColumn(), *Progress.get_default_columns(),
                  TimeElapsedColumn()) as progress:
        task = progress.add_task("Training", total=cfg.training.max_steps,
                                 completed=start_step)

        while step < cfg.training.max_steps:
            for batch in train_loader:
                if step >= cfg.training.max_steps:
                    break

                frames = batch["frames"].to(device, non_blocking=True)  # (B,T,C,H,W)

                optimizer.zero_grad(set_to_none=True)
                out = model(frames)
                out.loss.backward()

                nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    cfg.training.grad_clip,
                )
                optimizer.step()
                scheduler.step()

                # ── Logging ──────────────────────────────────────────────────
                if step % cfg.logging.log_every == 0:
                    lr = scheduler.get_last_lr()[0]
                    # Use proper batch-level codebook metrics (not EMA proxy)
                    metrics = codebook_metrics(
                        out.action_indices, codebook_size=cfg.vq.codebook_size
                    )
                    log = {
                        "loss/total":       out.loss.item(),
                        "loss/low":         out.loss_low.item(),
                        "loss/high":        out.loss_high.item(),
                        "loss/vq":          out.loss_vq.item(),
                        "vq/active_codes":  metrics["active_codes"],
                        "vq/utilization":   metrics["utilization"],
                        "vq/perplexity":    metrics["perplexity"],
                        "lr":               lr,
                        "step":             step,
                    }
                    wandb.log(log, step=step)
                    progress.print(
                        f"[bold]step {step:6d}[/bold]  "
                        f"loss={out.loss.item():.4f}  "
                        f"low={out.loss_low.item():.4f}  "
                        f"high={out.loss_high.item():.4f}  "
                        f"vq_active={metrics['active_codes']}  "
                        f"vq_ppl={metrics['perplexity']:.1f}  lr={lr:.2e}"
                    )

                # ── Validation ───────────────────────────────────────────────
                val_every = cfg.logging.get("val_every", 5000)
                if step % val_every == 0 and step > start_step:
                    val_metrics = run_validation(model, val_loader, device, cfg,
                                                 max_batches=100)
                    wandb.log({f"val/{k}": v for k, v in val_metrics.items()},
                              step=step)
                    console.log(
                        f"[cyan]VAL step {step}[/cyan]  "
                        f"loss={val_metrics['loss_total']:.4f}  "
                        f"low={val_metrics['loss_low']:.4f}  "
                        f"high={val_metrics['loss_high']:.4f}  "
                        f"vq_active={val_metrics['active_codes']}  "
                        f"vq_ppl={val_metrics['perplexity']:.1f}"
                    )
                    model.train()

                # ── Checkpoint ───────────────────────────────────────────────
                if step % cfg.logging.ckpt_every == 0 and step > start_step:
                    ckpt_path = ckpt_dir / f"step_{step:07d}.pt"
                    torch.save({
                        "step": step,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "cfg": OmegaConf.to_container(cfg),
                    }, ckpt_path)
                    console.log(f"Saved checkpoint: {ckpt_path}")
                    keep_last_n_checkpoints(ckpt_dir, n=3)

                step += 1
                progress.advance(task)

    wandb.finish()
    console.log("Training complete.")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--resume", default=None,
                        help="Path to checkpoint .pt file to resume from")
    args, overrides = parser.parse_known_args()

    cfg = OmegaConf.load(args.config)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))

    console.log(OmegaConf.to_yaml(cfg))
    train(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
