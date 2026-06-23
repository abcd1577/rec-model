"""
训练与验证循环。

一个 epoch 的流程：
  1. 在 train 上更新参数
  2. 在 val 上看 loss 和 AUC，保存最优 checkpoint
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.eval.metrics import evaluate_model
from src.trainers.tensorboard_logger import log_epoch


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[..., torch.Tensor],
    device: torch.device,
) -> float:
    """训练一个 epoch，返回平均 loss。"""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in tqdm(loader, desc="train", leave=False):
        history = batch["history"].to(device)
        target = batch["target"].to(device)
        labels = batch["label"].to(device)

        logits = model(history, target)
        loss = loss_fn(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        n_batches += 1

    return total_loss / max(n_batches, 1)


def fit(
    model: nn.Module,
    loaders: dict[str, DataLoader],
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[..., torch.Tensor],
    device: torch.device,
    epochs: int,
    checkpoint_dir: Path,
    writer: SummaryWriter | None = None,
) -> list[dict[str, Any]]:
    """
    完整训练流程。

    loaders 需包含至少：train, val
    每个 epoch 结束会在 val 上评估，AUC 最高时保存 best.pt
    """
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best_auc = -1.0

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, loaders["train"], optimizer, loss_fn, device)
        val_metrics = evaluate_model(model, loaders["val"], device, split_name="val")

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"val_{k}": v for k, v in val_metrics.items() if k != "split"},
        }
        history.append(record)

        if writer is not None:
            log_epoch(writer, epoch, train_loss, val_metrics)

        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | "
            f"val_auc={val_metrics['auc']:.4f} | val_logloss={val_metrics['logloss']:.4f}"
        )

        if val_metrics["auc"] > best_auc:
            best_auc = val_metrics["auc"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_auc": best_auc,
                },
                checkpoint_dir / "best.pt",
            )

    # 训练结束保存最后一轮（方便对比）
    torch.save({"model_state_dict": model.state_dict(), "epoch": epochs}, checkpoint_dir / "last.pt")
    return history
