"""
离线评估指标。

E0 主要看：
  - AUC：排序能力，越高越好
  - LogLoss：概率校准，越低越好

在 test_std 和 test_rand 上分别汇报，对比 gap 反映曝光偏差。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import log_loss, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    split_name: str = "",
    return_arrays: bool = False,
    max_arrays: int = 50_000,
) -> dict[str, Any] | tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """
    在一个 DataLoader 上评估模型。

    return_arrays=True 时额外返回 (y_true, y_score)，最多 max_arrays 条（供可视化）。
    """
    model.eval()
    all_labels: list[float] = []
    all_scores: list[float] = []

    desc = f"eval {split_name}" if split_name else "eval"
    for batch in tqdm(loader, desc=desc, leave=False):
        history = batch["history"].to(device)
        target = batch["target"].to(device)
        labels = batch["label"].to(device)

        logits = model(history, target)
        probs = torch.sigmoid(logits)

        all_labels.extend(labels.cpu().numpy().tolist())
        all_scores.extend(probs.cpu().numpy().tolist())

    y_true = np.array(all_labels, dtype=np.float64)
    y_score = np.array(all_scores, dtype=np.float64)

    # 样本太多时随机下采样，画图够用且省磁盘
    if return_arrays and len(y_true) > max_arrays:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(y_true), size=max_arrays, replace=False)
        y_true_out = y_true[idx]
        y_score_out = y_score[idx]
    else:
        y_true_out = y_true
        y_score_out = y_score

    # 极端情况：全是 0 或全是 1 时 AUC 无定义
    auc = float("nan")
    if len(np.unique(y_true)) >= 2:
        auc = float(roc_auc_score(y_true, y_score))

    y_score_clip = np.clip(y_score, 1e-7, 1 - 1e-7)
    ll = float(log_loss(y_true, y_score_clip))

    metrics = {
        "split": split_name,
        "auc": auc,
        "logloss": ll,
        "n": int(len(y_true)),
        "positive_rate": float(y_true.mean()) if len(y_true) else float("nan"),
    }
    if return_arrays:
        return metrics, y_true_out, y_score_out
    return metrics
