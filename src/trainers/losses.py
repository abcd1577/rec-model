"""
训练损失函数。

E0 使用标准 BCE（Binary Cross Entropy）。
E1/E2 会在这里加 IPS、DRO（后续实现）。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def bce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    二分类交叉熵（带 logits 版本，内部会做 sigmoid）。

    参数：
      logits  : 模型输出，形状 [batch]
      labels  : 0/1 标签，形状 [batch]
      weights : 可选样本权重；E0 不用，E1 IPS 会用
    """
    if weights is None:
        return F.binary_cross_entropy_with_logits(logits, labels)

    # reduction='none' 先算每条样本的损失，再按权重求平均
    per_sample = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    return (per_sample * weights).mean()
