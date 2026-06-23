"""
SASRec：Self-Attentive Sequential Recommendation

论文：Kang & McAuley, ICDM 2018
https://arxiv.org/abs/1808.09781

本项目的用法（曝光级点击预测）：
  - 输入 history：用户过去看过的 video_id 序列（item_idx）
  - 输入 target：当前正在展示的 video_id
  - 输出 logit：预测 is_click 的概率（训练时用 BCE）

和论文原版的区别：
  - 原版预测「下一个 item」；我们预测「当前 candidate 是否点击」
  - 打分方式仍是：序列编码向量 与 target embedding 做点积
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SASRec(nn.Module):
    def __init__(
        self,
        num_items: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        num_heads: int = 2,
        max_seq_len: int = 50,
        dropout: float = 0.2,
    ) -> None:
        """
        参数：
          num_items   : 物品总数（不含 padding）；embedding 表大小 = num_items + 1
          hidden_size : 向量维度，和 Transformer 的 d_model 一致
          max_seq_len : 历史序列最大长度，决定位置编码长度
        """
        super().__init__()
        self.num_items = num_items
        self.hidden_size = hidden_size
        self.max_seq_len = max_seq_len

        # item_idx=0 是 padding，真实物品从 1 开始
        self.item_emb = nn.Embedding(num_items + 1, hidden_size, padding_idx=0)
        self.pos_emb = nn.Embedding(max_seq_len, hidden_size)

        # PyTorch 内置 TransformerEncoder（batch_first=True 方便阅读）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)

        self._init_weights()

    def _init_weights(self) -> None:
        """Embedding 用较小方差初始化，训练更稳。"""
        nn.init.normal_(self.item_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        # padding 行保持为 0
        with torch.no_grad():
            self.item_emb.weight[0].zero_()

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        因果 mask：位置 i 只能看见 <= i 的历史，不能偷看未来。
        True 表示「禁止 attend」。
        """
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)
        return mask

    def encode_history(self, history: torch.Tensor) -> torch.Tensor:
        """
        把 history 编成一条用户兴趣向量。

        输入 history: [batch, seq_len]，左侧 0 为 padding
        输出: [batch, hidden_size]，取**最后一个时间步**的表示
              （最近看过的视频在序列最右侧）
        """
        batch_size, seq_len = history.shape
        device = history.device

        # 物品向量 + 位置向量
        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        x = self.item_emb(history) + self.pos_emb(positions)
        x = self.dropout(self.layer_norm(x))

        # padding 位置不参与 attention（item_idx == 0）
        key_padding_mask = history.eq(0)

        causal_mask = self._causal_mask(seq_len, device)
        x = self.transformer(
            x,
            mask=causal_mask,
            src_key_padding_mask=key_padding_mask,
        )

        # 历史有效信息集中在序列最右侧，直接取最后一个位置
        return x[:, -1, :]

    def forward(self, history: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        前向计算点击 logit。

        history: [batch, seq_len]
        target : [batch] 当前曝光视频的 item_idx
        返回    : [batch] 未过 sigmoid 的 logit
        """
        user_vec = self.encode_history(history)  # [B, H]
        target_vec = self.item_emb(target)       # [B, H]
        # 点积打分：兴趣向量与候选视频越相似，logit 越高
        logits = (user_vec * target_vec).sum(dim=-1) / math.sqrt(self.hidden_size)
        return logits
