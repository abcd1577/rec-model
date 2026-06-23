"""
PyTorch Dataset：把行级日志展开为 (history, target, label) 序列样本。

设计依据：design spec §2.2
  history_t = 用户时间线中当前行之前的最多 max_seq_len 个 video（item_idx）
  target_t  = 当前行的 video
  label_t   = 当前行的 is_click（或配置中的其他二值标签）

为什么 history 用「全部曝光行」而不是仅 click=1？
  我们的任务是「给定一次曝光，预测是否点击」，与 DIN/曝光级 CTR 一致；
  未点击的曝光同样携带「用户刚看过什么」的信息。
"""

from __future__ import annotations

from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.preprocess import (
    PAD_ITEM_ID,
    PreprocessedData,
    SPLIT_TEST_RAND,
    SPLIT_TEST_STD,
    SPLIT_TRAIN,
    SPLIT_VAL,
)


class KuaiRandSeqDataset(Dataset):
    """
    序列推荐样本集。

    参数：
      data        : preprocess_logs() 的返回值
      split       : 'train' | 'val' | 'test_std' | 'test_rand'
      max_seq_len : 历史长度上限，默认读 config.max_seq_len

    返回字典键：
      history : LongTensor [max_seq_len]，左侧 padding 为 0
      target  : LongTensor 标量，当前候选 video 的 item_idx
      label   : FloatTensor 标量，0/1
      weight  : FloatTensor 标量，IPS 权重（E1 使用）
      is_rand : FloatTensor 标量，是否随机曝光（分析用）
    """

    def __init__(
        self,
        data: PreprocessedData,
        split: str,
        max_seq_len: int | None = None,
    ) -> None:
        self.data = data
        self.split = split
        self.max_seq_len = max_seq_len or data.config.max_seq_len
        self.label_col = data.config.label

        # 预计算：哪些 (user_id, 用户内位置) 属于目标 split
        self._samples: list[tuple[int, int]] = []
        self._build_sample_index()

    def _build_sample_index(self) -> None:
        """
        扫描每个用户的时间线，收集属于目标 split 的行。

        用户内第 pos 行（0-based）成为样本的条件：
          1. 该行 split == self.split
          2. pos > 0 或允许无历史样本——我们允许 pos==0（history 全 padding）

        存储 (user_id, pos) 而非全局行号，避免用户切片变化时出错。
        """
        frame = self.data.frame
        for user_id, sl in self.data.user_slices.items():
            user_rows = frame.iloc[sl]
            # 用户内位置
            for pos in range(len(user_rows)):
                if user_rows.iloc[pos]["split"] != self.split:
                    continue
                self._samples.append((user_id, pos))

    def __len__(self) -> int:
        return len(self._samples)

    def _user_item_label_arrays(self, user_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """取出某用户整段序列的数组视图（避免逐行 iloc）。"""
        sl = self.data.user_slices[user_id]
        chunk = self.data.frame.iloc[sl]
        items = chunk["item_idx"].to_numpy(dtype=np.int64)
        labels = chunk[self.label_col].to_numpy(dtype=np.float32)
        weights = chunk["ips_weight"].to_numpy(dtype=np.float32)
        is_rand = chunk["is_rand"].to_numpy(dtype=np.float32)
        return items, labels, weights, is_rand, chunk["split"].to_numpy()

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        user_id, pos = self._samples[index]
        items, labels, weights, is_rand_arr, _ = self._user_item_label_arrays(user_id)

        # 历史：当前位置之前的 item_idx
        start = max(0, pos - self.max_seq_len)
        hist = items[start:pos]

        # 左侧 pad 到 max_seq_len
        history = np.full(self.max_seq_len, PAD_ITEM_ID, dtype=np.int64)
        if len(hist) > 0:
            history[-len(hist) :] = hist

        return {
            "history": torch.from_numpy(history),
            "target": torch.tensor(items[pos], dtype=torch.long),
            "label": torch.tensor(labels[pos], dtype=torch.float32),
            "weight": torch.tensor(weights[pos], dtype=torch.float32),
            "is_rand": torch.tensor(is_rand_arr[pos], dtype=torch.float32),
        }

    def describe(self) -> dict[str, float | int]:
        """数据集简要统计（notebooks / 脚本里可调用）。"""
        if len(self._samples) == 0:
            return {"size": 0}
        labels = []
        for user_id, pos in self._samples[: min(len(self._samples), 200_000)]:
            _, lab, _, _, _ = self._user_item_label_arrays(user_id)
            labels.append(float(lab[pos]))
        labels_arr = np.array(labels, dtype=np.float32)
        return {
            "size": len(self._samples),
            "positive_rate_sampled": float(labels_arr.mean()),
            "max_seq_len": self.max_seq_len,
        }


def make_dataloaders(
    data: PreprocessedData,
    batch_size: int = 256,
    num_workers: int = 0,
) -> dict[str, torch.utils.data.DataLoader]:
    """
    一次性创建 train / val / test_std / test_rand 四个 DataLoader。

    训练脚本后续直接调用此函数即可。
    """
    from torch.utils.data import DataLoader

    loaders = {}
    for split_name in (SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST_STD, SPLIT_TEST_RAND):
        ds = KuaiRandSeqDataset(data, split=split_name)
        shuffle = split_name == SPLIT_TRAIN
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=False,
        )
    return loaders


def iter_sample_rows(data: PreprocessedData, split: str, n: int = 3) -> Iterator[dict]:
    """
    调试辅助：打印前 n 条样本的明文信息（给 notebook 用）。

    示例：
      for row in iter_sample_rows(data, 'train', n=2):
          print(row)
    """
    ds = KuaiRandSeqDataset(data, split=split)
    for i in range(min(n, len(ds))):
        sample = ds[i]
        yield {
            "index": i,
            "history_tail": sample["history"][-5:].tolist(),
            "target": int(sample["target"]),
            "label": float(sample["label"]),
            "weight": float(sample["weight"]),
        }
