#!/usr/bin/env python3
"""
数据准备入口：读配置 → 预处理 → 缓存 → 打印切分统计。

用法：
  # 全量 Pure（较慢，约 1–2 分钟）
  python scripts/prepare_data.py

  # 调试：500 用户（需在 configs/data_pure.yaml 设 subsample_users: 500）
  python scripts/prepare_data.py

  # 指定配置
  python scripts/prepare_data.py --config configs/data_pure.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 保证从项目根目录可 import src
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import KuaiRandSeqDataset, iter_sample_rows
from src.data.preprocess import (
    load_data_config,
    preprocess_logs,
    save_preprocessed,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="KuaiRand-Pure 数据预处理与切分")
    parser.add_argument(
        "--config",
        default="configs/data_pure.yaml",
        help="数据配置文件路径（默认 configs/data_pure.yaml）",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="只打印统计，不写 parquet 缓存",
    )
    parser.add_argument(
        "--subsample-users",
        type=int,
        default=None,
        help="调试用：只保留 N 个用户（覆盖配置文件中的 subsample_users）",
    )
    args = parser.parse_args()

    cfg = load_data_config(PROJECT_ROOT / args.config)
    if args.subsample_users is not None:
        cfg.subsample_users = args.subsample_users
    print("=" * 60)
    print("KuaiRand 数据预处理")
    print("=" * 60)
    print(f"配置: {args.config}")
    print(f"  version={cfg.version}, label={cfg.label}, max_seq_len={cfg.max_seq_len}")
    print(f"  切分比例: train={cfg.train_ratio}, val={cfg.val_ratio}, test_std={cfg.test_std_ratio}")
    if cfg.subsample_users:
        print(f"  subsample_users={cfg.subsample_users} （调试模式）")
    print()

    print("加载并预处理日志...")
    data = preprocess_logs(cfg)
    summary = data.summary()

    print("\n【行级切分】")
    for split_name, count in summary["split_counts"].items():
        rate_key = f"{split_name}_positive_rate"
        rate = summary.get(rate_key)
        rate_str = f", {cfg.label}={rate:.4f}" if rate is not None else ""
        print(f"  {split_name:12s}  rows={count:>9,}{rate_str}")

    print("\n【全局】")
    print(f"  用户数: {summary['users']:,}")
    print(f"  物品数: {summary['num_items']:,} （item_idx 1..N，0=padding）")
    print(f"  IPS: pi_rand={summary['propensity']['pi_rand']:.4f}, "
          f"pi_std={summary['propensity']['pi_std']:.4f}, "
          f"clip={summary['propensity']['ips_clip_max']}")

    print("\n【序列样本数】（展开 history+target 后）")
    for split_name in ("train", "val", "test_std", "test_rand"):
        ds = KuaiRandSeqDataset(data, split=split_name)
        desc = ds.describe()
        print(f"  {split_name:12s}  samples={desc['size']:>9,}  "
              f"pos_rate≈{desc.get('positive_rate_sampled', 0):.4f}")

    print("\n【样本示例】train 集前 2 条")
    for row in iter_sample_rows(data, "train", n=2):
        print(f"  {json.dumps(row, ensure_ascii=False)}")

    if not args.no_cache:
        cache_path = save_preprocessed(data)
        print(f"\n缓存已写入: {cache_path}")
        print("  - interactions.parquet")
        print("  - id_maps.json / user_slices.json / summary.json")
    else:
        print("\n（--no-cache：跳过写盘）")

    print("\n完成。下一步：实现 SASRec 模型 + train 脚本。")


if __name__ == "__main__":
    main()
