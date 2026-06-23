#!/usr/bin/env python3
"""
E0 训练结果可视化。

训练完成后运行（需先有 e0_metrics.json 和 e0_training_history.json）：
  python scripts/plot_e0_results.py

可选：若存在 e0_predictions.npz，会额外画分数分布 / ROC / 校准曲线。

图片输出到：outputs/figures/e0/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.plots_e0 import run_all_e0_plots


def main() -> None:
    parser = argparse.ArgumentParser(description="绘制 E0 训练结果图")
    parser.add_argument(
        "--metrics",
        default="outputs/results/e0_metrics.json",
        help="train_sasrec.py 生成的指标 JSON",
    )
    parser.add_argument(
        "--history",
        default="outputs/results/e0_training_history.json",
        help="每个 epoch 的 train_loss / val_auc",
    )
    parser.add_argument(
        "--predictions",
        default="outputs/results/e0_predictions.npz",
        help="预测样本（可选）",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs/figures/e0",
        help="PNG 输出目录",
    )
    args = parser.parse_args()

    metrics_path = PROJECT_ROOT / args.metrics
    history_path = PROJECT_ROOT / args.history
    predictions_path = PROJECT_ROOT / args.predictions
    out_dir = PROJECT_ROOT / args.out_dir

    if not metrics_path.exists():
        raise FileNotFoundError(f"找不到 {metrics_path}，请先运行 train_sasrec.py")
    if not history_path.exists():
        raise FileNotFoundError(f"找不到 {history_path}，请用最新版 train_sasrec.py 重新训练")

    pred_path = predictions_path if predictions_path.exists() else None
    saved = run_all_e0_plots(metrics_path, history_path, pred_path, out_dir)

    print("已生成 E0 可视化：")
    for p in saved:
        print(f"  {p.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
