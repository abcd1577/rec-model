#!/usr/bin/env python3
"""
E0 训练入口：SASRec + BCE baseline

用法：
  # 调试（500 用户，2 轮，较快）
  python scripts/train_sasrec.py --config configs/e0_sasrec_baseline.yaml \\
      --subsample-users 500 --epochs 2

  # 正式训练（全量，需先 python scripts/prepare_data.py）
  python scripts/train_sasrec.py --config configs/e0_sasrec_baseline.yaml

  # 训练时另开终端查看曲线
  tensorboard --logdir outputs/logs
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import KuaiRandSeqDataset, make_dataloaders
from src.data.preprocess import (
    load_data_config,
    load_preprocessed,
    preprocess_logs,
    save_preprocessed,
)
from src.eval.metrics import evaluate_model
from src.models.sasrec import SASRec
from src.trainers.losses import bce_loss
from src.trainers.tensorboard_logger import (
    create_summary_writer,
    log_hparams,
    log_test_metrics,
)
from src.trainers.train_loop import fit


def set_seed(seed: int) -> None:
    """固定随机种子，方便复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_experiment_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_or_build_data(data_cfg_path: Path, subsample_users: int | None) -> tuple:
    """
    优先读缓存 parquet；没有则现场 preprocess 并写盘。

    返回 (PreprocessedData, data_cfg)
    """
    data_cfg = load_data_config(data_cfg_path)
    if subsample_users is not None:
        data_cfg.subsample_users = subsample_users

    cache_dir = PROJECT_ROOT / data_cfg.cache_dir
    parquet_path = cache_dir / "interactions.parquet"

    if parquet_path.exists() and data_cfg.subsample_users is None:
        print(f"从缓存加载: {cache_dir}")
        data = load_preprocessed(cache_dir, data_cfg)
    else:
        print("预处理日志（无缓存或 subsample 模式）...")
        data = preprocess_logs(data_cfg)
        if data_cfg.subsample_users is None:
            save_preprocessed(data, cache_dir)

    return data, data_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="KuaiRand SASRec E0 训练")
    parser.add_argument("--config", default="configs/e0_sasrec_baseline.yaml")
    parser.add_argument("--subsample-users", type=int, default=None, help="调试用：只用 N 个用户")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖配置文件中的 epoch 数")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None, help="cuda / cpu / mps，默认自动选择")
    parser.add_argument("--no-tensorboard", action="store_true", help="关闭 TensorBoard 日志")
    args = parser.parse_args()

    exp_cfg = load_experiment_config(PROJECT_ROOT / args.config)
    data_cfg_path = PROJECT_ROOT / exp_cfg["data_config"]

    train_cfg = exp_cfg["train"]
    model_cfg = exp_cfg["model"]
    epochs = args.epochs or int(train_cfg["epochs"])
    batch_size = args.batch_size or int(train_cfg["batch_size"])
    seed = int(train_cfg.get("seed", 42))

    set_seed(seed)

    # 设备：Mac 可用 mps，有 NVIDIA 用 cuda
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"设备: {device}")

    # ---------- 数据 ----------
    data, data_cfg = load_or_build_data(data_cfg_path, args.subsample_users)
    loaders = make_dataloaders(data, batch_size=batch_size)

    print("样本数:")
    for split_name, loader in loaders.items():
        print(f"  {split_name:12s} {len(loader.dataset):>9,}")

    # ---------- 模型 ----------
    model = SASRec(
        num_items=data.num_items,
        hidden_size=int(model_cfg["hidden_size"]),
        num_layers=int(model_cfg["num_layers"]),
        num_heads=int(model_cfg["num_heads"]),
        max_seq_len=int(data_cfg.max_seq_len),
        dropout=float(model_cfg["dropout"]),
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"SASRec 参数量: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg["lr"]))

    ckpt_dir = PROJECT_ROOT / exp_cfg["output"]["checkpoint_dir"]
    tb_dir = PROJECT_ROOT / exp_cfg["output"].get("tensorboard_dir", "outputs/logs")

    writer = None
    if not args.no_tensorboard:
        writer = create_summary_writer(
            tb_dir,
            experiment_name=exp_cfg["experiment"]["name"],
        )
        print(f"TensorBoard 日志: {writer.log_dir}")
        print("  查看: tensorboard --logdir outputs/logs")

    print(f"\n开始训练 {epochs} 个 epoch（loss=bce）...")
    train_history = fit(model, loaders, optimizer, bce_loss, device, epochs, ckpt_dir, writer=writer)

    # ---------- 用 val AUC 最好的权重，在 test 集上评估 ----------
    best_ckpt = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    print(f"\n加载最佳 checkpoint（epoch={best_ckpt['epoch']}, val_auc={best_ckpt['val_auc']:.4f}）")

    results = {}
    pred_arrays: dict[str, tuple] = {}
    for split_name in ("test_std", "test_rand"):
        metrics, y_true, y_score = evaluate_model(
            model, loaders[split_name], device, split_name=split_name, return_arrays=True
        )
        results[split_name] = metrics
        pred_arrays[split_name] = (y_true, y_score)
        print(
            f"  {split_name:12s} AUC={metrics['auc']:.4f}  "
            f"LogLoss={metrics['logloss']:.4f}  n={metrics['n']:,}  pos_rate={metrics['positive_rate']:.4f}"
        )

    if results["test_std"]["auc"] == results["test_std"]["auc"]:  # not nan
        gap = results["test_rand"]["auc"] - results["test_std"]["auc"]
        print(f"\nAUC gap (test_rand - test_std) = {gap:+.4f}")
        print("  gap 为负说明 random 上更差，符合曝光偏差预期")

    if writer is not None:
        log_test_metrics(writer, results, step=epochs)
        log_hparams(
            writer,
            hparams={
                "lr": float(train_cfg["lr"]),
                "batch_size": batch_size,
                "epochs": epochs,
                "hidden_size": int(model_cfg["hidden_size"]),
                "num_layers": int(model_cfg["num_layers"]),
                "max_seq_len": int(data_cfg.max_seq_len),
                "subsample_users": args.subsample_users,
                "loss": exp_cfg["experiment"].get("loss", "bce"),
            },
            metrics={
                "hparam/best_val_auc": float(best_ckpt["val_auc"]),
                "hparam/test_std_auc": float(results["test_std"].get("auc", float("nan"))),
                "hparam/test_rand_auc": float(results["test_rand"].get("auc", float("nan"))),
            },
        )
        writer.close()
        print(f"TensorBoard 已关闭，日志在: {writer.log_dir}")

    # 保存指标 JSON + 训练历史 + 预测样本（供 plot_e0_results.py 画图）
    out_dir = PROJECT_ROOT / exp_cfg["output"]["metrics_file"]
    out_dir = out_dir.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = out_dir / "e0_metrics.json"
    if "metrics_file" in exp_cfg["output"]:
        metrics_path = PROJECT_ROOT / exp_cfg["output"]["metrics_file"]

    history_path = metrics_path.parent / "e0_training_history.json"
    predictions_path = metrics_path.parent / "e0_predictions.npz"

    payload = {
        "experiment": exp_cfg["experiment"]["name"],
        "epochs": epochs,
        "batch_size": batch_size,
        "subsample_users": args.subsample_users,
        "best_val_auc": float(best_ckpt["val_auc"]),
        "test": results,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(train_history, f, ensure_ascii=False, indent=2)

    np.savez_compressed(
        predictions_path,
        test_std_y_true=pred_arrays["test_std"][0],
        test_std_y_score=pred_arrays["test_std"][1],
        test_rand_y_true=pred_arrays["test_rand"][0],
        test_rand_y_score=pred_arrays["test_rand"][1],
    )

    print(f"\n指标已保存: {metrics_path}")
    print(f"训练历史: {history_path}")
    print(f"预测样本: {predictions_path}")
    print("可视化: python scripts/plot_e0_results.py")


if __name__ == "__main__":
    main()
