"""
E0 训练结果可视化（seaborn 主题，与 EDA 图风格一致）。

训练结束后运行：
  python scripts/plot_e0_results.py

读取：
  - outputs/results/e0_metrics.json
  - outputs/results/e0_training_history.json
  - outputs/results/e0_predictions.npz（可选，预测分布图）
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve

from src.eda.plots import FIG_DPI, PALETTE, setup_plot_style

# 测试集中文标签
SPLIT_LABELS = {
    "test_std": "标准推荐 (test_std)",
    "test_rand": "随机曝光 (test_rand)",
}


def _save(fig: plt.Figure, out_dir: Path, filename: str, dpi: int = FIG_DPI) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_training_curves(history: list[dict[str, Any]], out_dir: Path) -> Path:
    """
    图 1：训练曲线 —— train_loss 与 val_auc 随 epoch 变化。
    """
    setup_plot_style()
    df = pd.DataFrame(history)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    sns.lineplot(data=df, x="epoch", y="train_loss", ax=axes[0], marker="o", color=PALETTE[0])
    axes[0].set_title("训练损失")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")

    if "val_auc" in df.columns:
        sns.lineplot(data=df, x="epoch", y="val_auc", ax=axes[1], marker="o", color=PALETTE[2])
        best_idx = df["val_auc"].idxmax()
        best_row = df.loc[best_idx]
        axes[1].axhline(best_row["val_auc"], ls="--", color=PALETTE[3], alpha=0.7, lw=1)
        axes[1].scatter([best_row["epoch"]], [best_row["val_auc"]], color=PALETTE[3], s=60, zorder=5)
        axes[1].annotate(
            f"best epoch={int(best_row['epoch'])}\nAUC={best_row['val_auc']:.4f}",
            xy=(best_row["epoch"], best_row["val_auc"]),
            xytext=(8, -12),
            textcoords="offset points",
            fontsize=9,
        )
    axes[1].set_title("验证集 AUC")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("AUC")

    fig.suptitle("E0 SASRec 训练过程", y=1.02, fontsize=13)
    fig.tight_layout()
    return _save(fig, out_dir, "01_training_curves.png")


def plot_test_metrics_bar(metrics_payload: dict[str, Any], out_dir: Path) -> Path:
    """
    图 2：test_std vs test_rand 的 AUC / LogLoss 柱状对比。
    """
    setup_plot_style()
    test = metrics_payload.get("test", {})
    rows = []
    for split_key, label in SPLIT_LABELS.items():
        if split_key not in test:
            continue
        m = test[split_key]
        rows.append({"split": label, "metric": "AUC", "value": m["auc"]})
        rows.append({"split": label, "metric": "LogLoss", "value": m["logloss"]})
    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric_name in zip(axes, ["AUC", "LogLoss"]):
        sub = df[df["metric"] == metric_name]
        sns.barplot(data=sub, x="split", y="value", hue="split", ax=ax, palette=PALETTE[:2], legend=False)
        ax.set_title(metric_name)
        ax.set_xlabel("")
        ax.set_ylabel(metric_name)
        ax.tick_params(axis="x", rotation=15)
        for p in ax.patches:
            h = p.get_height()
            if h == h:  # not nan
                ax.annotate(f"{h:.4f}", (p.get_x() + p.get_width() / 2, h),
                            ha="center", va="bottom", fontsize=9, xytext=(0, 3), textcoords="offset points")

    std_auc = test.get("test_std", {}).get("auc", float("nan"))
    rand_auc = test.get("test_rand", {}).get("auc", float("nan"))
    if std_auc == std_auc and rand_auc == rand_auc:
        gap = rand_auc - std_auc
        fig.suptitle(f"E0 测试集对比  |  AUC gap (rand−std) = {gap:+.4f}", y=1.02, fontsize=13)

    fig.tight_layout()
    return _save(fig, out_dir, "02_test_std_vs_rand.png")


def plot_score_distribution(
    predictions: dict[str, tuple[np.ndarray, np.ndarray]],
    out_dir: Path,
) -> Path:
    """
    图 3：预测分数分布 —— 点击/未点击 两条 KDE（分面 test_std / test_rand）。
    """
    setup_plot_style()
    rows = []
    for split_key, (y_true, y_score) in predictions.items():
        label = SPLIT_LABELS.get(split_key, split_key)
        for yt, ys in zip(y_true, y_score):
            rows.append({
                "split": label,
                "is_click": "点击 (1)" if yt >= 0.5 else "未点击 (0)",
                "score": ys,
            })
    df = pd.DataFrame(rows)

    g = sns.FacetGrid(df, col="split", col_order=list(SPLIT_LABELS.values()), height=4, aspect=1.1, sharex=True)
    g.map_dataframe(sns.kdeplot, x="score", hue="is_click", fill=True, alpha=0.35, linewidth=1.5)
    g.add_legend(title="真实标签")
    g.set_axis_labels("预测点击概率", "密度")
    g.fig.suptitle("E0 预测分数分布（按真实标签）", y=1.05, fontsize=13)
    g.fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "03_score_distribution.png"
    g.fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(g.fig)
    return path


def plot_roc_curves(
    predictions: dict[str, tuple[np.ndarray, np.ndarray]],
    out_dir: Path,
) -> Path:
    """图 4：ROC 曲线（test_std vs test_rand 同框）。"""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    for i, (split_key, (y_true, y_score)) in enumerate(predictions.items()):
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc = roc_auc_score(y_true, y_score)
        label = SPLIT_LABELS.get(split_key, split_key)
        ax.plot(fpr, tpr, color=PALETTE[i], lw=2, label=f"{label}  (AUC={auc:.4f})")

    ax.plot([0, 1], [0, 1], ls="--", color="gray", alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("E0 ROC 曲线")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return _save(fig, out_dir, "04_roc_curves.png")


def plot_calibration(
    predictions: dict[str, tuple[np.ndarray, np.ndarray]],
    out_dir: Path,
    n_bins: int = 10,
) -> Path:
    """图 5：校准曲线 —— 预测概率分桶后，是否接近真实点击率。"""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    for i, (split_key, (y_true, y_score)) in enumerate(predictions.items()):
        if len(np.unique(y_true)) < 2:
            continue
        prob_true, prob_pred = calibration_curve(y_true, y_score, n_bins=n_bins, strategy="uniform")
        label = SPLIT_LABELS.get(split_key, split_key)
        ax.plot(prob_pred, prob_true, marker="o", color=PALETTE[i], label=label)

    ax.plot([0, 1], [0, 1], ls="--", color="gray", alpha=0.6, label="完美校准")
    ax.set_xlabel("预测概率（均值）")
    ax.set_ylabel("真实点击率")
    ax.set_title("E0 校准曲线")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return _save(fig, out_dir, "05_calibration.png")


def run_all_e0_plots(
    metrics_path: Path,
    history_path: Path,
    predictions_path: Path | None,
    out_dir: Path,
) -> list[Path]:
    """根据训练产出批量画图，返回生成的文件路径列表。"""
    import json

    with open(metrics_path, encoding="utf-8") as f:
        metrics_payload = json.load(f)
    with open(history_path, encoding="utf-8") as f:
        history = json.load(f)

    saved: list[Path] = []
    saved.append(plot_training_curves(history, out_dir))
    saved.append(plot_test_metrics_bar(metrics_payload, out_dir))

    if predictions_path is not None and predictions_path.exists():
        data = np.load(predictions_path)
        predictions = {}
        for key in ("test_std", "test_rand"):
            yt_key, ys_key = f"{key}_y_true", f"{key}_y_score"
            if yt_key in data and ys_key in data:
                predictions[key] = (data[yt_key], data[ys_key])
        if predictions:
            saved.append(plot_score_distribution(predictions, out_dir))
            saved.append(plot_roc_curves(predictions, out_dir))
            saved.append(plot_calibration(predictions, out_dir))

    return saved
