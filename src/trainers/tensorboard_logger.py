"""
TensorBoard 日志封装。

用法：
  writer = create_summary_writer("outputs/logs/e0", comment="run1")
  log_epoch(writer, epoch=1, train_loss=0.5, val_auc=0.72, ...)
  writer.close()

启动可视化（在项目根目录）：
  tensorboard --logdir outputs/logs
  浏览器打开 http://localhost:6006
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from torch.utils.tensorboard import SummaryWriter


def create_summary_writer(
    log_dir: str | Path,
    experiment_name: str = "run",
    comment: str | None = None,
) -> SummaryWriter:
    """
    创建 SummaryWriter，每次训练写到独立子目录，避免覆盖旧实验。

    目录示例：outputs/logs/e0/e0_sasrec_baseline_20260623_153045
    """
    log_dir = Path(log_dir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{comment}" if comment else ""
    run_dir = log_dir / f"{experiment_name}{suffix}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(run_dir))
    writer.add_text("setup/log_dir", str(run_dir))
    return writer


def log_epoch(
    writer: SummaryWriter,
    epoch: int,
    train_loss: float,
    val_metrics: dict[str, Any] | None = None,
) -> None:
    """每个 epoch 结束写一次标量。"""
    writer.add_scalar("train/loss", train_loss, epoch)
    if val_metrics:
        if val_metrics.get("auc") == val_metrics.get("auc"):  # 非 nan
            writer.add_scalar("val/auc", val_metrics["auc"], epoch)
        writer.add_scalar("val/logloss", val_metrics.get("logloss", 0.0), epoch)
        writer.add_scalar("val/positive_rate", val_metrics.get("positive_rate", 0.0), epoch)


def log_test_metrics(
    writer: SummaryWriter,
    results: dict[str, dict[str, Any]],
    step: int,
) -> None:
    """
    训练结束后，把 test_std / test_rand 指标写入 TensorBoard。

    step 通常取最后一个 epoch 编号，方便和 val 曲线对齐。
    """
    for split_name, metrics in results.items():
        prefix = f"test/{split_name}"
        if metrics.get("auc") == metrics.get("auc"):
            writer.add_scalar(f"{prefix}/auc", metrics["auc"], step)
        writer.add_scalar(f"{prefix}/logloss", metrics.get("logloss", 0.0), step)
        writer.add_scalar(f"{prefix}/positive_rate", metrics.get("positive_rate", 0.0), step)

    if "test_std" in results and "test_rand" in results:
        std_auc = results["test_std"].get("auc")
        rand_auc = results["test_rand"].get("auc")
        if std_auc == std_auc and rand_auc == rand_auc:
            writer.add_scalar("test/auc_gap_rand_minus_std", rand_auc - std_auc, step)


def log_hparams(
    writer: SummaryWriter,
    hparams: dict[str, Any],
    metrics: dict[str, float],
) -> None:
    """
    记录超参数与最终指标（TensorBoard HParams 面板）。

    注意：hparams 的值只能是 str / float / bool。
    """
    flat_hparams: dict[str, str | float | bool] = {}
    for k, v in hparams.items():
        if v is None:
            flat_hparams[k] = "null"
        elif isinstance(v, (str, float, bool, int)):
            flat_hparams[k] = v if not isinstance(v, int) else float(v)
        else:
            flat_hparams[k] = str(v)

    writer.add_hparams(flat_hparams, metrics)
