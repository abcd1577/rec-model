"""KuaiRand-Pure EDA 可视化（scripts 与 notebook 共用）。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.eda.stats import FEEDBACK_COLS

FIG_DPI = 300
PALETTE = sns.color_palette("deep")


def setup_plot_style() -> None:
    """Seaborn 主题 + 中文字体（先 theme 后 font）。"""
    sns.set_theme(style="whitegrid", palette="deep", font_scale=1.05)
    plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "STHeiti"]
    plt.rcParams["axes.unicode_minus"] = False


def _save(fig: plt.Figure, out_dir: Path | None, filename: str, dpi: int) -> None:
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / filename, dpi=dpi, bbox_inches="tight")


def plot_sequence_length(
    logs: pd.DataFrame,
    upper_limit: int | None = None,
    out_dir: Path | None = None,
    dpi: int = FIG_DPI,
    show: bool = False,
) -> plt.Figure:
    seq_len = logs.groupby("user_id").size()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].hist(
        seq_len.clip(upper=upper_limit),
        bins=60,
        color=PALETTE[0],
        edgecolor="white",
        alpha=0.9,
    )
    axes[0].set_title("用户序列长度分布（截断至 300）")
    axes[0].set_xlabel("每个用户的交互条数")
    axes[0].set_ylabel("用户数")

    bp = axes[1].boxplot(seq_len, vert=True, patch_artist=True)
    bp["boxes"][0].set_facecolor(PALETTE[1])
    axes[1].set_title("用户序列长度箱线图")
    axes[1].set_ylabel("交互条数")

    fig.tight_layout()
    _save(fig, out_dir, "01_sequence_length.png", dpi)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_sequence_length_cdf(
    logs: pd.DataFrame,
    out_dir: Path | None = None,
    dpi: int = FIG_DPI,
    show: bool = False,
) -> plt.Figure:
    seq_len = logs.groupby("user_id").size().sort_values()
    cdf = np.arange(1, len(seq_len) + 1) / len(seq_len)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(seq_len.values, cdf, color=PALETTE[0], linewidth=2)
    ax.axvline(seq_len.median(), color=PALETTE[3], linestyle="--", label=f"中位数={seq_len.median():.0f}")
    ax.axvline(seq_len.quantile(0.9), color=PALETTE[2], linestyle="--", label=f"P90={seq_len.quantile(0.9):.0f}")
    ax.set_title("用户序列长度 CDF")
    ax.set_xlabel("每个用户的交互条数")
    ax.set_ylabel("累积比例")
    ax.legend()
    fig.tight_layout()
    _save(fig, out_dir, "05_sequence_length_cdf.png", dpi)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_feedback_rates(
    logs: pd.DataFrame,
    out_dir: Path | None = None,
    dpi: int = FIG_DPI,
    show: bool = False,
) -> plt.Figure:
    rates = logs[FEEDBACK_COLS].mean().sort_values(ascending=True)
    colors = sns.color_palette("deep", n_colors=len(rates))

    fig, ax = plt.subplots(figsize=(8, 5))
    rates.plot(kind="barh", ax=ax, color=colors)
    ax.set_title("多反馈信号正样本率（全量日志）")
    ax.set_xlabel("正样本率")
    fig.tight_layout()
    _save(fig, out_dir, "02_feedback_rates.png", dpi)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_feedback_correlation(
    logs: pd.DataFrame,
    out_dir: Path | None = None,
    dpi: int = FIG_DPI,
    show: bool = False,
) -> plt.Figure:
    corr = logs[FEEDBACK_COLS].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax,
    )
    ax.set_title("多反馈信号相关系数矩阵")
    fig.tight_layout()
    _save(fig, out_dir, "06_feedback_correlation.png", dpi)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_debias_comparison(
    logs: pd.DataFrame,
    out_dir: Path | None = None,
    dpi: int = FIG_DPI,
    show: bool = False,
) -> plt.Figure:
    metrics = ["is_click", "long_view", "is_like"]
    rows = []
    for label, mask in [("随机曝光", logs["is_rand"] == 1), ("标准推荐", logs["is_rand"] == 0)]:
        sub = logs[mask]
        for m in metrics:
            rows.append({"group": label, "metric": m, "rate": sub[m].mean()})

    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=df, x="metric", y="rate", hue="group", palette=PALETTE[:2], ax=ax)
    ax.set_title("曝光偏差：随机 vs 标准推荐的反馈率对比")
    ax.set_xlabel("反馈信号")
    ax.set_ylabel("正样本率")
    fig.tight_layout()
    _save(fig, out_dir, "03_debias_random_vs_standard.png", dpi)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_daily_volume(
    logs: pd.DataFrame,
    out_dir: Path | None = None,
    dpi: int = FIG_DPI,
    show: bool = False,
) -> plt.Figure:
    df = logs.copy()
    df["date_str"] = pd.to_datetime(df["date"], format="%Y%m%d")
    daily = df.groupby(["date_str", "is_rand"]).size().unstack(fill_value=0)
    col_map = {0: "标准推荐", 1: "随机曝光", 0.0: "标准推荐", 1.0: "随机曝光"}
    daily = daily.rename(columns={c: col_map.get(c, str(c)) for c in daily.columns})

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, col in enumerate(daily.columns):
        ax.plot(daily.index, daily[col], label=col, color=PALETTE[i], linewidth=1.8)
    ax.set_title("每日交互量（按曝光类型）")
    ax.set_xlabel("日期")
    ax.set_ylabel("交互条数")
    ax.legend()
    fig.tight_layout()
    _save(fig, out_dir, "04_daily_volume.png", dpi)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_log_source_volume(
    logs: pd.DataFrame,
    out_dir: Path | None = None,
    dpi: int = FIG_DPI,
    show: bool = False,
) -> plt.Figure:
    counts = logs["log_source"].value_counts()
    labels = {
        "random_4_22_5_08": "随机曝光\n(4/22-5/08)",
        "standard_4_08_4_21": "标准推荐\n(4/08-4/21)",
        "standard_4_22_5_08": "标准推荐\n(4/22-5/08)",
    }
    counts.index = [labels.get(i, i) for i in counts.index]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = PALETTE[: len(counts)]
    ax.bar(counts.index, counts.values, color=colors, edgecolor="white")
    ax.set_title("三份日志文件的交互量")
    ax.set_xlabel("日志来源")
    ax.set_ylabel("交互条数")
    fig.tight_layout()
    _save(fig, out_dir, "07_log_source_volume.png", dpi)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_play_progress(
    logs: pd.DataFrame,
    out_dir: Path | None = None,
    dpi: int = FIG_DPI,
    show: bool = False,
    sample_n: int = 200_000,
) -> plt.Figure:
    df = logs[["play_time_ms", "duration_ms", "is_rand"]].dropna()
    if len(df) > sample_n:
        df = df.sample(sample_n, random_state=42)
    df = df[df["duration_ms"] > 0].copy()
    df["play_ratio"] = (df["play_time_ms"] / df["duration_ms"]).clip(upper=2)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, mask, color in [
        ("标准推荐", df["is_rand"] == 0, PALETTE[0]),
        ("随机曝光", df["is_rand"] == 1, PALETTE[1]),
    ]:
        sns.kdeplot(df.loc[mask, "play_ratio"], ax=ax, label=label, color=color, fill=True, alpha=0.35)
    ax.set_xlim(0, 1.5)
    ax.set_title("观看进度分布 play_time / duration")
    ax.set_xlabel("观看比例（截断至 1.5）")
    ax.set_ylabel("密度")
    ax.legend()
    fig.tight_layout()
    _save(fig, out_dir, "08_play_progress.png", dpi)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_click_rate_by_hour(
    logs: pd.DataFrame,
    out_dir: Path | None = None,
    dpi: int = FIG_DPI,
    show: bool = False,
) -> plt.Figure:
    df = logs.copy()
    df["hour"] = (df["hourmin"] // 100).astype(int)
    hourly = df.groupby("hour")["is_click"].mean()

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(hourly.index, hourly.values, marker="o", color=PALETTE[0], linewidth=1.8)
    ax.set_title("各小时 Click 率")
    ax.set_xlabel("小时（0-23）")
    ax.set_ylabel("Click 率")
    ax.set_xticks(range(0, 24, 2))
    fig.tight_layout()
    _save(fig, out_dir, "09_click_rate_by_hour.png", dpi)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_click_rate_by_user_activity(
    logs: pd.DataFrame,
    users: pd.DataFrame,
    out_dir: Path | None = None,
    dpi: int = FIG_DPI,
    show: bool = False,
) -> plt.Figure:
    df = logs.merge(users[["user_id", "user_active_degree"]], on="user_id", how="left")
    order = df.groupby("user_active_degree")["is_click"].mean().sort_values(ascending=False).index
    agg = df.groupby("user_active_degree")["is_click"].mean().reindex(order)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(range(len(agg)), agg.values, color=PALETTE[: len(agg)], edgecolor="white")
    ax.set_xticks(range(len(agg)))
    ax.set_xticklabels(agg.index, rotation=35, ha="right")
    ax.set_title("不同用户活跃度的 Click 率")
    ax.set_xlabel("user_active_degree")
    ax.set_ylabel("Click 率")
    fig.tight_layout()
    _save(fig, out_dir, "10_click_rate_by_user_activity.png", dpi)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_video_popularity(
    logs: pd.DataFrame,
    out_dir: Path | None = None,
    dpi: int = FIG_DPI,
    show: bool = False,
) -> plt.Figure:
    vid_counts = logs["video_id"].value_counts()
    rank = np.arange(1, len(vid_counts) + 1)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(rank, vid_counts.values, color=PALETTE[0], linewidth=1.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("视频热度长尾分布（按曝光次数排序）")
    ax.set_xlabel("视频排名（log）")
    ax.set_ylabel("曝光次数（log）")
    fig.tight_layout()
    _save(fig, out_dir, "11_video_popularity_long_tail.png", dpi)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_video_duration(
    video_basic: pd.DataFrame,
    out_dir: Path | None = None,
    dpi: int = FIG_DPI,
    show: bool = False,
) -> plt.Figure:
    dur = (video_basic["video_duration"].dropna() / 1000).clip(upper=120)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(dur, bins=50, color=PALETTE[2], edgecolor="white", ax=ax)
    ax.set_title("候选池视频时长分布")
    ax.set_xlabel("视频时长（秒，截断至 120s）")
    ax.set_ylabel("视频数")
    fig.tight_layout()
    _save(fig, out_dir, "12_video_duration.png", dpi)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_click_rate_by_tab(
    logs: pd.DataFrame,
    out_dir: Path | None = None,
    dpi: int = FIG_DPI,
    show: bool = False,
    top_k: int = 8,
) -> plt.Figure:
    top_tabs = logs["tab"].value_counts().head(top_k).index
    df = logs[logs["tab"].isin(top_tabs)].copy()
    df["tab"] = df["tab"].astype(int).astype(str)
    agg = df.groupby("tab")["is_click"].mean().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(agg.index, agg.values, color=PALETTE[: len(agg)], edgecolor="white")
    ax.set_title(f"Top-{top_k} 场景的 Click 率")
    ax.set_xlabel("tab")
    ax.set_ylabel("Click 率")
    fig.tight_layout()
    _save(fig, out_dir, "13_click_rate_by_tab.png", dpi)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_play_time_by_exposure(
    logs: pd.DataFrame,
    out_dir: Path | None = None,
    dpi: int = FIG_DPI,
    show: bool = False,
    sample_n: int = 50_000,
) -> plt.Figure:
    df = logs[["play_time_ms", "is_rand"]].dropna()
    if len(df) > sample_n:
        df = df.sample(sample_n, random_state=42)
    df["play_sec"] = (df["play_time_ms"] / 1000).clip(upper=120)
    df["exposure"] = np.where(df["is_rand"] == 1, "随机曝光", "标准推荐")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.boxplot(data=df, x="exposure", y="play_sec", hue="exposure", palette=PALETTE[:2], ax=ax, fliersize=1, legend=False)
    ax.set_title("观看时长：随机 vs 标准（秒，截断至 120）")
    ax.set_xlabel("")
    ax.set_ylabel("play_time（秒）")
    fig.tight_layout()
    _save(fig, out_dir, "14_play_time_by_exposure.png", dpi)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def run_all_plots(
    logs: pd.DataFrame,
    upper_limit: int | None = None,
    users: pd.DataFrame | None = None,
    video_basic: pd.DataFrame | None = None,
    out_dir: Path | None = None,
    dpi: int = FIG_DPI,
    show: bool = False,
) -> list[str]:
    """运行全部 EDA 图表，返回已保存的文件名列表。"""
    setup_plot_style()

    plot_sequence_length(logs, upper_limit, out_dir, dpi, show)
    print("  ✓ 01 序列长度")
    plot_feedback_rates(logs, out_dir, dpi, show)
    print("  ✓ 02 反馈率")
    plot_debias_comparison(logs, out_dir, dpi, show)
    print("  ✓ 03 去偏对比")
    plot_daily_volume(logs, out_dir, dpi, show)
    print("  ✓ 04 每日交互量")
    plot_sequence_length_cdf(logs, out_dir, dpi, show)
    print("  ✓ 05 序列长度 CDF")
    plot_feedback_correlation(logs, out_dir, dpi, show)
    print("  ✓ 06 反馈相关性")
    plot_log_source_volume(logs, out_dir, dpi, show)
    print("  ✓ 07 日志来源")
    plot_play_progress(logs, out_dir, dpi, show)
    print("  ✓ 08 观看进度")
    plot_click_rate_by_hour(logs, out_dir, dpi, show)
    print("  ✓ 09 小时 Click 率")
    if users is not None:
        plot_click_rate_by_user_activity(logs, users, out_dir, dpi, show)
        print("  ✓ 10 用户活跃度 Click")
    plot_video_popularity(logs, out_dir, dpi, show)
    print("  ✓ 11 视频热度长尾")
    if video_basic is not None:
        plot_video_duration(video_basic, out_dir, dpi, show)
        print("  ✓ 12 视频时长")
    plot_click_rate_by_tab(logs, out_dir, dpi, show)
    print("  ✓ 13 场景 Click 率")
    plot_play_time_by_exposure(logs, out_dir, dpi, show)
    print("  ✓ 14 观看时长对比")

    if out_dir:
        return sorted(p.name for p in out_dir.glob("*.png"))
    return []
