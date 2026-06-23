"""KuaiRand EDA 统计指标。"""

from __future__ import annotations

import pandas as pd

FEEDBACK_COLS = [
    "is_click",
    "is_like",
    "is_follow",
    "is_comment",
    "is_forward",
    "is_hate",
    "long_view",
    "is_profile_enter",
]


def seq_length_stats(logs: pd.DataFrame) -> dict:
    seq_len = logs.groupby("user_id").size()
    return {
        "user_count": int(seq_len.shape[0]),
        "min": int(seq_len.min()),
        "max": int(seq_len.max()),
        "mean": float(seq_len.mean()),
        "median": float(seq_len.median()),
        "p90": float(seq_len.quantile(0.9)),
        "p95": float(seq_len.quantile(0.95)),
        "p99": float(seq_len.quantile(0.99)),
        "users_ge_50": int((seq_len >= 50).sum()),
        "users_ge_100": int((seq_len >= 100).sum()),
        "users_ge_200": int((seq_len >= 200).sum()),
    }


def feedback_rates(logs: pd.DataFrame) -> dict:
    rates = {c: float(logs[c].mean()) for c in FEEDBACK_COLS}
    rates["play_time_ms_median"] = float(logs["play_time_ms"].median())
    rates["duration_ms_median"] = float(logs["duration_ms"].median())
    rates["finish_rate_approx"] = float(
        (logs["play_time_ms"] >= logs["duration_ms"]).mean()
    )
    return rates


def build_eda_report(
    logs: pd.DataFrame,
    users: pd.DataFrame,
    video_basic: pd.DataFrame,
) -> dict:
    rand = logs[logs["is_rand"] == 1]
    std = logs[logs["is_rand"] == 0]
    log_vids = set(logs["video_id"].unique())
    pool_vids = set(video_basic["video_id"].unique())

    return {
        "dataset": "KuaiRand-Pure",
        "log_rows": int(len(logs)),
        "log_files": {
            src: int((logs["log_source"] == src).sum())
            for src in sorted(logs["log_source"].unique())
        },
        "unique_users_in_logs": int(logs["user_id"].nunique()),
        "unique_videos_in_logs": int(logs["video_id"].nunique()),
        "unique_videos_in_pool": int(video_basic["video_id"].nunique()),
        "user_features_rows": int(len(users)),
        "date_range": {
            "min": str(logs["datetime"].min()),
            "max": str(logs["datetime"].max()),
        },
        "is_rand_rate": float(logs["is_rand"].mean()),
        "sequence_length": seq_length_stats(logs),
        "feedback_rates_overall": feedback_rates(logs),
        "feedback_rates_by_source": {
            src: feedback_rates(logs[logs["log_source"] == src])
            for src in sorted(logs["log_source"].unique())
        },
        "tab_distribution": logs["tab"].value_counts().head(10).astype(int).to_dict(),
        "video_type_distribution": video_basic["video_type"].value_counts().astype(int).to_dict(),
        "user_active_degree": users["user_active_degree"].value_counts().astype(int).to_dict(),
        "missing_values_logs": {k: int(v) for k, v in logs.isnull().sum().items() if v > 0},
        "missing_values_users": {k: int(v) for k, v in users.isnull().sum().items() if v > 0},
        "debias_click_gap": {
            "random_click_rate": float(rand["is_click"].mean()),
            "standard_click_rate": float(std["is_click"].mean()),
            "random_rows": int(len(rand)),
            "standard_rows": int(len(std)),
        },
        "video_coverage": {
            "log_videos_in_pool": int(len(log_vids & pool_vids)),
            "log_videos_not_in_pool": int(len(log_vids - pool_vids)),
            "pool_videos_never_logged": int(len(pool_vids - log_vids)),
        },
    }
