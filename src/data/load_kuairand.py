"""KuaiRand 数据加载工具。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_data_dir(version: str = "pure") -> Path:
    """返回指定版本的数据目录。version: 'pure' | '1k'."""
    mapping = {
        "pure": PROJECT_ROOT / "data" / "KuaiRand" / "KuaiRand-Pure" / "data",
        "1k": PROJECT_ROOT / "data" / "KuaiRand" / "KuaiRand-1K" / "data",
    }
    if version not in mapping:
        raise ValueError(f"Unknown version: {version}. Use 'pure' or '1k'.")
    return mapping[version]


def _suffix(version: str) -> str:
    return "pure" if version == "pure" else "1k"


def load_logs(version: str = "pure", merge: bool = True) -> pd.DataFrame:
    """加载行为日志。merge=True 时合并三份日志并添加 log_source 列。"""
    data_dir = get_data_dir(version)
    suffix = _suffix(version)

    files = {
        "random_4_22_5_08": f"log_random_4_22_to_5_08_{suffix}.csv",
        "standard_4_08_4_21": f"log_standard_4_08_to_4_21_{suffix}.csv",
        "standard_4_22_5_08": f"log_standard_4_22_to_5_08_{suffix}.csv",
    }

    if not merge:
        return {name: pd.read_csv(data_dir / fname) for name, fname in files.items()}

    parts = []
    for source, fname in files.items():
        df = pd.read_csv(data_dir / fname)
        df["log_source"] = source
        parts.append(df)

    logs = pd.concat(parts, ignore_index=True)
    logs["datetime"] = pd.to_datetime(logs["time_ms"], unit="ms")
    return logs


def load_user_features(version: str = "pure") -> pd.DataFrame:
    suffix = _suffix(version)
    return pd.read_csv(get_data_dir(version) / f"user_features_{suffix}.csv")


def load_video_features(version: str = "pure") -> tuple[pd.DataFrame, pd.DataFrame]:
    suffix = _suffix(version)
    data_dir = get_data_dir(version)
    basic = pd.read_csv(data_dir / f"video_features_basic_{suffix}.csv")
    statistic = pd.read_csv(data_dir / f"video_features_statistic_{suffix}.csv")
    return basic, statistic
