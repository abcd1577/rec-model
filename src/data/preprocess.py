"""
KuaiRand 数据预处理：ID 映射、切分、IPS 权重。

设计依据：docs/superpowers/specs/2026-06-23-kuairand-pure-debias-design.md §2

切分逻辑（重要）：
  1. is_rand=1 的行 → 全部划入 test_rand（去偏测试集，不参与训练）
  2. is_rand=0 的行 → 按全局 time_ms 排序后做时间切分：
       train (80%) | val (10%) | test_std (10%)

序列样本构造时，test_rand 的 history 仍可引用该用户更早的 standard 行（因果合法）。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.load_kuairand import PROJECT_ROOT, load_logs

# padding token：SASRec 惯例用 index 0 表示「空位」
PAD_ITEM_ID = 0

# 切分名称常量，避免魔法字符串
SPLIT_TRAIN = "train"
SPLIT_VAL = "val"
SPLIT_TEST_STD = "test_std"
SPLIT_TEST_RAND = "test_rand"

SPLITS = (SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST_STD, SPLIT_TEST_RAND)


@dataclass
class IdMaps:
    """video_id 与连续整数索引的映射。0 保留给 padding。"""

    video_id_to_idx: dict[int, int]
    num_items: int  # 不含 padding 的真实物品数

    def map_series(self, video_ids: pd.Series) -> np.ndarray:
        """将一列 video_id 映射为模型输入用的 item index。"""
        return video_ids.map(self.video_id_to_idx).to_numpy(dtype=np.int64)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "num_items": self.num_items,
            "video_id_to_idx": {str(k): v for k, v in self.video_id_to_idx.items()},
        }

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> IdMaps:
        mapping = {int(k): int(v) for k, v in data["video_id_to_idx"].items()}
        return cls(video_id_to_idx=mapping, num_items=int(data["num_items"]))


@dataclass
class PropensityStats:
    """
    IPS 用的边际曝光概率（KuaiRand 简化版）。

    论文：Schnabel et al., ICML 2016
    KuaiRand 有 is_rand 字段，可把「随机插入」与「标准推荐」当作两种曝光机制。
    """

    pi_rand: float  # P(is_rand=1)
    pi_std: float  # P(is_rand=0)
    ips_clip_max: float

    def weight_for_row(self, is_rand: int | bool) -> float:
        """单条样本的 IPS 权重 = 1 / propensity，带上界裁剪。"""
        p = self.pi_rand if bool(is_rand) else self.pi_std
        w = 1.0 / max(p, 1e-8)
        return min(w, self.ips_clip_max)


@dataclass
class PreprocessConfig:
    """从 YAML 的 data 段解析出的预处理配置。"""

    version: str = "pure"
    label: str = "is_click"
    max_seq_len: int = 50
    tab_filter: int | None = None
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_std_ratio: float = 0.1
    ips_clip_max: float = 10.0
    subsample_users: int | None = None
    cache_dir: str = "outputs/cache/pure_v1"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PreprocessConfig:
        split = data.get("split", {})
        return cls(
            version=data.get("version", "pure"),
            label=data.get("label", "is_click"),
            max_seq_len=int(data.get("max_seq_len", 50)),
            tab_filter=data.get("tab_filter"),
            train_ratio=float(split.get("train_ratio", 0.8)),
            val_ratio=float(split.get("val_ratio", 0.1)),
            test_std_ratio=float(split.get("test_std_ratio", 0.1)),
            ips_clip_max=float(data.get("ips_clip_max", 10.0)),
            subsample_users=data.get("subsample_users"),
            cache_dir=data.get("cache_dir", "outputs/cache/pure_v1"),
        )

    def validate(self) -> None:
        total = self.train_ratio + self.val_ratio + self.test_std_ratio
        if not np.isclose(total, 1.0):
            raise ValueError(
                f"train/val/test_std 比例之和应为 1.0，当前为 {total:.4f}"
            )


@dataclass
class PreprocessedData:
    """
    预处理后的表：每一行仍对应一条原始曝光日志，但多了模型需要的列。

    序列样本在 dataset.py 里按「用户内时间顺序」动态截取 history，
    因此这里存的是行级表 + 用户边界，而不是提前展开所有 (history, target) 对。
    """

    frame: pd.DataFrame
    id_maps: IdMaps
    propensity: PropensityStats
    config: PreprocessConfig
    # 用户连续片段在 frame 中的起止（左闭右开）
    user_slices: dict[int, slice]

    @property
    def num_items(self) -> int:
        return self.id_maps.num_items

    def split_frame(self, split_name: str) -> pd.DataFrame:
        return self.frame[self.frame["split"] == split_name].copy()

    def summary(self) -> dict[str, Any]:
        """切分统计，供 prepare_data.py 打印。"""
        split_counts = self.frame["split"].value_counts().to_dict()
        label_col = self.config.label
        out: dict[str, Any] = {
            "rows": int(len(self.frame)),
            "users": int(self.frame["user_id"].nunique()),
            "num_items": self.num_items,
            "label": label_col,
            "split_counts": split_counts,
            "propensity": asdict(self.propensity),
        }
        for split_name in SPLITS:
            sub = self.frame[self.frame["split"] == split_name]
            if len(sub) == 0:
                continue
            out[f"{split_name}_positive_rate"] = float(sub[label_col].mean())
        return out


def build_id_maps(logs: pd.DataFrame) -> IdMaps:
    """
    为所有出现过的 video_id 分配 [1, num_items] 的整数索引。

    为什么从 1 开始？
      index 0 预留给 padding（历史不足 max_seq_len 时左侧补 0）。
    """
    unique_videos = sorted(logs["video_id"].unique())
    video_id_to_idx = {vid: idx + 1 for idx, vid in enumerate(unique_videos)}
    return IdMaps(video_id_to_idx=video_id_to_idx, num_items=len(unique_videos))


def compute_propensity(logs: pd.DataFrame, ips_clip_max: float) -> PropensityStats:
    """根据 is_rand 列估计全局边际 propensity。"""
    pi_rand = float(logs["is_rand"].mean())
    pi_std = 1.0 - pi_rand
    return PropensityStats(
        pi_rand=pi_rand,
        pi_std=pi_std,
        ips_clip_max=ips_clip_max,
    )


def assign_splits(logs: pd.DataFrame, cfg: PreprocessConfig) -> pd.Series:
    """
    为每一行打上 split 标签。

    规则：
      - random 表（is_rand=1）→ test_rand
      - standard 表（is_rand=0）→ 按 time_ms 全局排序后切 train/val/test_std
    """
    cfg.validate()

    split = pd.Series(index=logs.index, dtype="object")

    rand_mask = logs["is_rand"].astype(int) == 1
    split.loc[rand_mask] = SPLIT_TEST_RAND

    std = logs.loc[~rand_mask].sort_values("time_ms")
    n = len(std)
    train_end = int(n * cfg.train_ratio)
    val_end = int(n * (cfg.train_ratio + cfg.val_ratio))

    std_split = pd.Series(index=std.index, dtype="object")
    std_split.iloc[:train_end] = SPLIT_TRAIN
    std_split.iloc[train_end:val_end] = SPLIT_VAL
    std_split.iloc[val_end:] = SPLIT_TEST_STD

    split.loc[std_split.index] = std_split
    if split.isna().any():
        raise RuntimeError("存在未分配 split 的行，请检查 is_rand 字段。")
    return split


def _maybe_subsample_users(logs: pd.DataFrame, n_users: int | None, seed: int = 42) -> pd.DataFrame:
    """调试时只保留部分用户，加快迭代。"""
    if n_users is None:
        return logs
    users = logs["user_id"].unique()
    if n_users >= len(users):
        return logs
    rng = np.random.default_rng(seed)
    picked = rng.choice(users, size=n_users, replace=False)
    return logs[logs["user_id"].isin(picked)].copy()


def _build_user_slices(frame: pd.DataFrame) -> dict[int, slice]:
    """
    记录每个用户在 frame 中的连续区间。

    前提：frame 已按 [user_id, time_ms] 排序，同一用户的行必须连续。
    """
    slices: dict[int, slice] = {}
    for user_id, grp in frame.groupby("user_id", sort=False):
        start = int(grp.index[0])
        end = int(grp.index[-1]) + 1
        slices[int(user_id)] = slice(start, end)
    return slices


def preprocess_logs(cfg: PreprocessConfig, logs: pd.DataFrame | None = None) -> PreprocessedData:
    """
    主入口：原始日志 → 带 split / item_idx / ips_weight 的行表。

    参数：
      cfg   : 来自 configs/data_pure.yaml
      logs  : 可传入已加载的 DataFrame；默认自动 load_logs(cfg.version)
    """
    if logs is None:
        logs = load_logs(cfg.version)

    # 可选 tab 过滤
    if cfg.tab_filter is not None:
        logs = logs[logs["tab"] == cfg.tab_filter].copy()

    logs = _maybe_subsample_users(logs, cfg.subsample_users)

    if cfg.label not in logs.columns:
        raise KeyError(f"标签列 {cfg.label!r} 不在日志表中")

    # 去掉标签缺失行（EDA 显示仅极少数缺失）
    logs = logs.dropna(subset=[cfg.label, "video_id", "user_id", "time_ms", "is_rand"])
    logs[cfg.label] = logs[cfg.label].astype(np.float32)

    id_maps = build_id_maps(logs)
    propensity = compute_propensity(logs, cfg.ips_clip_max)

    frame = logs.copy()
    frame["split"] = assign_splits(frame, cfg)
    frame["item_idx"] = id_maps.map_series(frame["video_id"])
    frame["ips_weight"] = frame["is_rand"].apply(propensity.weight_for_row).astype(np.float32)

    # 用户内按时间排序，并重建连续整数行号（方便 slice）
    frame = frame.sort_values(["user_id", "time_ms"]).reset_index(drop=True)
    user_slices = _build_user_slices(frame)

    return PreprocessedData(
        frame=frame,
        id_maps=id_maps,
        propensity=propensity,
        config=cfg,
        user_slices=user_slices,
    )


def save_preprocessed(data: PreprocessedData, cache_dir: str | Path | None = None) -> Path:
    """落盘：parquet 行表 + id_maps/summary JSON。"""
    cache_dir = Path(cache_dir or data.config.cache_dir)
    if not cache_dir.is_absolute():
        cache_dir = PROJECT_ROOT / cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)

    data.frame.to_parquet(cache_dir / "interactions.parquet", index=False)
    with open(cache_dir / "id_maps.json", "w", encoding="utf-8") as f:
        json.dump(data.id_maps.to_json_dict(), f, ensure_ascii=False, indent=2)
    with open(cache_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(data.summary(), f, ensure_ascii=False, indent=2)

    # user_slices 体积大，存成紧凑 json
    slices_payload = {str(uid): [sl.start, sl.stop] for uid, sl in data.user_slices.items()}
    with open(cache_dir / "user_slices.json", "w", encoding="utf-8") as f:
        json.dump(slices_payload, f)

    return cache_dir


def load_preprocessed(cache_dir: str | Path, cfg: PreprocessConfig) -> PreprocessedData:
    """从缓存目录恢复 PreprocessedData。"""
    cache_dir = Path(cache_dir)
    if not cache_dir.is_absolute():
        cache_dir = PROJECT_ROOT / cache_dir

    frame = pd.read_parquet(cache_dir / "interactions.parquet")
    with open(cache_dir / "id_maps.json", encoding="utf-8") as f:
        id_maps = IdMaps.from_json_dict(json.load(f))
    with open(cache_dir / "user_slices.json", encoding="utf-8") as f:
        raw_slices = json.load(f)
    user_slices = {int(uid): slice(bounds[0], bounds[1]) for uid, bounds in raw_slices.items()}

    propensity = compute_propensity(frame, cfg.ips_clip_max)
    return PreprocessedData(
        frame=frame,
        id_maps=id_maps,
        propensity=propensity,
        config=cfg,
        user_slices=user_slices,
    )


def load_data_config(config_path: str | Path | None = None) -> PreprocessConfig:
    """读取 configs/data_pure.yaml。"""
    import yaml

    path = Path(config_path or PROJECT_ROOT / "configs" / "data_pure.yaml")
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return PreprocessConfig.from_dict(raw["data"])
