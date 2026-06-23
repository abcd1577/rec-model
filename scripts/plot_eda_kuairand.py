#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 KuaiRand-Pure 全部 EDA 可视化（dpi=300）。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.load_kuairand import load_logs, load_user_features, load_video_features
from src.eda.plots import FIG_DPI, run_all_plots

OUT_DIR = ROOT / "outputs" / "eda"


def main() -> None:
    print("Loading data...")
    logs = load_logs(version="pure")
    users = load_user_features(version="pure")
    video_basic, _ = load_video_features(version="pure")

    print(f"Generating plots (dpi={FIG_DPI})...")
    saved = run_all_plots(
        logs,
        users=users,
        video_basic=video_basic,
        out_dir=OUT_DIR,
        dpi=FIG_DPI,
        show=False,
    )
    print(f"\nSaved {len(saved)} plots to {OUT_DIR}")


if __name__ == "__main__":
    main()
