#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""KuaiRand-Pure 探索性数据分析（统计 JSON）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.load_kuairand import load_logs, load_user_features, load_video_features
from src.eda.stats import build_eda_report

OUTPUT_DIR = ROOT / "outputs" / "eda"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    logs = load_logs(version="pure")
    users = load_user_features(version="pure")
    video_basic, _ = load_video_features(version="pure")

    report = build_eda_report(logs, users, video_basic)
    out_path = OUTPUT_DIR / "kuairand_pure_eda_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
