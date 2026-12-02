"""Định dạng số kiểu Việt Nam (dấu chấm phân cách nghìn, dấu phẩy thập phân) và nạp toàn bộ kết quả."""
from __future__ import annotations

import json

import pandas as pd

from .common import RES_DIR


def n(x) -> str:
    """Số nguyên: 1852394 -> 1.852.394"""
    return f"{int(round(float(x))):,}".replace(",", ".")


def fl(x, d: int = 4) -> str:
    """Số thực: 0.96041 -> 0,9604"""
    s = f"{float(x):,.{d}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def pct(x, d: int = 2) -> str:
    """Tỷ lệ: 0.00521 -> 0,52%"""
    return fl(float(x) * 100, d) + "%"


def sec(x) -> str:
    x = float(x)
    if x >= 60:
        return f"{int(x // 60)} phút {int(round(x % 60))} giây"
    return fl(x, 1) + " giây"


def load_all() -> dict:
    def j(name):
        p = RES_DIR / name
        if not p.exists():
            return None
        with open(p, encoding="utf-8") as f:
            return json.load(f)

    D = {
        "info": j("data_info.json"), "eda": j("eda_summary.json"), "train": j("training_summary.json"),
        "eval": j("evaluation_summary.json"), "system": j("system_summary.json"), "env": j("environment.json"),
        "api_demo": j("api_demo.json"),
    }
    for name in ("metrics_validation_variants", "metrics_test", "metrics_test_alert_budgets", "demo_predictions",
                 "feature_importance", "autoencoder_history", "outliers_iqr", "threshold_effect_test",
                 "tuning_validation"):
        p = RES_DIR / f"{name}.csv"
        D[name] = pd.read_csv(p) if p.exists() else None
    return D
