"""Tiện ích dùng chung: đường dẫn đầu ra, ghi log, nạp dữ liệu + đặc trưng (có cache), style biểu đồ."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ffd import config as C  # noqa: E402
from ffd.data import audit_quality, load_raw  # noqa: E402
from ffd.features import build_features, feature_columns  # noqa: E402
from ffd.train import split_by_time  # noqa: E402

ROOT = C.PROJECT_ROOT
# FFD_SMOKE=1: chạy thử nhanh trên mẫu nhỏ, ghi ra thư mục riêng để không đè kết quả thật
SMOKE = os.environ.get("FFD_SMOKE") == "1"
REPORT_DIR = ROOT / "report" if not SMOKE else C.Paths().artifact_dir / "smoke"
FIG_DIR = REPORT_DIR / "figures"
RES_DIR = REPORT_DIR / "results"
CACHE_DIR = C.Paths().artifact_dir / ("experiments" if not SMOKE else "smoke")
for _d in (FIG_DIR, RES_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

LOG_PATH = RES_DIR / "run_log.txt"

# Tên hiển thị thống nhất giữa code, bảng và hình
MODEL_NAMES = {"rf": "Random Forest", "xgb": "XGBoost", "ae": "Autoencoder"}
MODEL_COLORS = {"rf": "#2a9d8f", "xgb": "#e76f51", "ae": "#264653"}
CLASS_NAMES = {0: "Hợp lệ", 1: "Gian lận"}
CLASS_COLORS = {0: "#5b8db8", 1: "#d1495b"}

CATEGORY_VI = {
    "entertainment": "Giải trí", "food_dining": "Ăn uống", "gas_transport": "Xăng dầu, di chuyển",
    "grocery_net": "Tạp hóa online", "grocery_pos": "Tạp hóa tại cửa hàng", "health_fitness": "Sức khỏe, thể hình",
    "home": "Nhà cửa", "kids_pets": "Trẻ em, thú cưng", "misc_net": "Khác online", "misc_pos": "Khác tại cửa hàng",
    "personal_care": "Chăm sóc cá nhân", "shopping_net": "Mua sắm online", "shopping_pos": "Mua sắm tại cửa hàng",
    "travel": "Du lịch",
}


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def save_json(obj, name: str) -> Path:
    path = RES_DIR / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)
    return path


def load_json(name: str):
    with open(RES_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    raise TypeError(type(o))


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "legend.frameon": False,
    })


def savefig(fig, name: str) -> Path:
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    log(f"  Lưu hình {path.name}")
    return path


# ---------------------------------------------------------------- dữ liệu
FEATURE_CACHE = C.Paths().artifact_dir / "experiments" / "features.parquet"
RAW_INFO = "data_info.json"


def prepare_dataset(force: bool = False) -> None:
    """Đọc CSV, kiểm tra chất lượng, tạo đặc trưng, chia train/val/test theo thời gian và cache ra parquet."""
    if FEATURE_CACHE.exists() and (RES_DIR / RAW_INFO).exists() and not force:
        log("Dùng cache đặc trưng có sẵn")
        return
    paths = C.Paths()
    t0 = time.time()
    log(f"Đọc {paths.train_csv.name} và {paths.test_csv.name}")
    train_raw, test_raw = load_raw(paths.train_csv), load_raw(paths.test_csv)
    full_raw = pd.concat([train_raw.assign(_set="train"), test_raw.assign(_set="test")], ignore_index=True)

    raw_csv = pd.read_csv(paths.train_csv, nrows=5, index_col=0)
    info = {
        "columns_raw": list(raw_csv.columns),
        "quality": {"train_file": audit_quality(train_raw), "test_file": audit_quality(test_raw)},
        "missing_by_column": {k: int(v) for k, v in full_raw.isna().sum().items() if v},
        "duplicate_rows_exact": int(full_raw.drop(columns=["trans_num"]).duplicated().sum()),
        "duplicate_trans_num": int(full_raw["trans_num"].duplicated().sum()),
        "n_rows": int(len(full_raw)), "n_fraud": int(full_raw[C.TARGET].sum()),
        "n_cards": int(full_raw["cc_num"].nunique()), "n_merchants": int(full_raw["merchant"].nunique()),
        "n_categories": int(full_raw["category"].nunique()), "n_states": int(full_raw["state"].nunique()),
        "time_start": str(full_raw["trans_time"].min()), "time_end": str(full_raw["trans_time"].max()),
        "amt_describe": {str(k): float(v) for k, v in full_raw["amt"].describe().items()},
        "amt_describe_by_class": {CLASS_NAMES[c]: {str(k): float(v) for k, v in g.describe().items()}
                                  for c, g in full_raw.groupby(C.TARGET)["amt"]},
        "merch_dist_deg": {
            "max_abs_dlat": float((full_raw["merch_lat"] - full_raw["lat"]).abs().max()),
            "max_abs_dlong": float((full_raw["merch_long"] - full_raw["long"]).abs().max()),
        },
    }
    log(f"Dữ liệu: {info['n_rows']:,} giao dịch, {info['n_fraud']:,} gian lận, {info['n_cards']:,} thẻ")

    log("Tạo đặc trưng hành vi theo thẻ (chỉ dùng giao dịch trước đó)")
    categories = sorted(train_raw["category"].astype(str).unique())
    feats = build_features(full_raw, categories)
    sp = split_by_time(feats)
    parts = []
    for name, df in sp.items():
        parts.append(df.assign(split=name))
    data = pd.concat(parts, ignore_index=True)
    keep = (["trans_num", "cc_num", "trans_time", "category", "merchant", "lat", "long", "merch_lat", "merch_long",
             "gender", "city_pop", "state", "card_tx_count", "split", C.TARGET] + feature_columns(categories))
    data = data[[c for c in dict.fromkeys(keep) if c in data.columns]]
    data["category"] = data["category"].astype(str)
    data["merchant"] = data["merchant"].astype(str)
    data["trans_num"] = data["trans_num"].astype(str)
    data["gender"] = data["gender"].astype(str)
    data["state"] = data["state"].astype(str)
    data.to_parquet(FEATURE_CACHE, index=False)
    info["categories"] = categories
    info["feature_cols"] = feature_columns(categories)
    info["splits"] = {k: {"rows": int(len(v)), "fraud": int(v[C.TARGET].sum()),
                          "fraud_rate": float(v[C.TARGET].mean()),
                          "start": str(v["trans_time"].min()), "end": str(v["trans_time"].max())}
                      for k, v in sp.items()}
    save_json(info, RAW_INFO)
    log(f"Đã cache đặc trưng ({len(data):,} dòng, {time.time() - t0:.0f}s)")


def load_dataset() -> tuple[pd.DataFrame, dict]:
    data = pd.read_parquet(FEATURE_CACHE)
    with open(ROOT / "report" / "results" / RAW_INFO, encoding="utf-8") as f:
        info = json.load(f)
    if SMOKE:
        # Mẫu nhỏ: 60k giao dịch hợp lệ + toàn bộ gian lận ở mỗi tập
        parts = [pd.concat([g[g[C.TARGET] == 0].sample(min(60_000, (g[C.TARGET] == 0).sum()), random_state=0),
                            g[g[C.TARGET] == 1]]).sort_values("trans_time") for _, g in data.groupby("split")]
        data = pd.concat(parts, ignore_index=True)
    return data, info


def xy(data: pd.DataFrame, split: str, cols: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    d = data[data["split"] == split]
    return d[cols], d[C.TARGET].to_numpy()
