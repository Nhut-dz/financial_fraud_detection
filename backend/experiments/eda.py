"""Phân tích khám phá dữ liệu (Chương 3): phân bố lớp, đặc trưng tài chính, tương quan, ngoại lai, chuẩn hóa."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter, PercentFormatter
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from ffd import config as C
from ffd.features import FEATURE_LABELS_VI, NUMERIC_FEATURES

from .common import (CATEGORY_VI, CLASS_COLORS, CLASS_NAMES, load_dataset, log, save_json, savefig, setup_style)

SPLIT_VI = {"train": "Huấn luyện", "val": "Xác thực", "test": "Kiểm thử"}
thousands = FuncFormatter(lambda x, _: f"{x:,.0f}")


def fig_class_distribution(data: pd.DataFrame) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.1, 1.3, 1]})
    counts = data[C.TARGET].value_counts().sort_index()
    ax = axes[0]
    bars = ax.bar([CLASS_NAMES[i] for i in counts.index], counts.values, color=[CLASS_COLORS[i] for i in counts.index])
    ax.set_yscale("log")
    ax.set_title("(a) Số giao dịch theo lớp (thang log)")
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:,}\n({v / counts.sum():.2%})", ha="center", fontsize=9)
    ax.set_ylim(1e3, counts.max() * 8)
    ax.yaxis.set_major_formatter(thousands)

    ax = axes[1]
    g = data.groupby("split")[C.TARGET].agg(["size", "sum"]).loc[["train", "val", "test"]]
    x = np.arange(len(g))
    ax.bar(x - 0.2, g["size"] - g["sum"], 0.4, color=CLASS_COLORS[0], label="Hợp lệ")
    ax2 = ax.twinx()
    ax2.bar(x + 0.2, g["sum"], 0.4, color=CLASS_COLORS[1], label="Gian lận")
    ax.set_xticks(x, [SPLIT_VI[s] for s in g.index])
    ax.set_title("(b) Số giao dịch theo tập dữ liệu")
    ax.yaxis.set_major_formatter(thousands)
    ax2.yaxis.set_major_formatter(thousands)
    ax.set_ylabel("Hợp lệ")
    ax2.set_ylabel("Gian lận", color=CLASS_COLORS[1])
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right")

    ax = axes[2]
    rate = g["sum"] / g["size"]
    bars = ax.bar([SPLIT_VI[s] for s in g.index], rate.values, color=CLASS_COLORS[1], alpha=0.85)
    for b, v in zip(bars, rate.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3%}", ha="center", va="bottom", fontsize=9)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=2))
    ax.set_title("(c) Tỷ lệ gian lận theo tập dữ liệu")
    fig.tight_layout()
    savefig(fig, "fig_3_1_class_distribution")
    return {"counts": {CLASS_NAMES[int(k)]: int(v) for k, v in counts.items()},
            "fraud_rate_overall": float(data[C.TARGET].mean()),
            "imbalance_ratio": float(counts[0] / counts[1])}


def fig_monthly(data: pd.DataFrame) -> dict:
    m = data.set_index("trans_time").resample("MS")[C.TARGET].agg(["size", "sum"])
    m["rate"] = m["sum"] / m["size"]
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.bar(m.index, m["size"], width=20, color="#b8c4d6", label="Số giao dịch")
    ax.yaxis.set_major_formatter(thousands)
    ax.set_ylabel("Số giao dịch / tháng")
    ax2 = ax.twinx()
    ax2.plot(m.index, m["rate"], color=CLASS_COLORS[1], marker="o", lw=2, label="Tỷ lệ gian lận")
    ax2.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax2.set_ylabel("Tỷ lệ gian lận", color=CLASS_COLORS[1])
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    for name in ("val", "test"):
        start = data.loc[data["split"] == name, "trans_time"].min()
        ax.axvline(start, color="k", ls="--", lw=1)
        ax.text(start, ax.get_ylim()[1] * 0.97, f" bắt đầu tập {SPLIT_VI[name].lower()}", fontsize=9, va="top")
    ax.set_title("Số giao dịch và tỷ lệ gian lận theo tháng (01/2019 – 12/2020)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left")
    fig.tight_layout()
    savefig(fig, "fig_3_2_monthly")
    return {"monthly_rate_min": float(m["rate"].min()), "monthly_rate_max": float(m["rate"].max()),
            "monthly_rate_max_month": str(m["rate"].idxmax().date()), "monthly_rate_min_month": str(m["rate"].idxmin().date())}


def fig_amount(data: pd.DataFrame) -> dict:
    tr = data[data["split"] == "train"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    bins = np.logspace(0, np.log10(tr["amt"].max()), 70)
    for c in (0, 1):
        axes[0].hist(tr.loc[tr[C.TARGET] == c, "amt"], bins=bins, density=True, alpha=0.55,
                     color=CLASS_COLORS[c], label=CLASS_NAMES[c])
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Số tiền giao dịch (USD, thang log)")
    axes[0].set_ylabel("Mật độ")
    axes[0].set_title("(a) Phân bố số tiền theo lớp")
    axes[0].legend()

    edges = [0, 10, 50, 100, 200, 300, 500, 800, 1000, 1500, np.inf]
    labels = ["<10", "10–50", "50–100", "100–200", "200–300", "300–500", "500–800", "800–1k", "1k–1,5k", "≥1,5k"]
    b = pd.cut(tr["amt"], edges, labels=labels, right=False)
    rate = tr.groupby(b, observed=False)[C.TARGET].mean()
    axes[1].bar(labels, rate.values, color=CLASS_COLORS[1], alpha=0.85)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1].set_xlabel("Khoảng số tiền (USD)")
    axes[1].set_ylabel("Tỷ lệ gian lận")
    axes[1].set_title("(b) Tỷ lệ gian lận theo khoảng số tiền")
    axes[1].tick_params(axis="x", rotation=35)
    fig.tight_layout()
    savefig(fig, "fig_3_3_amount")
    return {"fraud_rate_by_amount_bin": {k: float(v) for k, v in rate.items()}}


def fig_hour(data: pd.DataFrame) -> dict:
    tr = data[data["split"] == "train"]
    g = tr.groupby("hour")[C.TARGET].agg(["size", "sum"])
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.bar(g.index, g["size"], color="#b8c4d6", label="Số giao dịch")
    ax.yaxis.set_major_formatter(thousands)
    ax.set_xlabel("Giờ trong ngày")
    ax.set_ylabel("Số giao dịch")
    ax2 = ax.twinx()
    ax2.plot(g.index, g["sum"] / g["size"], color=CLASS_COLORS[1], marker="o", lw=2, label="Tỷ lệ gian lận")
    ax2.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax2.set_ylabel("Tỷ lệ gian lận", color=CLASS_COLORS[1])
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    for h in C.NIGHT_HOURS:
        ax.axvspan(h - 0.5, h + 0.5, color="#ffe8a3", alpha=0.45, zorder=0)
    ax.set_xticks(range(24))
    ax.set_title("Số giao dịch và tỷ lệ gian lận theo giờ (vùng vàng: khung giờ đêm 22h–3h, tập huấn luyện)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center")
    fig.tight_layout()
    savefig(fig, "fig_3_4_hour")
    night = tr["is_night"] == 1
    return {"fraud_rate_night": float(tr.loc[night, C.TARGET].mean()), "fraud_rate_day": float(tr.loc[~night, C.TARGET].mean()),
            "share_fraud_at_night": float(tr.loc[tr[C.TARGET] == 1, "is_night"].mean()),
            "share_all_at_night": float(night.mean())}


def fig_category(data: pd.DataFrame) -> dict:
    tr = data[data["split"] == "train"]
    g = tr.groupby("category")[C.TARGET].agg(["size", "sum"])
    g["rate"] = g["sum"] / g["size"]
    g = g.sort_values("rate")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    labels = [f"{CATEGORY_VI.get(c, c)} ({c})" for c in g.index]
    axes[0].barh(labels, g["size"], color="#b8c4d6")
    axes[0].xaxis.set_major_formatter(thousands)
    axes[0].set_title("(a) Số giao dịch theo loại dịch vụ")
    axes[1].barh(labels, g["rate"], color=CLASS_COLORS[1], alpha=0.85)
    axes[1].xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    axes[1].set_title("(b) Tỷ lệ gian lận theo loại dịch vụ")
    for y, v in enumerate(g["rate"]):
        axes[1].text(v, y, f" {v:.2%}", va="center", fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig_3_5_category")
    return {"fraud_rate_by_category": {c: float(v) for c, v in g["rate"].items()},
            "fraud_count_by_category": {c: int(v) for c, v in g["sum"].items()}}


ENGINEERED = ["amt_ratio_card_mean", "amt_sum_24h", "n_tx_24h", "hours_since_prev", "dist_home_merch_km", "speed_kmh"]


def fig_engineered(data: pd.DataFrame) -> dict:
    tr = data[data["split"] == "train"]
    sample = pd.concat([tr[tr[C.TARGET] == 0].sample(200_000, random_state=C.SEED), tr[tr[C.TARGET] == 1]])
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    stats = {}
    for ax, col in zip(axes.ravel(), ENGINEERED):
        vals = [sample.loc[sample[C.TARGET] == c, col].clip(lower=0) for c in (0, 1)]
        bp = ax.boxplot([np.log1p(v) for v in vals], tick_labels=[CLASS_NAMES[0], CLASS_NAMES[1]], showfliers=False,
                        patch_artist=True, widths=0.55)
        for patch, c in zip(bp["boxes"], (0, 1)):
            patch.set_facecolor(CLASS_COLORS[c])
            patch.set_alpha(0.6)
        ax.set_title(FEATURE_LABELS_VI[col].capitalize() + f"\n({col})", fontsize=10)
        ax.set_ylabel("log(1 + giá trị)")
        stats[col] = {CLASS_NAMES[c]: float(tr.loc[tr[C.TARGET] == c, col].median()) for c in (0, 1)}
    fig.suptitle("Phân bố các đặc trưng hành vi theo lớp (tập huấn luyện, hộp = tứ phân vị, không vẽ điểm ngoại lai)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    savefig(fig, "fig_3_6_engineered_features")
    return {"median_by_class": stats}


def fig_correlation(data: pd.DataFrame) -> dict:
    tr = data[data["split"] == "train"]
    cols = NUMERIC_FEATURES + [C.TARGET]
    corr = tr[cols].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, cmap="RdBu_r", vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7},
                square=True, cbar_kws={"shrink": 0.7, "label": "Hệ số tương quan Pearson"}, ax=ax)
    ax.set_title("Ma trận tương quan giữa các đặc trưng định lượng và nhãn is_fraud (tập huấn luyện)")
    ax.tick_params(axis="x", rotation=60)
    fig.tight_layout()
    savefig(fig, "fig_3_7_correlation")
    pairs = corr.where(~np.tril(np.ones_like(corr, dtype=bool))).stack()
    pairs = pairs[[a != C.TARGET and b != C.TARGET for a, b in pairs.index]]
    top_pairs = pairs.abs().sort_values(ascending=False).head(6)
    with_target = corr[C.TARGET].drop(C.TARGET).sort_values(key=np.abs, ascending=False)
    return {"corr_with_target": {k: float(v) for k, v in with_target.items()},
            "top_feature_pairs": [{"a": a, "b": b, "r": float(pairs[(a, b)])} for a, b in top_pairs.index]}


def outlier_analysis(data: pd.DataFrame) -> dict:
    tr = data[data["split"] == "train"]
    rows = []
    for col in ["amt", "amt_ratio_card_mean", "amt_sum_24h", "n_tx_24h", "dist_home_merch_km", "speed_kmh"]:
        q1, q3 = tr[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        hi = q3 + 1.5 * iqr
        lo = q1 - 1.5 * iqr
        out = (tr[col] > hi) | (tr[col] < lo)
        rows.append({"feature": col, "upper_fence": float(hi), "n_outliers": int(out.sum()), "pct_outliers": float(out.mean()),
                     "fraud_rate_outliers": float(tr.loc[out, C.TARGET].mean()) if out.any() else 0.0,
                     "fraud_rate_inliers": float(tr.loc[~out, C.TARGET].mean()),
                     "share_of_fraud_in_outliers": float(out[tr[C.TARGET] == 1].mean())})
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
    x = np.arange(len(df))
    axes[0].bar(x - 0.2, df["fraud_rate_inliers"], 0.4, color="#b8c4d6", label="Giao dịch thường")
    axes[0].bar(x + 0.2, df["fraud_rate_outliers"], 0.4, color=CLASS_COLORS[1], label="Ngoại lai (IQR)")
    axes[0].set_xticks(x, df["feature"], rotation=30, ha="right")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].set_title("(a) Tỷ lệ gian lận: ngoại lai vs. giao dịch thường")
    axes[0].legend()
    axes[1].bar(x, df["share_of_fraud_in_outliers"], color=CLASS_COLORS[1], alpha=0.85)
    axes[1].set_xticks(x, df["feature"], rotation=30, ha="right")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1].set_title("(b) Tỷ lệ giao dịch gian lận nằm trong vùng ngoại lai")
    for i, v in enumerate(df["share_of_fraud_in_outliers"]):
        axes[1].text(i, v, f"{v:.0%}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    savefig(fig, "fig_3_8_outliers")
    df.to_csv(RES_OUTLIERS, index=False, encoding="utf-8-sig")
    return {"outliers": rows}


def fig_scaling(data: pd.DataFrame) -> dict:
    tr = data[data["split"] == "train"].sample(300_000, random_state=C.SEED)
    raw = tr["amt"].to_numpy().reshape(-1, 1)
    std_raw = StandardScaler().fit_transform(raw).ravel()
    mm_raw = MinMaxScaler().fit_transform(raw).ravel()
    std_log = StandardScaler().fit_transform(np.log1p(raw)).ravel()
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
    for ax, vals, title in zip(axes, [raw.ravel(), mm_raw, std_raw, std_log],
                               ["(a) Gốc (USD)", "(b) MinMaxScaler", "(c) StandardScaler", "(d) log1p + StandardScaler"]):
        ax.hist(vals, bins=80, color="#5b8db8", alpha=0.85)
        ax.set_title(title)
        ax.set_yscale("log")
        ax.set_xlabel("Giá trị amt sau biến đổi")
    axes[0].set_ylabel("Số giao dịch (thang log)")
    fig.suptitle("Ảnh hưởng của các phép chuẩn hóa lên phân bố số tiền giao dịch", fontweight="bold", fontsize=11)
    fig.tight_layout()
    savefig(fig, "fig_3_9_scaling")
    from scipy.stats import skew
    return {"skew_raw": float(skew(raw.ravel())), "skew_log_std": float(skew(std_log)),
            "minmax_p99": float(np.quantile(mm_raw, 0.99))}


def dataset_facts(data: pd.DataFrame) -> dict:
    g = data.groupby("cc_num").size()
    fraud_cards = data.loc[data[C.TARGET] == 1, "cc_num"].nunique()
    test_cards = set(data.loc[data["split"] == "test", "cc_num"])
    seen = set(data.loc[data["split"] != "test", "cc_num"])
    fraud = data[data[C.TARGET] == 1]
    return {"merchant_prefix_fraud_share": float(data["merchant"].str.startswith("fraud_").mean()),
            "tx_per_card_min": int(g.min()), "tx_per_card_median": float(g.median()), "tx_per_card_max": int(g.max()),
            "cards_with_fraud": int(fraud_cards), "n_cards": int(data["cc_num"].nunique()),
            "test_cards_unseen": int(len(test_cards - seen)),
            "first_tx_rows": int((data["card_tx_count"] == 0).sum()),
            "fraud_per_card_median": float(fraud.groupby("cc_num").size().median()),
            "fraud_amt_max": float(fraud["amt"].max())}


RES_OUTLIERS = None  # gán trong run()


def run() -> dict:
    global RES_OUTLIERS
    from .common import RES_DIR
    RES_OUTLIERS = RES_DIR / "outliers_iqr.csv"
    setup_style()
    log("EDA: phân tích dữ liệu và vẽ biểu đồ Chương 3")
    data, _ = load_dataset()
    out = {}
    for fn in (fig_class_distribution, fig_monthly, fig_amount, fig_hour, fig_category, fig_engineered,
               fig_correlation, outlier_analysis, fig_scaling, dataset_facts):
        out[fn.__name__] = fn(data)
    save_json(out, "eda_summary.json")
    return out


if __name__ == "__main__":
    run()
