"""Đánh giá (Chương 5): chọn ngưỡng trên tập xác thực, đo trên CÙNG một tập kiểm thử, vẽ biểu đồ, xuất bảng.

Ngưỡng quyết định của mỗi mô hình = ngưỡng cho F1 cao nhất trên tập xác thực; tập kiểm thử chỉ dùng để báo cáo.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)

from ffd import config as C
from ffd.features import FEATURE_LABELS_VI, feature_label

from .common import (CACHE_DIR, CATEGORY_VI, CLASS_COLORS, CLASS_NAMES, MODEL_COLORS, MODEL_NAMES, RES_DIR, load_dataset,
                     load_json, log, save_json, savefig, setup_style)
from .train_models import SCORES_PATH, VARIANT_INFO

FAMS = ("rf", "xgb", "ae")
BUDGETS = (0.005, 0.01, 0.02, 0.05)
N_BOOT = 200


def best_f1_threshold(y, s) -> float:
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(t[int(np.argmax(f1[:-1]))])


def point_metrics(y, s, thr) -> dict:
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(thr), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "accuracy": float(accuracy_score(y, pred)), "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred)), "f1": float(f1_score(y, pred)),
            "specificity": float(tn / (tn + fp)), "fpr": float(fp / (fp + tn)),
            "mcc": float(matthews_corrcoef(y, pred)), "alerts": int(pred.sum()), "alert_rate": float(pred.mean()),
            "roc_auc": float(roc_auc_score(y, s)), "pr_auc": float(average_precision_score(y, s))}


def at_budget(y, s, budget) -> dict:
    k = max(1, int(round(budget * len(s))))
    top = np.argsort(-s, kind="stable")[:k]
    tp = int(y[top].sum())
    p, r = tp / k, tp / y.sum()
    return {"budget": budget, "alerts": k, "tp": tp, "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-12)}


def bootstrap_ci(y, s, thr, n=N_BOOT, seed=C.SEED) -> dict:
    rng = np.random.default_rng(seed)
    pred = s >= thr
    res = {k: [] for k in ("precision", "recall", "f1", "roc_auc", "pr_auc")}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        yy, pp, ss = y[idx], pred[idx], s[idx]
        tp = np.sum(yy & pp)
        p = tp / max(pp.sum(), 1)
        r = tp / max(yy.sum(), 1)
        res["precision"].append(p)
        res["recall"].append(r)
        res["f1"].append(2 * p * r / max(p + r, 1e-12))
        res["roc_auc"].append(roc_auc_score(yy, ss))
        res["pr_auc"].append(average_precision_score(yy, ss))
    return {k: {"lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))} for k, v in res.items()}


# ------------------------------------------------------------------ hình
def fig_confusion(metrics: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, fam in zip(axes, FAMS):
        m = metrics[fam]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        row = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(row, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n({row[i, j]:.2%})", ha="center", va="center", fontsize=11,
                        color="white" if row[i, j] > 0.5 else "black", fontweight="bold")
        ax.set_xticks([0, 1], ["Dự đoán: Hợp lệ", "Dự đoán: Gian lận"])
        ax.set_yticks([0, 1], ["Thực tế: Hợp lệ", "Thực tế: Gian lận"], rotation=90, va="center")
        ax.grid(False)
        ax.set_title(f"{MODEL_NAMES[fam]} (ngưỡng {m['threshold']:.4g})")
    fig.suptitle("Ma trận nhầm lẫn trên tập kiểm thử (555.719 giao dịch; % theo từng hàng thực tế)", fontweight="bold")
    fig.tight_layout()
    savefig(fig, "fig_5_1_confusion_matrices")


def fig_roc(y, S, metrics) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for fam in FAMS:
        fpr, tpr, _ = roc_curve(y, S[fam])
        for ax in axes:
            ax.plot(fpr, tpr, color=MODEL_COLORS[fam], lw=2, label=f"{MODEL_NAMES[fam]} (AUC = {metrics[fam]['roc_auc']:.4f})")
        axes[1].scatter(metrics[fam]["fpr"], metrics[fam]["recall"], color=MODEL_COLORS[fam], s=50, zorder=5,
                        edgecolor="k")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Ngẫu nhiên (AUC = 0,5)")
    axes[0].set_title("(a) Đường cong ROC")
    axes[1].set_xscale("log")
    axes[1].set_xlim(1e-5, 1)
    axes[1].set_title("(b) Phóng to vùng FPR thấp (trục x thang log; chấm = ngưỡng đã chọn)")
    for ax in axes:
        ax.set_xlabel("Tỷ lệ dương tính giả (FPR)")
        ax.set_ylabel("Tỷ lệ dương tính thật (TPR = Recall)")
        ax.legend(loc="lower right")
    fig.tight_layout()
    savefig(fig, "fig_5_2_roc_curves")


def fig_pr(y, S, metrics) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for fam in FAMS:
        p, r, _ = precision_recall_curve(y, S[fam])
        ax.plot(r, p, color=MODEL_COLORS[fam], lw=2, label=f"{MODEL_NAMES[fam]} (PR-AUC = {metrics[fam]['pr_auc']:.4f})")
        ax.scatter(metrics[fam]["recall"], metrics[fam]["precision"], color=MODEL_COLORS[fam], s=60, edgecolor="k", zorder=5)
    base = y.mean()
    ax.axhline(base, color="k", ls="--", lw=1, label=f"Ngẫu nhiên (= tỷ lệ gian lận {base:.2%})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.02)
    ax.set_title("Đường cong Precision–Recall trên tập kiểm thử (chấm = ngưỡng đã chọn)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    savefig(fig, "fig_5_3_pr_curves")


def fig_ae_history(summary) -> None:
    h = pd.read_csv(RES_DIR / "autoencoder_history.csv")
    best = summary["extra"][summary["selected"]["ae"]]["best_epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(h["epoch"], h["train_loss"], marker="o", ms=3, label="Huấn luyện (hợp lệ)", color=MODEL_COLORS["ae"])
    axes[0].plot(h["epoch"], h["val_loss"], marker="s", ms=3, label="Xác thực (hợp lệ)", color="#e9c46a")
    axes[0].axvline(best, color="k", ls="--", lw=1, label=f"Epoch tốt nhất = {best}")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Sai số tái tạo MSE")
    axes[0].set_title("(a) Hàm mất mát qua các epoch")
    axes[0].legend()
    axes[1].plot(h["epoch"], h["val_pr_auc"], marker="o", ms=3, color=CLASS_COLORS[1])
    axes[1].axvline(best, color="k", ls="--", lw=1)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("PR-AUC")
    axes[1].set_title("(b) PR-AUC trên tập xác thực (chỉ theo dõi, không dùng để dừng)")
    fig.tight_layout()
    savefig(fig, "fig_5_4_autoencoder_training")


def fig_ae_errors(y, s, thr) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    bins = np.logspace(np.log10(max(s.min(), 1e-4)), np.log10(s.max()), 80)
    for c in (0, 1):
        ax.hist(s[y == c], bins=bins, density=True, alpha=0.55, color=CLASS_COLORS[c], label=CLASS_NAMES[c])
    ax.axvline(thr, color="k", ls="--", lw=1.5, label=f"Ngưỡng = {thr:.3g}")
    ax.set_xscale("log")
    ax.set_xlabel("Sai số tái tạo (MSE, thang log)")
    ax.set_ylabel("Mật độ")
    ax.set_title("Phân bố sai số tái tạo của Autoencoder trên tập kiểm thử")
    ax.legend()
    fig.tight_layout()
    savefig(fig, "fig_5_5_autoencoder_errors")


def fig_metric_bars(metrics) -> None:
    keys = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-Score"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    x = np.arange(len(keys))
    w = 0.26
    for i, fam in enumerate(FAMS):
        vals = [metrics[fam][k] for k, _ in keys]
        bars = ax.bar(x + (i - 1) * w, vals, w, color=MODEL_COLORS[fam], label=MODEL_NAMES[fam])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8, rotation=90)
    ax.set_xticks(x, [k[1] for k in keys])
    ax.set_ylim(0, 1.15)
    ax.set_title("So sánh các chỉ số đánh giá trên tập kiểm thử")
    ax.legend(loc="upper left", ncols=3)
    fig.tight_layout()
    savefig(fig, "fig_5_6_metrics_comparison")


def fig_threshold_tradeoff(yv, Sv, thresholds) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, fam in zip(axes, FAMS):
        p, r, t = precision_recall_curve(yv, Sv[fam])
        f1 = 2 * p * r / np.maximum(p + r, 1e-12)
        ax.plot(t, p[:-1], label="Precision", color="#2a9d8f")
        ax.plot(t, r[:-1], label="Recall", color="#e76f51")
        ax.plot(t, f1[:-1], label="F1", color="#264653", lw=2)
        ax.axvline(thresholds[fam], color="k", ls="--", lw=1, label=f"Ngưỡng chọn = {thresholds[fam]:.3g}")
        if fam == "ae":
            ax.set_xscale("log")
            ax.set_xlabel("Ngưỡng sai số tái tạo (thang log)")
        else:
            ax.set_xlabel("Ngưỡng xác suất gian lận")
        ax.set_ylim(0, 1.02)
        ax.set_title(MODEL_NAMES[fam])
        ax.legend(loc="lower left" if fam != "ae" else "upper right", fontsize=8)
    fig.suptitle("Đánh đổi Precision–Recall theo ngưỡng quyết định (tập xác thực, nơi chọn ngưỡng)", fontweight="bold")
    fig.tight_layout()
    savefig(fig, "fig_5_7_threshold_tradeoff")


def fig_alert_rate(y, S) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    rates = np.logspace(-3.3, -1, 60)
    for fam in FAMS:
        order = np.argsort(-S[fam], kind="stable")
        cum = np.cumsum(y[order])
        ks = np.maximum(1, np.round(rates * len(y)).astype(int))
        axes[0].plot(rates, cum[ks - 1] / y.sum(), color=MODEL_COLORS[fam], lw=2, label=MODEL_NAMES[fam])
        axes[1].plot(rates, cum[ks - 1] / ks, color=MODEL_COLORS[fam], lw=2, label=MODEL_NAMES[fam])
    for ax, title in zip(axes, ["(a) Recall theo tỷ lệ giao dịch bị cảnh báo", "(b) Precision theo tỷ lệ giao dịch bị cảnh báo"]):
        ax.set_xscale("log")
        ax.axvline(0.005, color="k", ls="--", lw=1, label="Ngân sách 0,5% của hệ thống")
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Tỷ lệ giao dịch bị cảnh báo (top-k theo điểm)")
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig_5_8_alert_budget")


def fig_feature_importance(selected) -> None:
    fi = pd.read_csv(RES_DIR / "feature_importance.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, fam in zip(axes, ("rf", "xgb")):
        top = fi.sort_values(fam, ascending=False).head(12).iloc[::-1]
        ax.barh([f"{feature_label(f)}" for f in top["feature"]], top[fam], color=MODEL_COLORS[fam])
        ax.set_title(f"{MODEL_NAMES[fam]} ({selected[fam]})")
        ax.set_xlabel("Độ quan trọng (chuẩn hóa tổng = 1)")
    fig.suptitle("12 đặc trưng quan trọng nhất của hai mô hình cây", fontweight="bold")
    fig.tight_layout()
    savefig(fig, "fig_5_9_feature_importance")


def fig_ablation(vtab: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col, title in [(axes[0], "val_pr_auc", "(a) PR-AUC"), (axes[1], "val_f1", "(b) F1 tại ngưỡng tốt nhất")]:
        labels = [f"{r.model}\n{r.imbalance}" for r in vtab.itertuples()]
        colors = [MODEL_COLORS[f] for f in vtab["family"]]
        bars = ax.bar(range(len(vtab)), vtab[col], color=colors)
        for b, v in zip(bars, vtab[col]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
        ax.set_xticks(range(len(vtab)), labels, fontsize=7.5)
        ax.set_ylim(0, 1.08)
        ax.set_title(title)
    fig.suptitle("So sánh kỹ thuật xử lý mất cân bằng trên tập xác thực", fontweight="bold")
    fig.tight_layout()
    savefig(fig, "fig_5_10_imbalance_ablation")


# ------------------------------------------------------------------ minh họa dự đoán
def demo_predictions(test_feats: pd.DataFrame, S, y, thresholds, best: str) -> pd.DataFrame:
    rng = np.random.default_rng(C.SEED)
    pred = {f: S[f] >= thresholds[f] for f in FAMS}
    all3 = pred["rf"] & pred["xgb"] & pred["ae"]
    none3 = ~pred["rf"] & ~pred["xgb"] & ~pred["ae"]
    groups = [
        ("Gian lận – cả ba mô hình phát hiện", (y == 1) & all3, 2),
        ("Gian lận – mô hình cây phát hiện, Autoencoder bỏ sót", (y == 1) & pred["rf"] & pred["xgb"] & ~pred["ae"], 2),
        ("Gian lận – cả ba mô hình bỏ sót", (y == 1) & none3, 1),
        (f"Hợp lệ – {MODEL_NAMES[best]} cảnh báo nhầm", (y == 0) & pred[best], 1),
        ("Hợp lệ – cả ba mô hình đúng", (y == 0) & none3, 2),
    ]
    rows = []
    for name, mask, k in groups:
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            continue
        for i in rng.choice(idx, min(k, len(idx)), replace=False):
            r = test_feats.iloc[i]
            row = {"Nhóm": name, "Mã GD": str(r["trans_num"])[:8], "Thời điểm": str(r["trans_time"])[:16],
                   "Loại dịch vụ": CATEGORY_VI.get(r["category"], r["category"]), "Số tiền (USD)": float(r["amt"]),
                   "Số tiền / TB thẻ": float(r["amt_ratio_card_mean"]), "Số GD 24h trước": int(r["n_tx_24h"]),
                   "Nhãn thật": CLASS_NAMES[int(y[i])]}
            for f in FAMS:
                row[f"Điểm {MODEL_NAMES[f]}"] = float(S[f][i])
                row[f"Dự đoán {MODEL_NAMES[f]}"] = "Gian lận" if pred[f][i] else "Hợp lệ"
            rows.append(row)
    return pd.DataFrame(rows)


def run() -> dict:
    setup_style()
    log("Đánh giá các mô hình")
    summary = load_json("training_summary.json")
    sel = summary["selected"]
    sv = pd.read_parquet(CACHE_DIR / "scores_val.parquet")
    st = pd.read_parquet(SCORES_PATH)
    yv, yt = sv["y"].to_numpy(), st["y"].to_numpy()

    # 1) Bảng so sánh biến thể trên tập xác thực
    vrows = []
    for key, (fam, tech) in VARIANT_INFO.items():
        thr = best_f1_threshold(yv, sv[key].to_numpy())
        m = point_metrics(yv, sv[key].to_numpy(), thr)
        vrows.append({"variant": key, "family": fam, "model": MODEL_NAMES[fam], "imbalance": tech,
                      "val_pr_auc": m["pr_auc"], "val_roc_auc": m["roc_auc"], "val_threshold": thr,
                      "val_precision": m["precision"], "val_recall": m["recall"], "val_f1": m["f1"],
                      "train_s": summary["timing"][key]["train_s"], "selected": key in sel.values()})
    vtab = pd.DataFrame(vrows)
    vtab.to_csv(RES_DIR / "metrics_validation_variants.csv", index=False, encoding="utf-8-sig")
    fig_ablation(vtab)

    # Ảnh hưởng của ngưỡng: mỗi biến thể mô hình cây, ngưỡng 0,5 vs ngưỡng F1 tối ưu (chọn trên val), đo trên test
    thr_rows = []
    for row in vrows:
        if row["family"] == "ae":
            continue
        s_test = st[row["variant"]].to_numpy()
        for name, th in (("0,5 (mặc định)", 0.5), ("tối ưu trên val", row["val_threshold"])):
            m = point_metrics(yt, s_test, th)
            thr_rows.append({"variant": row["variant"], "model": row["model"], "imbalance": row["imbalance"],
                             "threshold_kind": name, "threshold": th, "precision": m["precision"],
                             "recall": m["recall"], "f1": m["f1"], "fp": m["fp"], "fn": m["fn"]})
    pd.DataFrame(thr_rows).to_csv(RES_DIR / "threshold_effect_test.csv", index=False, encoding="utf-8-sig")

    # 2) Ba mô hình đại diện trên tập kiểm thử
    Sv = {f: sv[sel[f]].to_numpy() for f in FAMS}
    S = {f: st[sel[f]].to_numpy() for f in FAMS}
    thresholds = {f: best_f1_threshold(yv, Sv[f]) for f in FAMS}
    metrics, ci, budgets, default05 = {}, {}, [], {}
    for f in FAMS:
        metrics[f] = {**point_metrics(yt, S[f], thresholds[f]), "variant": sel[f],
                      "train_s": summary["timing"][sel[f]]["train_s"],
                      "predict_ms_per_1k": summary["timing"][sel[f]]["predict_ms_per_1k"]}
        if f != "ae":
            default05[f] = point_metrics(yt, S[f], 0.5)
        for b in BUDGETS:
            budgets.append({"model": MODEL_NAMES[f], "family": f, **at_budget(yt, S[f], b)})
        log(f"  {MODEL_NAMES[f]:13s} [{sel[f]}] ngưỡng {thresholds[f]:.4g}: P {metrics[f]['precision']:.4f} "
            f"R {metrics[f]['recall']:.4f} F1 {metrics[f]['f1']:.4f} ROC-AUC {metrics[f]['roc_auc']:.4f} "
            f"PR-AUC {metrics[f]['pr_auc']:.4f} | TP {metrics[f]['tp']} FP {metrics[f]['fp']} FN {metrics[f]['fn']}")
    log(f"  Bootstrap {N_BOOT} lần cho khoảng tin cậy 95%")
    for f in FAMS:
        ci[f] = bootstrap_ci(yt.astype(bool), S[f], thresholds[f])

    rank_f1 = sorted(FAMS, key=lambda f: -metrics[f]["f1"])
    rank_pr = sorted(FAMS, key=lambda f: -metrics[f]["pr_auc"])
    best, worst = rank_f1[0], rank_f1[-1]
    log(f"  Tốt nhất theo F1: {MODEL_NAMES[best]} | thấp nhất: {MODEL_NAMES[worst]}")

    ttab = pd.DataFrame([{"Mô hình": MODEL_NAMES[f], "Biến thể": sel[f], **metrics[f],
                          **{f"{k}_ci_lo": v["lo"] for k, v in ci[f].items()},
                          **{f"{k}_ci_hi": v["hi"] for k, v in ci[f].items()}} for f in FAMS])
    ttab.to_csv(RES_DIR / "metrics_test.csv", index=False, encoding="utf-8-sig")
    btab = pd.DataFrame(budgets)
    btab.to_csv(RES_DIR / "metrics_test_alert_budgets.csv", index=False, encoding="utf-8-sig")

    # 3) Hình
    fig_confusion(metrics)
    fig_roc(yt, S, metrics)
    fig_pr(yt, S, metrics)
    fig_ae_history(summary)
    fig_ae_errors(yt, S["ae"], thresholds["ae"])
    fig_metric_bars(metrics)
    fig_threshold_tradeoff(yv, Sv, thresholds)
    fig_alert_rate(yt, S)
    fig_feature_importance(sel)

    # 4) Minh họa dự đoán trên giao dịch cụ thể
    data, _ = load_dataset()
    test_feats = data[data["split"] == "test"].reset_index(drop=True)
    assert (test_feats["trans_num"].to_numpy() == st["trans_num"].to_numpy()).all()
    demo = demo_predictions(test_feats, S, yt, thresholds, best)
    demo.to_csv(RES_DIR / "demo_predictions.csv", index=False, encoding="utf-8-sig")

    # Phân tích lỗi: đặc điểm gian lận bị bỏ sót vs được phát hiện (theo mô hình tốt nhất)
    pb = S[best] >= thresholds[best]
    fraud = test_feats[yt == 1]
    caught, missed = fraud[pb[yt == 1]], fraud[~pb[yt == 1]]
    error_analysis = {
        "model": best,
        "caught": int(len(caught)), "missed": int(len(missed)),
        "median_amt": {"caught": float(caught["amt"].median()), "missed": float(missed["amt"].median())},
        "median_amt_ratio": {"caught": float(caught["amt_ratio_card_mean"].median()),
                             "missed": float(missed["amt_ratio_card_mean"].median())},
        "night_share": {"caught": float(caught["is_night"].mean()), "missed": float(missed["is_night"].mean())},
        "top_categories_missed": {CATEGORY_VI.get(k, k): int(v) for k, v in missed["category"].value_counts().head(4).items()},
        "missed_amt_lt_50": float((missed["amt"] < 50).mean()),
        "fp_count": int(metrics[best]["fp"]),
        "fp_median_amt": float(test_feats.loc[(yt == 0) & pb, "amt"].median()),
    }
    overlap = {"caught_by_all": int(((yt == 1) & (S["rf"] >= thresholds["rf"]) & (S["xgb"] >= thresholds["xgb"]) &
                                     (S["ae"] >= thresholds["ae"])).sum()),
               "caught_by_any": int(((yt == 1) & ((S["rf"] >= thresholds["rf"]) | (S["xgb"] >= thresholds["xgb"]) |
                                                  (S["ae"] >= thresholds["ae"]))).sum()),
               "caught_by_none": int(((yt == 1) & (S["rf"] < thresholds["rf"]) & (S["xgb"] < thresholds["xgb"]) &
                                      (S["ae"] < thresholds["ae"])).sum())}

    with pd.ExcelWriter(RES_DIR / "ket_qua_danh_gia.xlsx") as xw:
        ttab.to_excel(xw, sheet_name="Test - 3 mô hình", index=False)
        vtab.to_excel(xw, sheet_name="Validation - biến thể", index=False)
        btab.to_excel(xw, sheet_name="Test - ngân sách cảnh báo", index=False)
        pd.DataFrame([{"Mô hình": MODEL_NAMES[f], **v} for f, v in default05.items()]).to_excel(
            xw, sheet_name="Test - ngưỡng 0.5", index=False)
        demo.to_excel(xw, sheet_name="Minh họa dự đoán", index=False)
        pd.DataFrame(thr_rows).to_excel(xw, sheet_name="Test - ảnh hưởng ngưỡng", index=False)
        tpath = RES_DIR / "tuning_validation.csv"
        if tpath.exists():
            pd.read_csv(tpath).to_excel(xw, sheet_name="Validation - tối ưu", index=False)
        pd.read_csv(RES_DIR / "autoencoder_history.csv").to_excel(xw, sheet_name="Autoencoder history", index=False)
        pd.read_csv(RES_DIR / "feature_importance.csv").to_excel(xw, sheet_name="Feature importance", index=False)

    out = {"selected": sel, "thresholds": thresholds, "test": metrics, "ci95": ci, "default_threshold_05": default05,
           "budgets": budgets, "rank_f1": rank_f1, "rank_pr_auc": rank_pr, "best": best, "worst": worst,
           "error_analysis": error_analysis, "overlap": overlap,
           "test_size": int(len(yt)), "test_fraud": int(yt.sum()), "val_size": int(len(yv)), "val_fraud": int(yv.sum())}
    save_json(out, "evaluation_summary.json")
    log("Đánh giá xong")
    return out


if __name__ == "__main__":
    run()
