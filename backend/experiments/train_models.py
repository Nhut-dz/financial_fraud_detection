"""Huấn luyện mọi biến thể (mô hình × kỹ thuật xử lý mất cân bằng), lưu điểm dự đoán trên val/test.

Biến thể:
  rf_none, rf_cw, rf_smote     Random Forest: không xử lý / class weights / SMOTE-NC
  xgb_none, xgb_cw, xgb_smote  XGBoost:       không xử lý / class weights (scale_pos_weight) / SMOTE-NC
  ae                           Autoencoder:   học trên giao dịch hợp lệ (không cần tái lấy mẫu)
Biến thể đại diện cho mỗi mô hình được chọn theo PR-AUC trên tập xác thực (không nhìn tập kiểm thử).
"""
from __future__ import annotations

import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score

from ffd import config as C
from ffd.models import anomaly_columns

from .common import (CACHE_DIR, CLASS_COLORS, MODEL_NAMES, RES_DIR, load_dataset, log, save_json, savefig,
                     setup_style)
from .models import (AE_BOTTLENECK, AE_HIDDEN, AE_PARAMS, RF_PARAMS, SMOTE_K, SMOTE_RATIO, AutoencoderDetector,
                     apply_smote, train_rf, train_xgb_class_weights, train_xgb_custom)

VARIANT_INFO = {
    "rf_none": ("rf", "Không xử lý"), "rf_cw": ("rf", "Class weights"), "rf_smote": ("rf", "SMOTE-NC"),
    "xgb_none": ("xgb", "Không xử lý"), "xgb_cw": ("xgb", "Class weights"), "xgb_smote": ("xgb", "SMOTE-NC"),
    "ae": ("ae", "Học trên lớp hợp lệ"),
}
SCORES_PATH = CACHE_DIR / "scores.parquet"


def fig_smote(info: dict, viz: dict) -> None:
    rng = np.random.default_rng(C.SEED)
    z, y, zs = viz["z_orig"], viz["y_orig"], viz["z_synth"]
    pca = PCA(n_components=2, random_state=C.SEED).fit(z[rng.choice(len(z), min(200_000, len(z)), replace=False)])
    legit = z[rng.choice(np.flatnonzero(y == 0), min(6000, int((y == 0).sum())), replace=False)]
    fraud = z[y == 1]
    synth = zs[rng.choice(len(zs), min(6000, len(zs)), replace=False)]
    P = {k: pca.transform(v) for k, v in {"legit": legit, "fraud": fraud, "synth": synth}.items()}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1, 1.2, 1.2]})
    ax = axes[0]
    labels = ["Trước SMOTE", "Sau SMOTE"]
    legit_n = [info["before"]["legit"], info["after"]["legit"]]
    fraud_n = [info["before"]["fraud"], info["after"]["fraud"]]
    x = np.arange(2)
    ax.bar(x - 0.2, legit_n, 0.4, color=CLASS_COLORS[0], label="Hợp lệ")
    ax.bar(x + 0.2, fraud_n, 0.4, color=CLASS_COLORS[1], label="Gian lận")
    for i in range(2):
        ax.text(i + 0.2, fraud_n[i], f"{fraud_n[i]:,}\n({fraud_n[i] / (legit_n[i] + fraud_n[i]):.2%})", ha="center",
                va="bottom", fontsize=9)
        ax.text(i - 0.2, legit_n[i], f"{legit_n[i]:,}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, labels)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:.1f}M"))
    ax.set_ylim(0, max(legit_n) * 1.18)
    ax.set_title("(a) Số mẫu tập huấn luyện")
    ax.legend(loc="center")
    lim = np.percentile(np.vstack(list(P.values())), [0.5, 99.5], axis=0)
    for ax, with_synth, title in [(axes[1], False, "(b) Trước SMOTE (chiếu PCA 2 chiều)"),
                                  (axes[2], True, "(c) Sau SMOTE: thêm mẫu gian lận tổng hợp")]:
        ax.scatter(*P["legit"].T, s=4, alpha=0.25, color=CLASS_COLORS[0], label="Hợp lệ (mẫu 6.000)")
        ax.scatter(*P["fraud"].T, s=5, alpha=0.5, color=CLASS_COLORS[1], label=f"Gian lận gốc ({len(fraud):,})")
        if with_synth:
            ax.scatter(*P["synth"].T, s=5, alpha=0.55, color="#f4a261", label="Gian lận tổng hợp (mẫu 6.000)")
        ax.set_xlim(lim[0, 0], lim[1, 0])
        ax.set_ylim(lim[0, 1], lim[1, 1])
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} phương sai)")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%} phương sai)")
        ax.set_title(title)
        ax.legend(loc="upper right", markerscale=3, fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig_3_10_smote")


def _timed(fn, *a, **k):
    t0 = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - t0


def run() -> None:
    setup_style()
    data, info = load_dataset()
    feature_cols, categories = info["feature_cols"], info["categories"]
    train_df = data[data["split"] == "train"].reset_index(drop=True)
    val_df = data[data["split"] == "val"].reset_index(drop=True)
    test_df = data[data["split"] == "test"].reset_index(drop=True)
    Xtr, ytr = train_df[feature_cols], train_df[C.TARGET].to_numpy()
    Xva, yva = val_df[feature_cols], val_df[C.TARGET].to_numpy()
    Xte, yte = test_df[feature_cols], test_df[C.TARGET].to_numpy()
    log(f"Huấn luyện: {len(Xtr):,} dòng ({ytr.sum():,} gian lận) | xác thực: {len(Xva):,} ({yva.sum():,}) | "
        f"kiểm thử: {len(Xte):,} ({yte.sum():,}) | {len(feature_cols)} đặc trưng")

    log("Áp dụng SMOTE-NC trên tập huấn luyện")
    X_sm, y_sm, smote_info, viz = apply_smote(train_df, feature_cols, categories)
    fig_smote(smote_info, viz)
    del viz

    scores_val = {"y": yva}
    scores_test = {"y": yte, "trans_num": test_df["trans_num"].to_numpy()}
    timing, extra = {}, {}

    def record(key, model_or_fn, train_seconds, predict):
        (sv, tv) = _timed(predict, Xva if key != "ae" else val_df)
        (st, tt) = _timed(predict, Xte if key != "ae" else test_df)
        scores_val[key], scores_test[key] = sv, st
        timing[key] = {"train_s": train_seconds, "predict_val_s": tv, "predict_test_s": tt,
                       "predict_ms_per_1k": tt / len(Xte) * 1000 * 1000}
        log(f"  {key}: train {train_seconds:.0f}s | predict test {tt:.1f}s | val PR-AUC "
            f"{average_precision_score(yva, sv):.4f} ROC-AUC {roc_auc_score(yva, sv):.4f}")

    models = {}
    # ------------------------------------------------ Random Forest
    log(f"Random Forest {RF_PARAMS}")
    for key, X_, y_, cw, extra_t in [("rf_none", Xtr, ytr, None, 0.0),
                                     ("rf_cw", Xtr, ytr, "balanced_subsample", 0.0),
                                     ("rf_smote", X_sm, y_sm, None, smote_info["seconds"])]:
        log(f" {key}")
        m, t = _timed(train_rf, X_, y_, class_weight=cw)
        models[key] = m
        record(key, m, t + extra_t, lambda X, m=m: m.predict_proba(X)[:, 1])

    # ------------------------------------------------ XGBoost
    spw = float((ytr == 0).sum() / (ytr == 1).sum())
    log(f"XGBoost {C.XGB_PARAMS}, scale_pos_weight (class weights) = {spw:.1f}")
    for key, fn in [("xgb_none", lambda: train_xgb_custom(Xtr, ytr, Xva, yva, 1.0)),
                    ("xgb_cw", lambda: train_xgb_class_weights(Xtr, ytr, Xva, yva)),
                    ("xgb_smote", lambda: train_xgb_custom(X_sm, y_sm, Xva, yva, 1.0))]:
        log(f" {key}")
        m, t = _timed(fn)
        if key == "xgb_smote":
            t += smote_info["seconds"]
        models[key] = m
        extra[key] = {"best_iteration": int(m.best_iteration), "n_trees": int(m.best_iteration + 1)}
        record(key, m, t, lambda X, m=m: m.predict_proba(X)[:, 1])

    # ------------------------------------------------ Autoencoder
    a_cols = anomaly_columns(feature_cols)
    log(f"Autoencoder {AE_PARAMS}")
    ae, t = _timed(lambda: AutoencoderDetector(a_cols).fit(train_df, val_df))
    models["ae"] = ae
    extra["ae"] = {"best_epoch": ae.best_epoch, "epochs_run": len(ae.history), "n_params": ae.n_params,
                   "n_inputs": len(a_cols), "train_rows_legit": int((ytr == 0).sum())}
    pd.DataFrame(ae.history).to_csv(RES_DIR / "autoencoder_history.csv", index=False)
    record("ae", ae, t, ae.score)

    # ------------------------------------------------ chọn biến thể đại diện theo PR-AUC trên tập xác thực
    variants = []
    for key, (fam, tech) in VARIANT_INFO.items():
        variants.append({"variant": key, "model": MODEL_NAMES[fam], "family": fam, "imbalance": tech,
                         "val_pr_auc": float(average_precision_score(yva, scores_val[key])),
                         "val_roc_auc": float(roc_auc_score(yva, scores_val[key])), **timing[key]})
    vdf = pd.DataFrame(variants)
    selected = {fam: vdf[vdf["family"] == fam].sort_values("val_pr_auc", ascending=False).iloc[0]["variant"]
                for fam in ("rf", "xgb", "ae")}
    log(f"Biến thể được chọn (PR-AUC xác thực cao nhất): {selected}")

    # Độ quan trọng đặc trưng của hai mô hình cây đã chọn
    fi = pd.DataFrame({"feature": feature_cols,
                       "rf": models[selected["rf"]].feature_importances_,
                       "xgb": models[selected["xgb"]].feature_importances_})
    fi.to_csv(RES_DIR / "feature_importance.csv", index=False)

    pd.DataFrame(scores_val).to_parquet(CACHE_DIR / "scores_val.parquet", index=False)
    pd.DataFrame(scores_test).to_parquet(SCORES_PATH, index=False)
    for fam, key in selected.items():
        joblib.dump(models[key] if fam != "ae" else {"prep": models[key].prep, "state": models[key].model.state_dict(),
                                                     "cols": a_cols}, CACHE_DIR / f"model_{key}.joblib", compress=3)
    save_json({
        "variants": variants, "selected": selected, "timing": timing, "extra": extra,
        "smote": smote_info,
        "config": {"rf": RF_PARAMS, "xgb": C.XGB_PARAMS, "xgb_scale_pos_weight": spw,
                   "smote": {"ratio": SMOTE_RATIO, "k_neighbors": SMOTE_K},
                   "ae": {**AE_PARAMS, "hidden": AE_HIDDEN, "bottleneck": AE_BOTTLENECK, "inputs": a_cols}},
        "n_features": len(feature_cols),
    }, "training_summary.json")
    log("Huấn luyện xong")


def regen_smote_figure() -> None:
    """Vẽ lại hình SMOTE (chạy lại SMOTE-NC với cùng random_state nên cho cùng kết quả)."""
    setup_style()
    data, info = load_dataset()
    train_df = data[data["split"] == "train"].reset_index(drop=True)
    _, _, smote_info, viz = apply_smote(train_df, info["feature_cols"], info["categories"])
    fig_smote(smote_info, viz)


if __name__ == "__main__":
    run()
