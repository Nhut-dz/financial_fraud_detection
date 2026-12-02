"""Tối ưu siêu tham số (lưới nhỏ) cho biến thể tốt nhất của mỗi mô hình, chọn theo PR-AUC trên tập xác thực.

Chạy sau train_models. Kết quả: cập nhật training_summary.json (selected, tuning, timing) và thêm cột điểm của
các cấu hình mới vào scores_val/scores.parquet. Tập kiểm thử KHÔNG tham gia lựa chọn.
"""
from __future__ import annotations

import time

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ffd import config as C
from ffd.models import anomaly_columns

from .common import CACHE_DIR, RES_DIR, load_dataset, load_json, log, save_json
from .models import (AE_BOTTLENECK, AE_HIDDEN, RF_PARAMS, AutoencoderDetector, apply_smote, train_xgb_custom)
from .train_models import SCORES_PATH

# Mỗi cấu hình chỉ thay đổi một vài tham số so với cấu hình gốc (mặc định nằm trong train_models)
RF_GRID = {"leaf1": {"min_samples_leaf": 1}, "leaf5": {"min_samples_leaf": 5}, "mf03": {"max_features": 0.3}}
XGB_GRID = {"d4": {"max_depth": 4}, "d8": {"max_depth": 8}, "lr01": {"learning_rate": 0.1}}
AE_GRID = {"b4": {"bottleneck": 4}, "b16": {"bottleneck": 16}, "h128": {"hidden": (128, 64)}}


def run() -> None:
    summ = load_json("training_summary.json")
    sel = dict(summ["selected"])
    data, info = load_dataset()
    feature_cols, categories = info["feature_cols"], info["categories"]
    train_df = data[data["split"] == "train"].reset_index(drop=True)
    val_df = data[data["split"] == "val"].reset_index(drop=True)
    test_df = data[data["split"] == "test"].reset_index(drop=True)
    Xtr, ytr = train_df[feature_cols], train_df[C.TARGET].to_numpy()
    Xva, yva = val_df[feature_cols], val_df[C.TARGET].to_numpy()
    Xte = test_df[feature_cols]
    sv = pd.read_parquet(CACHE_DIR / "scores_val.parquet")
    st = pd.read_parquet(SCORES_PATH)

    rows = []

    def add(fam, base, name, params, model, train_s, pv, pt):
        key = f"{base}__{name}"
        sv[key], st[key] = pv, pt
        pr, roc = average_precision_score(yva, pv), roc_auc_score(yva, pv)
        rows.append({"family": fam, "base": base, "config": name, "key": key, "params": str(params),
                     "val_pr_auc": float(pr), "val_roc_auc": float(roc), "train_s": train_s})
        summ["timing"][key] = {"train_s": train_s, "predict_ms_per_1k": None}
        log(f"  {key}: {params} | train {train_s:.0f}s | val PR-AUC {pr:.4f} ROC-AUC {roc:.4f}")
        return key

    # các cấu hình gốc
    for fam in ("rf", "xgb", "ae"):
        base = sel[fam]
        rows.append({"family": fam, "base": base, "config": "gốc", "key": base, "params": "mặc định",
                     "val_pr_auc": float(average_precision_score(yva, sv[base])),
                     "val_roc_auc": float(roc_auc_score(yva, sv[base])), "train_s": summ["timing"][base]["train_s"]})

    models = {}
    # ---------------------------------------------------------------- Random Forest
    base = sel["rf"]
    log(f"Tối ưu Random Forest trên biến thể {base}")
    if base == "rf_smote":
        X_, y_, sm_info, _ = apply_smote(train_df, feature_cols, categories)
        extra_t = sm_info["seconds"]
    else:
        X_, y_, extra_t = Xtr, ytr, 0.0
    from sklearn.ensemble import RandomForestClassifier
    cw = "balanced_subsample" if base == "rf_cw" else None
    for name, params in RF_GRID.items():
        t0 = time.perf_counter()
        m = RandomForestClassifier(class_weight=cw, **{**RF_PARAMS, **params}).fit(X_, y_)
        tt = time.perf_counter() - t0 + extra_t
        t1 = time.perf_counter()
        pt = m.predict_proba(Xte)[:, 1]
        key = add("rf", base, name, params, m, tt, m.predict_proba(Xva)[:, 1], pt)
        summ["timing"][key]["predict_ms_per_1k"] = (time.perf_counter() - t1) / len(Xte) * 1e6
        models[key] = m
    del X_, y_

    # ---------------------------------------------------------------- XGBoost
    base = sel["xgb"]
    log(f"Tối ưu XGBoost trên biến thể {base}")
    spw = summ["config"]["xgb_scale_pos_weight"] if base == "xgb_cw" else 1.0
    if base == "xgb_smote":
        X_, y_, sm_info, _ = apply_smote(train_df, feature_cols, categories)
        extra_t = sm_info["seconds"]
    else:
        X_, y_, extra_t = Xtr, ytr, 0.0
    from xgboost import XGBClassifier
    for name, params in XGB_GRID.items():
        t0 = time.perf_counter()
        m = XGBClassifier(scale_pos_weight=spw, random_state=C.SEED, **{**C.XGB_PARAMS, **params})
        m.fit(X_, y_, eval_set=[(Xva, yva)], verbose=False)
        tt = time.perf_counter() - t0 + extra_t
        t1 = time.perf_counter()
        pt = m.predict_proba(Xte)[:, 1]
        key = add("xgb", base, name, params, m, tt, m.predict_proba(Xva)[:, 1], pt)
        summ["timing"][key]["predict_ms_per_1k"] = (time.perf_counter() - t1) / len(Xte) * 1e6
        summ["extra"][key] = {"best_iteration": int(m.best_iteration), "n_trees": int(m.best_iteration + 1)}
        models[key] = m
    del X_, y_

    # ---------------------------------------------------------------- Autoencoder
    log("Tối ưu Autoencoder")
    a_cols = anomaly_columns(feature_cols)
    for name, params in AE_GRID.items():
        hidden = params.get("hidden", AE_HIDDEN)
        bottleneck = params.get("bottleneck", AE_BOTTLENECK)
        t0 = time.perf_counter()
        ae = AutoencoderDetector(a_cols, hidden, bottleneck).fit(train_df, val_df)
        tt = time.perf_counter() - t0
        t1 = time.perf_counter()
        pt = ae.score(test_df)
        key = add("ae", "ae", name, params, ae, tt, ae.score(val_df), pt)
        summ["timing"][key]["predict_ms_per_1k"] = (time.perf_counter() - t1) / len(Xte) * 1e6
        summ["extra"][key] = {"best_epoch": ae.best_epoch, "epochs_run": len(ae.history), "n_params": ae.n_params,
                              "n_inputs": len(a_cols), "train_rows_legit": int((ytr == 0).sum()),
                              "hidden": list(ae.hidden), "bottleneck": ae.bottleneck}
        pd.DataFrame(ae.history).to_csv(CACHE_DIR / f"ae_history_{key}.csv", index=False)
        models[key] = ae

    # ---------------------------------------------------------------- chọn cấu hình theo PR-AUC xác thực
    tab = pd.DataFrame(rows)
    tab.to_csv(RES_DIR / "tuning_validation.csv", index=False, encoding="utf-8-sig")
    final = {}
    for fam in ("rf", "xgb", "ae"):
        best = tab[tab["family"] == fam].sort_values("val_pr_auc", ascending=False).iloc[0]
        final[fam] = best["key"]
        log(f"  {fam}: chọn {best['key']} (PR-AUC xác thực {best['val_pr_auc']:.4f})")

    # cập nhật các thành phần phụ thuộc mô hình đã chọn
    if final["ae"] != "ae":
        pd.read_csv(CACHE_DIR / f"ae_history_{final['ae']}.csv").to_csv(RES_DIR / "autoencoder_history.csv", index=False)
    fi = pd.read_csv(RES_DIR / "feature_importance.csv")
    for fam in ("rf", "xgb"):
        if final[fam] in models:
            fi[fam] = models[final[fam]].feature_importances_
    fi.to_csv(RES_DIR / "feature_importance.csv", index=False)
    for fam, key in final.items():
        if key in models:
            obj = models[key] if fam != "ae" else {"prep": models[key].prep, "state": models[key].model.state_dict(),
                                                   "cols": a_cols, "hidden": models[key].hidden,
                                                   "bottleneck": models[key].bottleneck}
            joblib.dump(obj, CACHE_DIR / f"model_{key}.joblib", compress=3)

    sv.to_parquet(CACHE_DIR / "scores_val.parquet", index=False)
    st.to_parquet(SCORES_PATH, index=False)
    summ["selected_before_tuning"] = sel
    summ["selected"] = final
    summ["tuning"] = rows
    save_json(summ, "training_summary.json")
    log("Tối ưu xong")


if __name__ == "__main__":
    run()
