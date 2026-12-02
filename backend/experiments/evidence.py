"""Minh chứng thực nghiệm: thông tin môi trường, đối chiếu với hệ thống triển khai, gọi API thật, ảnh nhật ký."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from importlib.metadata import version

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ffd import config as C

from .common import CACHE_DIR, LOG_PATH, RES_DIR, load_json, log, save_json, savefig, setup_style
from .train_models import SCORES_PATH


def environment() -> dict:
    cpu = platform.processor()
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor).Name; "
                              "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1); "
                              "(Get-CimInstance Win32_Processor).NumberOfLogicalProcessors"],
                             capture_output=True, text=True, timeout=60).stdout.strip().splitlines()
        cpu, ram, threads = out[0].strip(), out[1].strip(), out[2].strip()
    except Exception:  # noqa: BLE001
        ram, threads = "?", "?"
    libs = {}
    for name in ("numpy", "pandas", "scikit-learn", "xgboost", "imbalanced-learn", "torch", "matplotlib", "seaborn",
                 "fastapi", "python-docx"):
        try:
            libs[name] = version(name)
        except Exception:  # noqa: BLE001
            libs[name] = "?"
    env = {"cpu": cpu, "ram_gb": ram, "logical_threads": threads, "os": f"{platform.system()} {platform.release()} "
           f"({platform.version()})", "python": sys.version.split()[0], "libraries": libs}
    save_json(env, "environment.json")
    log(f"Môi trường: {cpu}, RAM {ram} GB, Python {env['python']}")
    return env


def system_consistency() -> dict:
    """Đối chiếu biến thể xgb_cw của thực nghiệm với mô hình đang triển khai (artifacts/report.json, test_scored)."""
    paths = C.Paths()
    rep_path = paths.artifact_dir / "report.json"
    if not rep_path.exists():
        return {}
    with open(rep_path, encoding="utf-8") as f:
        rep = json.load(f)
    st = pd.read_parquet(SCORES_PATH, columns=["trans_num", "y", "xgb_cw"])
    sys_scores = pd.read_parquet(paths.artifact_dir / "test_scored.parquet")
    m = st.merge(sys_scores, on="trans_num", how="inner")
    diff = float(np.abs(m["xgb_cw"] - m["fraud_score"]).max())
    by = rep["test"]["by_level"]
    out = {"system": rep["system"], "test_high": rep["test"]["high"], "test_by_level": by,
           "test_pr_auc": rep["test"]["pr_auc"], "test_roc_auc": rep["test"]["roc_auc"],
           "combined_alerts": rep["test"].get("combined_alerts"), "combined_tp": rep["test"].get("combined_tp"),
           "fraud_only_same_alerts_tp": rep["test"].get("fraud_only_same_alerts_tp"),
           "validation_budgets": rep["validation"]["budgets"], "medium_options": rep["validation"]["medium_options"],
           "matched_rows": int(len(m)), "max_abs_diff_vs_experiment_xgb_cw": diff,
           "feature_importance_top": rep.get("feature_importance", {})}
    save_json(out, "system_summary.json")
    log(f"Đối chiếu hệ thống triển khai: {len(m):,} giao dịch kiểm thử, chênh lệch điểm lớn nhất so với xgb_cw "
        f"của thực nghiệm = {diff:.2e}")
    return out


def api_demo() -> dict:
    """Gọi API FastAPI thật (TestClient) để chấm lại 1 giao dịch gian lận và 1 giao dịch hợp lệ trong tập kiểm thử."""
    from fastapi.testclient import TestClient

    from ffd.api.main import app

    res = {}
    with TestClient(app) as client:
        res["health"] = client.get("/api/health").json()
        for kind in ("fraud", "legit"):
            tx = client.get("/api/samples", params={"kind": kind, "n": 1}).json()[0]
            body = {k: tx[k] for k in ("cc_num", "trans_time", "amt", "category", "merch_lat", "merch_long",
                                        "merchant", "trans_num")}
            r = client.post("/api/score", json=body)
            out = r.json()
            out.pop("features", None)
            res[kind] = {"request": body, "status": r.status_code, "response": out, "label": tx["is_fraud"]}
        bad = client.post("/api/score", json={"cc_num": 1, "amt": 10, "category": "misc_net",
                                              "merch_lat": 999, "merch_long": 0})
        res["invalid_input"] = {"status": bad.status_code, "detail": bad.json()["detail"]}
    save_json(res, "api_demo.json")
    log(f"Gọi API: fraud -> {res['fraud']['response']['risk_level']} (điểm {res['fraud']['response']['fraud_score']:.4f}), "
        f"legit -> {res['legit']['response']['risk_level']} (điểm {res['legit']['response']['fraud_score']:.4f}), "
        f"đầu vào sai -> HTTP {res['invalid_input']['status']}")
    return res


def run_tests() -> dict:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], capture_output=True, text=True,
                       cwd=str(C.PROJECT_ROOT / "backend"), timeout=1800)
    tail = "\n".join((r.stdout or "").strip().splitlines()[-6:])
    (RES_DIR / "pytest_output.txt").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
    log(f"pytest: {tail.splitlines()[-1] if tail else r.returncode}")
    return {"returncode": r.returncode, "tail": tail}


def log_figure(name: str = "fig_5_13_run_log", max_lines: int = 58) -> None:
    """Kết xuất nhật ký thực thi thật (report/results/run_log.txt) thành ảnh để đưa vào báo cáo."""
    setup_style()
    lines = LOG_PATH.read_text(encoding="utf-8").splitlines()
    keep = [ln for ln in lines if not ln.strip().endswith(".png") and "epoch" not in ln and "draft" not in ln
            and "Đã dựng" not in ln and "Word:" not in ln and "pytest:" not in ln]
    epochs = [ln for ln in lines if "epoch" in ln and "Early" not in ln]
    # giữ vài dòng epoch đầu/cuối của Autoencoder để minh họa quá trình huấn luyện
    keep_ep = epochs[:3] + (["    ..."] if len(epochs) > 6 else []) + epochs[-3:] if epochs else []
    out = []
    for ln in keep:
        out.append(ln)
        if "huấn luyện trên" in ln and keep_ep:
            out.extend(keep_ep)
            keep_ep = []
    out = out[-max_lines:]
    fig, ax = plt.subplots(figsize=(13, 0.2 * len(out) + 0.6))
    ax.axis("off")
    fig.patch.set_facecolor("#1e1e1e")
    ax.set_facecolor("#1e1e1e")
    for i, ln in enumerate(out):
        color = "#9cdcfe" if "===" in ln else ("#b5cea8" if any(k in ln for k in ("PR-AUC", "F1", "chọn", "Tốt nhất"))
                                                 else "#d4d4d4")
        ax.text(0.005, 1 - (i + 0.5) / len(out), ln[:150], family="DejaVu Sans Mono", fontsize=7.4, color=color,
                va="center", transform=ax.transAxes)
    savefig(fig, name)


def run() -> None:
    environment()
    system_consistency()
    try:
        api_demo()
    except Exception as e:  # noqa: BLE001
        log(f"Không gọi được API demo: {e}")
