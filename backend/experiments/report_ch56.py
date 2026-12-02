"""Chương 5 (Thực nghiệm, đánh giá) và Chương 6 (Kết luận)."""
from __future__ import annotations

import json

from .common import FIG_DIR, MODEL_NAMES
from docx.enum.text import WD_ALIGN_PARAGRAPH

from .docx_helpers import Report
from .report_ch4 import variant_name
from .report_fmt import fl, n, pct, sec

FAMS = ("rf", "xgb", "ae")


def chapter5(R: Report, D: dict) -> None:
    ev, tr, sysm = D["eval"], D["train"], D["system"]
    T, CI, thr = ev["test"], ev["ci95"], ev["thresholds"]
    sel, sel0 = tr["selected"], tr.get("selected_before_tuning", tr["selected"])
    best, worst = ev["best"], ev["worst"]
    mid = [f for f in ev["rank_f1"] if f not in (best, worst)][0]
    N, NF = ev["test_size"], ev["test_fraud"]
    R.chapter_heading("Thực nghiệm, đánh giá và so sánh kết quả")

    # ---------------------------------------------------------------- 5.1
    R.h2("5.1. Thiết lập thực nghiệm")
    R.bullets([
        f"**Dữ liệu đánh giá:** cả ba mô hình được đánh giá trên **cùng một tập kiểm thử** gồm {n(N)} giao dịch "
        f"({n(NF)} gian lận, {pct(NF / N, 3)}), giai đoạn 21/06/2020 – 31/12/2020, chưa từng tham gia huấn luyện hay "
        "lựa chọn.",
        "**Ngưỡng quyết định:** cố định từ tập xác thực (F1 lớn nhất), không điều chỉnh theo tập kiểm thử: " +
        "; ".join(f"{MODEL_NAMES[f]} τ = {fl(thr[f], 4)}" for f in FAMS) + ".",
        "**Độ đo:** Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix (bắt buộc); bổ sung PR-AUC, MCC, Accuracy "
        "(tham khảo), thời gian huấn luyện và dự đoán.",
        "**Độ tin cậy:** khoảng tin cậy 95% bằng bootstrap 200 lần trên tập kiểm thử.",
        "**Phần cứng:** tất cả mô hình chạy trên cùng CPU (Bảng 4.1) để thời gian có thể so sánh.",
    ])

    # ---------------------------------------------------------------- 5.2
    R.h2("5.2. So sánh các kỹ thuật xử lý mất cân bằng")
    V = D["metrics_validation_variants"]
    rows, hl = [], set()
    for i, r in enumerate(V.itertuples()):
        rows.append([r.model, r.imbalance, fl(r.val_pr_auc), fl(r.val_roc_auc), fl(r.val_precision), fl(r.val_recall),
                     fl(r.val_f1), sec(r.train_s)])
        if r.variant in sel0.values():
            hl.add(i)
    R.table(["Mô hình", "Xử lý mất cân bằng", "PR-AUC", "ROC-AUC", "Precision*", "Recall*", "F1*", "Huấn luyện"], rows,
            "So sánh các kỹ thuật xử lý mất cân bằng trên tập xác thực (* tại ngưỡng F1 tối ưu; dòng tô màu là biến thể "
            "được chọn)", [2.4, 2.9, 1.6, 1.7, 1.8, 1.6, 1.5, 2.5], font_size=9.5,
            align=["l", "l", "r", "r", "r", "r", "r", "r"], key="ablation", highlight_rows=hl)
    R.figure("fig_5_10_imbalance_ablation.png", "So sánh các kỹ thuật xử lý mất cân bằng trên tập xác thực: (a) PR-AUC, "
             "(b) F1 tại ngưỡng tối ưu.", key="ablation_fig")

    def fam_rows(fam):
        return V[V["family"] == fam].set_index("variant")

    rfv, xgv = fam_rows("rf"), fam_rows("xgb")
    rf_best, xg_best = sel0["rf"], sel0["xgb"]
    rf_gain = rfv.loc[rf_best, "val_pr_auc"] - rfv.loc["rf_none", "val_pr_auc"]
    xg_spread = xgv["val_pr_auc"].max() - xgv["val_pr_auc"].min()
    R.para(f"**Với Random Forest**, biến thể tốt nhất là {variant_name(rf_best)} (PR-AUC "
           f"{fl(rfv.loc[rf_best, 'val_pr_auc'])}), "
           + (f"cao hơn {fl(rf_gain)} so với không xử lý ({fl(rfv.loc['rf_none', 'val_pr_auc'])}). " if rf_gain > 0 else
              "không vượt trội so với không xử lý. ")
           + "Do mỗi cây chỉ học trên 25% dữ liệu bootstrap, số mẫu gian lận mà mỗi cây nhìn thấy khá ít; tăng tỷ trọng lớp "
             "thiểu số (bằng trọng số hoặc mẫu tổng hợp) giúp các cây học ranh giới của lớp gian lận rõ hơn.")
    R.para(f"**Với XGBoost**, ba biến thể chênh lệch rất nhỏ (khoảng cách PR-AUC lớn nhất {fl(xg_spread)}); biến thể tốt "
           f"nhất là {variant_name(xg_best)} (PR-AUC {fl(xgv.loc[xg_best, 'val_pr_auc'])}). Điều này có thể giải thích: "
           "(i) PR-AUC đánh giá **thứ hạng** của điểm số, trong khi trọng số lớp chủ yếu dịch chuyển mức xác suất (do đó "
           "dịch chuyển ngưỡng phù hợp) mà ít thay đổi thứ tự; (ii) boosting vốn tự tập trung vào các mẫu bị dự đoán sai "
           f"qua gradient; (iii) tập huấn luyện có {n(tr['smote']['before']['fraud'])} mẫu gian lận — ít về tỷ lệ nhưng "
           "đủ lớn về số lượng tuyệt đối để học. Mẫu tổng hợp của SMOTE không mang thêm thông tin mới cho XGBoost và có "
           "thể tạo ra các điểm không hoàn toàn giống gian lận thật. Kết luận thực tiễn: xử lý mất cân bằng **không phải "
           "lúc nào cũng cải thiện** mô hình; cần kiểm chứng bằng thực nghiệm thay vì áp dụng mặc định. Điều quan trọng "
           "hơn là **chọn ngưỡng quyết định phù hợp** (mục 5.6) — biến thể không xử lý có ngưỡng tối ưu thấp hơn "
           "nhiều so với biến thể dùng trọng số lớp.")

    # ---------------------------------------------------------------- 5.3
    R.h2("5.3. Quá trình huấn luyện Autoencoder")
    H = D["autoencoder_history"]
    ae_ex = tr["extra"].get(sel["ae"], tr["extra"]["ae"])
    R.figure("fig_5_4_autoencoder_training.png", "Quá trình huấn luyện Autoencoder (cấu hình được chọn): (a) sai số tái "
             "tạo trên giao dịch hợp lệ của tập huấn luyện và xác thực, (b) PR-AUC trên tập xác thực theo epoch.",
             key="ae_train")
    pr_first, pr_max, pr_last = H["val_pr_auc"].iloc[0], H["val_pr_auc"].max(), H["val_pr_auc"].iloc[-1]
    ep_pr_max = int(H.loc[H["val_pr_auc"].idxmax(), "epoch"])
    n_ep = int(H["epoch"].max())
    stopped_early = ae_ex["epochs_run"] < tr["config"]["ae"]["max_epochs"]
    tune_ae = {row["config"]: row["val_pr_auc"] for row in tr.get("tuning", []) if row["family"] == "ae"}
    R.para(f"Hàm mất mát giảm nhanh trong vài epoch đầu (MSE huấn luyện từ {fl(H['train_loss'].iloc[0])} xuống "
           f"{fl(H['train_loss'].iloc[-1])}); loss xác thực bám sát loss huấn luyện nên mô hình **không quá khớp**. "
           + (f"Early stopping dừng ở epoch {ae_ex['epochs_run']} và khôi phục trọng số của epoch {ae_ex['best_epoch']}. "
              if stopped_early else
              f"Trong giới hạn {n_ep} epoch, loss xác thực vẫn giảm nhẹ nên dừng sớm chưa kích hoạt; trọng số của epoch "
              f"{ae_ex['best_epoch']} (loss xác thực thấp nhất) được sử dụng. ")
           + f"PR-AUC xác thực tăng từ {fl(pr_first)} ở epoch 1 lên cao nhất {fl(pr_max)} ở epoch {ep_pr_max} "
             f"(epoch cuối: {fl(pr_last)}), nhưng dù huấn luyện thêm, mức này vẫn **thấp hơn rất xa** hai mô hình cây "
             "(PR-AUC xác thực trên 0,96).")
    if tune_ae:
        R.para("Thực nghiệm tối ưu kiến trúc (Bảng 4.5) cho thấy thêm một điểm: cấu hình gốc 64–32–8 đạt PR-AUC xác thực "
               f"{fl(tune_ae.get('gốc', float('nan')))}, đổi kích thước mã ẩn (4 hoặc 16 chiều) gần như không thay đổi "
               f"({fl(tune_ae.get('b4', float('nan')))}; {fl(tune_ae.get('b16', float('nan')))}), còn tăng độ rộng lớp ẩn "
               f"lên 128–64 cải thiện rõ ({fl(tune_ae.get('h128', float('nan')))}). Trong lần huấn luyện cấu hình gốc, "
               "nhật ký còn cho thấy PR-AUC đạt đỉnh sau vài epoch rồi đi ngang trong khi loss tiếp tục giảm (tệp "
               "`report/results/run_log.txt`). Điều này cho thấy tái tạo tốt hơn giao dịch hợp lệ **không đồng nghĩa** phân biệt tốt hơn "
               "với giao dịch gian lận: mạng tái tạo tốt cả nhiều giao dịch gian lận có cấu trúc gần hành vi bình thường.")
    R.figure("fig_5_5_autoencoder_errors.png", "Phân bố sai số tái tạo của Autoencoder trên tập kiểm thử theo lớp và "
             "ngưỡng quyết định.", key="ae_err")
    R.para("Phân bố sai số tái tạo (Hình 5.3) cho thấy giao dịch gian lận có xu hướng sai số lớn hơn, nhưng hai phân bố "
           "**chồng lấn rất nhiều**. Vì có tới hàng trăm nghìn giao dịch hợp lệ, chỉ một phần nhỏ trong số đó có sai số "
           "vượt ngưỡng cũng đã tạo ra số cảnh báo nhầm lớn hơn số gian lận phát hiện được.")

    # ---------------------------------------------------------------- 5.4
    R.h2("5.4. Kết quả tổng hợp trên tập kiểm thử")
    rows = []
    for f in FAMS:
        m = T[f]
        rows.append([MODEL_NAMES[f], fl(m["precision"]), fl(m["recall"]), fl(m["f1"]), fl(m["roc_auc"]),
                     fl(m["pr_auc"]), fl(m["mcc"]), fl(m["accuracy"], 5)])
    R.table(["Mô hình", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC", "MCC", "Accuracy"], rows,
            "Bảng tổng hợp kết quả đánh giá ba mô hình trên tập kiểm thử", [2.8, 1.85, 1.75, 1.85, 1.85, 1.75, 1.75, 2.4],
            font_size=10, align=["l"] + ["r"] * 7, key="main", highlight_rows={FAMS.index(best)})
    rows = []
    for f in FAMS:
        m = T[f]
        rows.append([MODEL_NAMES[f], variant_name(sel[f]), fl(thr[f], 4), n(m["tp"]), n(m["fn"]), n(m["fp"]), n(m["tn"]),
                     n(m["alerts"]), sec(m["train_s"]), fl(m["predict_ms_per_1k"], 1) if m["predict_ms_per_1k"] else "–"])
    R.table(["Mô hình", "Cấu hình", "Ngưỡng", "TP", "FN", "FP", "TN", "Số cảnh báo", "Huấn luyện", "Dự đoán (ms/1.000 GD)"],
            rows, "Chi tiết ma trận nhầm lẫn, cấu hình và thời gian của ba mô hình trên tập kiểm thử",
            [2.4, 2.6, 1.3, 1.1, 1.0, 1.0, 1.5, 1.3, 1.9, 1.9], font_size=9, align=["l", "l", "r", "r", "r", "r", "r", "r",
                                                                                   "r", "r"], key="cm_table")
    rows = []
    for f in FAMS:
        c = CI[f]
        rows.append([MODEL_NAMES[f]] + [f"{fl(T[f][k], 3)} [{fl(c[k]['lo'], 3)}; {fl(c[k]['hi'], 3)}]"
                                         for k in ("precision", "recall", "f1", "roc_auc", "pr_auc")])
    R.table(["Mô hình", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"], rows,
            "Giá trị và khoảng tin cậy 95% (bootstrap 200 lần) của các độ đo trên tập kiểm thử",
            [2.6, 2.7, 2.7, 2.7, 2.6, 2.7], font_size=9.5, align=["l"] + ["c"] * 5, key="ci")
    R.figure("fig_5_6_metrics_comparison.png", "So sánh Precision, Recall, F1-Score, ROC-AUC và PR-AUC giữa ba mô hình "
             "trên tập kiểm thử.", key="bars")
    R.figure("fig_5_1_confusion_matrices.png", "Ma trận nhầm lẫn của từng mô hình trên tập kiểm thử (số lượng và tỷ lệ "
             "theo hàng thực tế).", key="cm")
    mb, mm, mw = T[best], T[mid], T[worst]
    R.para(f"Theo Bảng 5.2 và Hình 5.4–5.5, **{MODEL_NAMES[best]}** đạt kết quả tốt nhất trên hầu hết độ đo: phát hiện "
           f"{n(mb['tp'])}/{n(NF)} giao dịch gian lận (Recall {pct(mb['recall'], 1)}) với chỉ {n(mb['fp'])} cảnh báo nhầm "
           f"trong {n(N - NF)} giao dịch hợp lệ (FPR {pct(mb['fpr'], 3)}); cứ 100 cảnh báo thì khoảng "
           f"{fl(mb['precision'] * 100, 0)} là gian lận thật. {MODEL_NAMES[mid]} đứng thứ hai với Recall "
           f"{pct(mm['recall'], 1)}, Precision {pct(mm['precision'], 1)} ({n(mm['fp'])} cảnh báo nhầm). "
           f"{MODEL_NAMES[worst]} thấp nhất rõ rệt: chỉ phát hiện {n(mw['tp'])} giao dịch gian lận (Recall "
           f"{pct(mw['recall'], 1)}) trong khi tạo ra {n(mw['fp'])} cảnh báo nhầm (Precision {pct(mw['precision'], 1)}).")
    ci_overlap = CI[best]["f1"]["lo"] <= CI[mid]["f1"]["hi"]
    R.para(f"Khoảng tin cậy (Bảng 5.4) cho thấy chênh lệch giữa {MODEL_NAMES[best]} và {MODEL_NAMES[worst]} là rất lớn và "
           "chắc chắn có ý nghĩa. Giữa hai mô hình cây, khoảng tin cậy F1 "
           + ("có phần chồng lấn, nên chênh lệch F1 cần được diễn giải thận trọng; tuy nhiên "
              if ci_overlap else "không chồng lấn, cho thấy ưu thế của mô hình tốt nhất là ổn định; đồng thời ")
           + f"PR-AUC của {MODEL_NAMES[best]} ({fl(mb['pr_auc'])}) cao hơn {MODEL_NAMES[mid]} ({fl(mm['pr_auc'])}) — tức "
           "ưu thế không chỉ ở một ngưỡng cụ thể mà trên toàn bộ dải ngưỡng.")
    R.para(f"Accuracy của cả ba mô hình đều trên {pct(min(T[f]['accuracy'] for f in FAMS), 1)}, kể cả "
           f"{MODEL_NAMES[worst]} vốn bỏ sót phần lớn gian lận — minh chứng trực tiếp cho việc Accuracy không phù hợp làm "
           "tiêu chí đánh giá bài toán này. MCC, vốn dùng cả bốn ô của ma trận nhầm lẫn, phân biệt rõ chất lượng các "
           f"mô hình ({fl(mb['mcc'], 3)} so với {fl(mw['mcc'], 3)}).")

    # ---------------------------------------------------------------- 5.5
    R.h2("5.5. Đường cong ROC và Precision–Recall")
    R.figure("fig_5_2_roc_curves.png", "Đường cong ROC của ba mô hình trên tập kiểm thử: (a) toàn dải, (b) phóng to vùng "
             "FPR thấp (trục log).", key="roc")
    R.para(f"Trên đường cong ROC (Hình 5.6a), cả ba mô hình đều có vẻ tốt: ROC-AUC lần lượt "
           + ", ".join(f"{MODEL_NAMES[f]} {fl(T[f]['roc_auc'])}" for f in FAMS) +
           f". Ngay cả {MODEL_NAMES[worst]} cũng đạt ROC-AUC {fl(mw['roc_auc'], 3)}. Nguyên nhân là FPR có mẫu số là "
           f"{n(N - NF)} giao dịch hợp lệ: {n(mw['fp'])} cảnh báo nhầm chỉ tương ứng FPR {pct(mw['fpr'], 2)}. Khi phóng to "
           "vùng FPR thấp (Hình 5.6b) — vùng duy nhất có ý nghĩa vận hành vì không ngân hàng nào chấp nhận cảnh báo nhầm "
           "vài phần trăm giao dịch — khoảng cách giữa các mô hình mới lộ rõ.")
    R.figure("fig_5_3_pr_curves.png", "Đường cong Precision–Recall của ba mô hình trên tập kiểm thử.", key="pr")
    R.para("Đường cong Precision–Recall (Hình 5.7) phản ánh trung thực hơn: hai mô hình cây duy trì Precision cao ở dải "
           f"Recall rộng (PR-AUC {fl(T['xgb']['pr_auc'], 3)} và {fl(T['rf']['pr_auc'], 3)}), trong khi "
           f"{MODEL_NAMES['ae']} có Precision thấp ngay cả ở Recall nhỏ (PR-AUC {fl(T['ae']['pr_auc'], 3)}, so với mức "
           f"ngẫu nhiên {pct(NF / N)}). Kết quả này minh họa khuyến nghị của Saito và Rehmsmeier [10]: với dữ liệu mất "
           "cân bằng, cần ưu tiên PR-AUC thay vì chỉ ROC-AUC.")

    # ---------------------------------------------------------------- 5.6
    R.h2("5.6. Phân tích đánh đổi giữa Precision và Recall")
    R.figure("fig_5_7_threshold_tradeoff.png", "Precision, Recall và F1 theo ngưỡng quyết định của từng mô hình trên tập "
             "xác thực; đường nét đứt là ngưỡng được chọn.", key="tradeoff")
    R.para("Hình 5.8 thể hiện bản chất đánh đổi: nâng ngưỡng làm Precision tăng (ít cảnh báo nhầm) nhưng Recall giảm "
           "(bỏ sót nhiều gian lận hơn), và ngược lại. F1 đạt cực đại tại điểm cân bằng giữa hai xu hướng. Với mô hình cây, "
           "vùng F1 cao khá rộng nên kết quả không quá nhạy với ngưỡng; với Autoencoder, F1 đạt đỉnh thấp và hẹp.")
    TE = D.get("threshold_effect_test")
    if TE is not None:
        rows = []
        for r_ in TE.itertuples():
            rows.append([r_.model, r_.imbalance, r_.threshold_kind, fl(r_.threshold, 3), fl(r_.precision), fl(r_.recall),
                         fl(r_.f1), n(r_.fp), n(r_.fn)])
        R.table(["Mô hình", "Xử lý mất cân bằng", "Loại ngưỡng", "Ngưỡng", "Precision", "Recall", "F1", "FP", "FN"], rows,
                "Ảnh hưởng của ngưỡng quyết định với từng biến thể mô hình cây: ngưỡng mặc định 0,5 so với ngưỡng F1 tối "
                "ưu chọn trên tập xác thực (đo trên tập kiểm thử)", [2.3, 2.3, 2.5, 1.3, 1.6, 1.5, 1.5, 1.4, 1.4],
                font_size=9, align=["l", "l", "l", "r", "r", "r", "r", "r", "r"], key="thr")
        te = TE.set_index(["variant", "threshold_kind"])
        opt = "tối ưu trên val"
        thr_cw, thr_none = te.loc[("xgb_cw", opt), "threshold"], te.loc[("xgb_none", opt), "threshold"]
        cw05 = te.loc[("xgb_cw", "0,5 (mặc định)")]
        cwopt = te.loc[("xgb_cw", opt)]
        none05, noneopt = te.loc[("xgb_none", "0,5 (mặc định)")], te.loc[("xgb_none", opt)]
        R.para(f"Bảng 5.5 cho thấy vị trí ngưỡng tối ưu phụ thuộc mạnh vào kỹ thuật xử lý mất cân bằng. Với XGBoost "
               f"không xử lý, ngưỡng tối ưu ({fl(thr_none, 3)}) gần 0,5 nên hai ngưỡng cho F1 gần như nhau "
               f"({fl(none05['f1'], 3)} và {fl(noneopt['f1'], 3)}). Với XGBoost dùng class weights "
               f"(`scale_pos_weight` ≈ {fl(tr['config']['xgb_scale_pos_weight'], 0)}), xác suất dự đoán bị đẩy lên rất "
               f"mạnh nên ngưỡng tối ưu lên tới {fl(thr_cw, 3)}; nếu giữ ngưỡng 0,5, số cảnh báo nhầm là "
               f"{n(cw05['fp'])} so với {n(cwopt['fp'])} (Precision {pct(cw05['precision'], 1)} so với "
               f"{pct(cwopt['precision'], 1)}), đổi lại Recall chỉ tăng từ {pct(cwopt['recall'], 1)} lên "
               f"{pct(cw05['recall'], 1)}. Hiện tượng tương tự xảy ra với SMOTE. Như vậy class weights và SMOTE chủ yếu "
               "**dịch chuyển điểm làm việc** trên đường cong Precision–Recall chứ không làm đường cong tốt lên đáng kể "
               "(mục 5.2); chọn ngưỡng trên tập xác thực là bước bắt buộc để chuyển điểm số thành quyết định.")
    R.figure("fig_5_8_alert_budget.png", "Recall và Precision theo tỷ lệ giao dịch bị cảnh báo (ngân sách cảnh báo) trên "
             "tập kiểm thử.", key="budget")
    B = D["metrics_test_alert_budgets"]
    rows = []
    for b in sorted(B["budget"].unique()):
        sub_ = B[B["budget"] == b].set_index("family")
        rows.append([pct(b, 1), n(sub_.loc["rf", "alerts"])] +
                    [f"{pct(sub_.loc[f, 'recall'], 1)} / {pct(sub_.loc[f, 'precision'], 1)}" for f in FAMS])
    R.table(["Ngân sách", "Số cảnh báo", "Random Forest (R / P)", "XGBoost (R / P)", "Autoencoder (R / P)"], rows,
            "Recall / Precision của ba mô hình theo ngân sách cảnh báo trên tập kiểm thử", [2.2, 2.4, 3.8, 3.8, 3.8],
            font_size=10, align=["c", "r", "c", "c", "c"], key="budget_tab")
    b05 = B[B["budget"] == 0.005].set_index("family")
    R.para("Trong vận hành, số giao dịch nhân viên có thể kiểm tra mỗi ngày là hữu hạn, nên một cách so sánh thực tế là cố "
           "định **ngân sách cảnh báo** — chỉ cảnh báo k% giao dịch có điểm cao nhất (Hình 5.9, Bảng 5.6). Với ngân sách "
           f"0,5% ({n(b05.loc['rf', 'alerts'])} cảnh báo trên tập kiểm thử), XGBoost bắt được "
           f"{pct(b05.loc['xgb', 'recall'], 1)} số gian lận, Random Forest {pct(b05.loc['rf', 'recall'], 1)}, còn "
           f"Autoencoder chỉ {pct(b05.loc['ae', 'recall'], 1)}. Tăng ngân sách lên 5% giúp hai mô hình cây đạt Recall gần "
           "tuyệt đối nhưng Precision giảm mạnh do số cảnh báo vượt xa số gian lận thật — đây chính là đánh đổi mà đơn vị "
           "vận hành phải quyết định dựa trên chi phí của mỗi loại sai lầm.")

    # ---------------------------------------------------------------- 5.7
    R.h2("5.7. Độ quan trọng của đặc trưng")
    R.figure("fig_5_9_feature_importance.png", "12 đặc trưng quan trọng nhất của Random Forest (giảm Gini trung bình) và "
             "XGBoost (gain).", key="fi")
    FI = D["feature_importance"]
    top_rf = FI.sort_values("rf", ascending=False)["feature"].head(4).tolist()
    top_xg = FI.sort_values("xgb", ascending=False)["feature"].head(4).tolist()
    geo = FI.set_index("feature").loc[["dist_home_merch_km", "dist_prev_merch_km"]]
    R.para("Hình 5.10 cho thấy cả hai mô hình cây đều dựa chủ yếu vào nhóm đặc trưng **số tiền** và **tần suất/tổng tiền "
           "theo thời gian**: bốn đặc trưng quan trọng nhất của Random Forest là " + ", ".join(f"`{x}`" for x in top_rf) +
           "; của XGBoost là " + ", ".join(f"`{x}`" for x in top_xg) + ". Các đặc trưng giờ đêm và loại dịch vụ (đặc biệt "
           "các loại có tỷ lệ gian lận cao ở Hình 3.5) cũng đóng góp đáng kể. Ngược lại, khoảng cách nhà → merchant có độ "
           f"quan trọng rất thấp (RF {fl(geo.loc['dist_home_merch_km', 'rf'], 4)}, XGBoost "
           f"{fl(geo.loc['dist_home_merch_km', 'xgb'], 4)}), nhất quán với phân tích ở mục 3.6 rằng đặc trưng địa lý "
           "không mang tín hiệu trong dữ liệu mô phỏng này. Kết quả xác nhận giá trị của việc trích xuất đặc trưng theo "
           "lịch sử thẻ: các đặc trưng hành vi như `amt_sum_24h`, `amt_ratio_card_mean` không có trong dữ liệu thô nhưng "
           "nằm trong nhóm quan trọng nhất.")

    # ---------------------------------------------------------------- 5.8
    R.h2("5.8. Mô hình tốt nhất, thấp nhất và nguyên nhân chênh lệch")
    R.para(f"**Mô hình tốt nhất: {MODEL_NAMES[best]}.** Mô hình kết hợp được nhiều yếu tố thuận lợi: học có giám sát nên "
           "tận dụng trực tiếp thông tin nhãn; boosting bậc hai sửa dần các lỗi còn lại nên nắm bắt tốt các tương tác "
           "phi tuyến (số tiền lớn × ban đêm × loại dịch vụ trực tuyến); early stopping theo PR-AUC xác thực giúp tránh "
           f"quá khớp ({tr['extra'][sel['xgb']]['n_trees'] if sel['xgb'] in tr['extra'] else '–'} cây); điều chuẩn L2 và "
           "lấy mẫu con giữ mô hình tổng quát. Đồng thời mô hình gọn nên dự đoán nhanh.")
    R.para(f"**{MODEL_NAMES[mid]}** đạt kết quả gần với mô hình tốt nhất vì cùng là tổ hợp cây có giám sát trên cùng bộ "
           "đặc trưng. Chênh lệch chủ yếu đến từ cơ chế: bagging lấy trung bình các cây độc lập nên giảm phương sai nhưng "
           "không chủ động sửa các mẫu khó như boosting; xác suất đầu ra của Random Forest kém mịn (tỷ lệ phiếu của các "
           "cây) nên ở vùng ngưỡng cao, nhiều giao dịch có cùng điểm, khó tách tinh vi giữa gian lận và hợp lệ "
           f"(Precision thấp hơn: {pct(mm['precision'], 1)} so với {pct(mb['precision'], 1)}).")
    R.para(f"**Mô hình thấp nhất: {MODEL_NAMES[worst]}.** Nguyên nhân là sự khác biệt về bản chất bài toán mà mô hình "
           "giải: Autoencoder tối ưu khả năng **tái tạo** giao dịch hợp lệ, không tối ưu khả năng **phân biệt** gian lận. "
           "Cụ thể: (i) mô hình không dùng nhãn nên không biết đặc trưng nào quan trọng cho gian lận — sai số được lấy "
           "trung bình đều trên mọi đặc trưng, kể cả các cột loại dịch vụ, giờ, thứ ít liên quan; (ii) nhiều giao dịch "
           "hợp lệ nhưng hiếm (số tiền lớn hiếm gặp, loại dịch vụ ít dùng) cũng có sai số tái tạo cao, tạo ra cảnh báo "
           "nhầm; (iii) giao dịch gian lận số tiền nhỏ (thử thẻ) có cấu trúc gần với giao dịch bình thường nên được tái "
           "tạo tốt và bị bỏ sót. Đây là hạn chế cố hữu của phương pháp phát hiện bất thường thuần túy khi đã có nhãn tốt.")

    # ---------------------------------------------------------------- 5.9
    R.h2("5.9. Phân tích lỗi và khả năng phát hiện gian lận của từng mô hình")
    ea, ov = ev["error_analysis"], ev["overlap"]
    R.para(f"Xét các giao dịch gian lận bị {MODEL_NAMES[best]} bỏ sót ({n(ea['missed'])} giao dịch) so với các giao dịch "
           f"được phát hiện ({n(ea['caught'])}): trung vị số tiền của nhóm bị bỏ sót chỉ {fl(ea['median_amt']['missed'], 2)} "
           f"USD so với {fl(ea['median_amt']['caught'], 2)} USD ở nhóm được phát hiện; "
           f"{pct(ea['missed_amt_lt_50'], 1)} giao dịch bị bỏ sót có số tiền dưới 50 USD; tỷ lệ giao dịch ban đêm là "
           f"{pct(ea['night_share']['missed'], 1)} so với {pct(ea['night_share']['caught'], 1)}. Nói cách khác, các gian "
           "lận bị bỏ sót chủ yếu là giao dịch **giá trị nhỏ, giống hành vi bình thường** — điển hình cho hành vi thử "
           "thẻ — vốn khó phân biệt nếu chỉ xét từng giao dịch. Các loại dịch vụ có nhiều gian lận bị bỏ sót nhất: " +
           ", ".join(f"{k} ({n(v)})" for k, v in ea["top_categories_missed"].items()) + ".")
    R.para(f"Về mức độ phát hiện chung: {n(ov['caught_by_all'])} giao dịch gian lận được cả ba mô hình phát hiện; "
           f"{n(ov['caught_by_any'])} giao dịch được ít nhất một mô hình phát hiện; {n(ov['caught_by_none'])} giao dịch bị "
           f"cả ba bỏ sót. Trong {n(T['ae']['tp'])} gian lận mà Autoencoder phát hiện, {n(ov['caught_by_all'])} "
           f"({pct(ov['caught_by_all'] / max(T['ae']['tp'], 1), 1)}) cũng đã được cả hai mô hình cây phát hiện, do đó "
           "Autoencoder đóng góp thêm rất ít khi kết hợp — phù hợp với kết quả của hệ thống triển khai (mục 5.11).")
    R.table(["Mô hình", "Khả năng phát hiện gian lận", "Mức cảnh báo nhầm", "Nhận xét"], [
        [MODEL_NAMES["xgb"], f"Recall {pct(T['xgb']['recall'], 1)}", f"{n(T['xgb']['fp'])} FP "
         f"(Precision {pct(T['xgb']['precision'], 1)})", "Cân bằng tốt nhất; phù hợp làm mô hình chính"],
        [MODEL_NAMES["rf"], f"Recall {pct(T['rf']['recall'], 1)}", f"{n(T['rf']['fp'])} FP "
         f"(Precision {pct(T['rf']['precision'], 1)})", "Ổn định, gần XGBoost; nặng và chậm hơn"],
        [MODEL_NAMES["ae"], f"Recall {pct(T['ae']['recall'], 1)}", f"{n(T['ae']['fp'])} FP "
         f"(Precision {pct(T['ae']['precision'], 1)})", "Phát hiện bất thường, không thay thế được mô hình có giám sát"],
    ], "Đánh giá khả năng phát hiện gian lận của từng mô hình (tập kiểm thử)", [2.6, 3.4, 4.2, 5.8], font_size=10,
        key="detect")

    # ---------------------------------------------------------------- 5.10
    R.h2("5.10. Minh chứng kết quả dự đoán trên giao dịch cụ thể")
    Dm = D["demo_predictions"]
    rows = []
    for _, r in Dm.iterrows():
        rows.append([r["Nhóm"], r["Mã GD"], r["Thời điểm"][5:], r["Loại dịch vụ"], fl(r["Số tiền (USD)"], 2),
                     fl(r["Số tiền / TB thẻ"], 1), r["Nhãn thật"],
                     f"{fl(r['Điểm Random Forest'], 3)} → {r['Dự đoán Random Forest'][:3]}.",
                     f"{fl(r['Điểm XGBoost'], 3)} → {r['Dự đoán XGBoost'][:3]}.",
                     f"{fl(r['Điểm Autoencoder'], 3)} → {r['Dự đoán Autoencoder'][:3]}."])
    R.table(["Tình huống", "Mã GD", "Thời điểm", "Loại DV", "Số tiền", "Tỷ lệ/TB", "Nhãn", "RF", "XGBoost", "AE"], rows,
            "Kết quả dự đoán của ba mô hình trên một số giao dịch cụ thể của tập kiểm thử (Gia. = Gian lận, Hợp. = Hợp "
            "lệ; điểm AE là sai số tái tạo)", [2.9, 1.5, 1.9, 1.7, 1.3, 1.1, 1.2, 1.6, 1.6, 1.6], font_size=8,
            align=["l", "l", "l", "l", "r", "r", "l", "c", "c", "c"], key="demo")
    R.para("Bảng 5.8 minh họa hành vi của các mô hình trên giao dịch cụ thể (chọn ngẫu nhiên có kiểm soát theo từng tình "
           "huống, `random_state` cố định). Các giao dịch gian lận được cả ba mô hình phát hiện thường có số tiền gấp "
           "nhiều lần mức trung bình của thẻ. Trường hợp mô hình cây phát hiện nhưng Autoencoder bỏ sót cho thấy giao "
           "dịch có thể không “bất thường” về tổng thể nhưng vẫn khớp với các mẫu gian lận đã học từ nhãn. Trường hợp cả "
           "ba bỏ sót và trường hợp cảnh báo nhầm minh họa giới hạn của mô hình đã phân tích ở mục 5.9.")
    api = D.get("api_demo")
    if api:
        fr = api["fraud"]
        resp = fr["response"]
        R.para(f"Để minh chứng hệ thống hoạt động đầu-cuối, chương trình gọi API thật (`POST /api/score`) chấm lại một "
               f"giao dịch gian lận của tập kiểm thử (nhãn thật = {fr['label']}). Phản hồi rút gọn như sau:")
        short = {k: resp[k] for k in ("trans_num", "amt", "category", "fraud_score", "anomaly_score", "risk_level",
                                      "alert", "history_size")}
        short["reasons"] = [{"label": x["label"], "value": round(x["value"], 2), "contribution": round(x["contribution"], 3)}
                            for x in resp["reasons"]]
        R.code(json.dumps(short, ensure_ascii=False, indent=2))
        lg = api["legit"]["response"]
        R.para(f"Giao dịch được xếp mức **{resp['risk_level']}** với điểm gian lận {fl(resp['fraud_score'], 4)}; lý do "
               "gồm " + ", ".join(f"“{x['label']}” = {fl(x['value'], 2)}" for x in resp["reasons"]) +
               f". Một giao dịch hợp lệ chấm cùng cách cho điểm {fl(lg['fraud_score'], 4)} (mức {lg['risk_level']}). Với "
               f"đầu vào sai (vĩ độ = 999), API trả về HTTP {api['invalid_input']['status']} kèm mô tả lỗi, giao diện "
               "hiển thị thông báo tiếng Việt dễ hiểu (Hình 4.7).")
    if (FIG_DIR / "fig_5_13_run_log.png").exists():
        R.figure("fig_5_13_run_log.png", "Nhật ký thực thi chương trình thực nghiệm (trích từ report/results/run_log.txt; "
                 "các dòng epoch của Autoencoder được rút gọn).", key="log")
        R.para("Nhật ký thực thi (Hình 5.11) ghi lại theo thời gian thực từng bước của pipeline: kích thước các tập dữ "
               "liệu, kết quả SMOTE-NC, thời gian huấn luyện và PR-AUC xác thực của từng biến thể, quá trình tối ưu, các "
               "độ đo trên tập kiểm thử và kết quả gọi API. Toàn bộ nhật ký có trong tệp `report/results/run_log.txt` và "
               "là căn cứ đối chiếu cho mọi con số trong báo cáo.")

    # ---------------------------------------------------------------- 5.11
    if sysm:
        R.h2("5.11. Kết quả của hệ thống triển khai")
        s, by = sysm["system"], sysm["test_by_level"]
        R.para("Hệ thống triển khai (mục 4.7) sử dụng XGBoost với class weights — đúng hàm huấn luyện của biến thể "
               "`xgb_cw` trong thực nghiệm. Để kiểm tra tính nhất quán giữa mã thực nghiệm và hệ thống, chương trình so "
               f"sánh điểm của {n(sysm['matched_rows'])} giao dịch kiểm thử: chênh lệch tuyệt đối lớn nhất "
               + ("bằng 0 — hai bên cho **cùng một mô hình**. " if sysm["max_abs_diff_vs_experiment_xgb_cw"] == 0 else
                  f"là {sysm['max_abs_diff_vs_experiment_xgb_cw']:.1e}, tức hai bên cho **cùng một mô hình**. ") +
               f"Phân mức rủi ro của hệ thống trên tập kiểm thử:")
        R.table(["Mức rủi ro", "Số giao dịch", "Trong đó gian lận", "Tỷ lệ gian lận trong mức"], [
            [lv, n(by[lv]["transactions"]), n(by[lv]["fraud"]), pct(by[lv]["fraud"] / max(by[lv]["transactions"], 1), 1)]
            for lv in ("High", "Medium", "Low")],
            "Kết quả phân mức rủi ro của hệ thống triển khai trên tập kiểm thử", [3.5, 4.0, 4.0, 4.5],
            align=["l", "r", "r", "r"], key="levels")
        h = sysm["test_high"]
        R.para(f"Mức High (ngưỡng theo ngân sách {pct(s['alert_budget'], 1)} chọn trên tập xác thực) đạt Precision "
               f"{pct(h['precision'], 1)}, Recall {pct(h['recall'], 1)}, F1 {fl(h['f1'], 3)}. Mức Medium dựa trên "
               "Isolation Forest chứa tỷ lệ gian lận thấp; với cùng tổng số "
               f"{n(sysm['combined_alerts'])} cảnh báo, chỉ dùng điểm XGBoost bắt được {n(sysm['fraud_only_same_alerts_tp'])} "
               f"gian lận so với {n(sysm['combined_tp'])} khi kết hợp High + Medium. Kết quả này cùng chiều với phát hiện "
               "ở mục 5.8–5.9: mô hình phát hiện bất thường không bổ sung đáng kể cho mô hình có giám sát mạnh, nên mức "
               "Medium chỉ nên được hiểu là “cần xem xét”.")
        if sel["xgb"] != "xgb_cw":
            R.para(f"Lưu ý: trong thực nghiệm, cấu hình XGBoost được chọn là {variant_name(sel['xgb'])} — khác cấu hình "
                   f"class weights của hệ thống, với PR-AUC kiểm thử {fl(T['xgb']['pr_auc'])} so với "
                   f"{fl(sysm['test_pr_auc'])} của hệ thống. Chênh lệch nhỏ; nếu cập nhật hệ thống theo cấu hình mới, "
                   "cần chọn lại ngưỡng High trên tập xác thực vì thang xác suất thay đổi.")

    # ---------------------------------------------------------------- 5.12
    R.h2("5.12. Đề xuất mô hình cho hệ thống thực tế")
    R.table(["Tiêu chí", "Random Forest", "XGBoost", "Autoencoder"], [
        ["Chất lượng phát hiện (PR-AUC / F1)", f"{fl(T['rf']['pr_auc'], 3)} / {fl(T['rf']['f1'], 3)}",
         f"{fl(T['xgb']['pr_auc'], 3)} / {fl(T['xgb']['f1'], 3)}", f"{fl(T['ae']['pr_auc'], 3)} / {fl(T['ae']['f1'], 3)}"],
        ["Recall @ ngân sách 0,5%", pct(b05.loc["rf", "recall"], 1), pct(b05.loc["xgb", "recall"], 1),
         pct(b05.loc["ae", "recall"], 1)],
        ["Thời gian huấn luyện", sec(T["rf"]["train_s"]), sec(T["xgb"]["train_s"]), sec(T["ae"]["train_s"])],
        ["Dự đoán (ms / 1.000 giao dịch)",
         *[fl(T[f]["predict_ms_per_1k"], 1) if T[f]["predict_ms_per_1k"] else "–" for f in FAMS]],
        ["Giải thích được", "Độ quan trọng toàn cục", "SHAP chính xác từng dự đoán", "Sai số theo đặc trưng"],
        ["Cần nhãn gian lận", "Có", "Có", "Không"],
    ], "So sánh các mô hình theo tiêu chí triển khai", [4.6, 3.8, 3.8, 3.8], font_size=10,
        align=["l", "c", "c", "c"], key="criteria")
    R.para(f"Dựa trên các tiêu chí chất lượng phát hiện (PR-AUC, F1, Recall ở ngân sách cảnh báo cố định), tốc độ dự "
           f"đoán và khả năng giải thích, đồ án **đề xuất {MODEL_NAMES[best]}** làm mô hình chấm điểm chính, kèm các "
           "khuyến nghị vận hành:")
    R.bullets([
        "Chọn ngưỡng theo **ngân sách cảnh báo** phù hợp năng lực đội kiểm tra (ví dụ 0,5% giao dịch), và xem lại định "
        "kỳ vì tỷ lệ gian lận thay đổi theo thời gian (mục 3.5.1).",
        "Giải thích mỗi cảnh báo bằng SHAP để nhân viên xác minh nhanh.",
        "Random Forest có thể dùng làm mô hình đối chứng/dự phòng; Autoencoder (hoặc Isolation Forest) chỉ nên đóng vai "
        "trò lớp giám sát bất thường bổ sung — gắn nhãn “cần xem xét” chứ không chặn giao dịch.",
        "Huấn luyện lại định kỳ khi có nhãn mới và theo dõi PR-AUC, Recall ở ngân sách cảnh báo trên dữ liệu gần nhất.",
    ])


def chapter6(R: Report, D: dict) -> None:
    ev, info = D["eval"], D["info"]
    T, best, worst = ev["test"], ev["best"], ev["worst"]
    R.chapter_heading("Kết luận và hướng phát triển")
    R.h2("6.1. Kết quả đạt được")
    R.bullets([
        f"Xây dựng quy trình xử lý dữ liệu hoàn chỉnh cho {n(info['n_rows'])} giao dịch: kiểm tra chất lượng, EDA, "
        "trích xuất 30 đặc trưng hành vi theo thẻ không rò rỉ thông tin tương lai, phân tích ngoại lai (giữ lại vì "
        "chứa phần lớn gian lận), chuẩn hóa log1p + StandardScaler và chia tập theo thời gian.",
        "Triển khai và so sánh ba mô hình Random Forest, XGBoost, Autoencoder cùng các kỹ thuật xử lý mất cân bằng "
        "(class weights, SMOTE-NC chỉ trên tập huấn luyện), tối ưu siêu tham số và ngưỡng trên tập xác thực.",
        f"Đánh giá khách quan trên cùng tập kiểm thử: {MODEL_NAMES[best]} tốt nhất (F1 {fl(T[best]['f1'], 3)}, "
        f"PR-AUC {fl(T[best]['pr_auc'], 3)}, ROC-AUC {fl(T[best]['roc_auc'], 4)}); {MODEL_NAMES[worst]} thấp nhất "
        f"(F1 {fl(T[worst]['f1'], 3)}). Kết quả có khoảng tin cậy bootstrap và phân tích nguyên nhân chênh lệch.",
        "Chỉ ra bằng số liệu: Accuracy và ROC-AUC có thể gây hiểu lầm trên dữ liệu mất cân bằng; xử lý mất cân bằng không "
        "luôn cải thiện mô hình boosting; chọn ngưỡng quan trọng không kém chọn mô hình.",
        "Tích hợp mô hình vào hệ thống chấm điểm trực tuyến (FastAPI + SQLite + React) có phân mức rủi ro, giải thích bằng "
        "SHAP, kiểm tra dữ liệu đầu vào và kiểm thử tự động; điểm online trùng khớp điểm offline.",
        "Toàn bộ thực nghiệm có thể chạy lại bằng một lệnh; mọi số liệu trong báo cáo được trích từ tệp kết quả.",
    ])
    R.h2("6.2. Hạn chế")
    R.bullets([
        "**Dữ liệu tổng hợp:** gian lận trong Sparkov được sinh theo kịch bản nên có quy luật rõ hơn thực tế; kết quả "
        "cao không đảm bảo đạt được trên dữ liệu ngân hàng thật. Đặc trưng địa lý không có ý nghĩa do cách sinh dữ liệu.",
        "**Chưa xét độ trễ nhãn:** trong thực tế nhãn gian lận chỉ được xác nhận sau vài ngày đến vài tuần; đánh giá của "
        "đồ án giả định nhãn có ngay.",
        "**Tối ưu siêu tham số còn hạn chế** (lưới nhỏ) do giới hạn tài nguyên tính toán (CPU 4 luồng, không GPU).",
        "**Autoencoder** mới thử kiến trúc kết nối đầy đủ cơ bản; chưa thử các biến thể như Variational Autoencoder hay "
        "sai số có trọng số theo đặc trưng.",
        "**Mô hình xét từng giao dịch** với đặc trưng tổng hợp; chưa khai thác trực tiếp chuỗi giao dịch hay đồ thị quan "
        "hệ thẻ – merchant.",
    ])
    R.h2("6.3. Hướng phát triển")
    R.bullets([
        "Kiểm chứng trên dữ liệu thật hoặc dữ liệu tổng hợp khác (ví dụ PaySim) để đánh giá khả năng tổng quát hóa.",
        "Đánh giá theo cửa sổ thời gian trượt (rolling evaluation), mô phỏng độ trễ nhãn và theo dõi trôi dạt phân bố "
        "(concept drift) để xác định chu kỳ huấn luyện lại.",
        "Tối ưu theo chi phí (cost-sensitive): gán chi phí cho FN theo số tiền giao dịch và chi phí cố định cho FP, chọn "
        "ngưỡng cực tiểu tổng chi phí.",
        "Mô hình chuỗi (LSTM/Transformer) trên lịch sử giao dịch của thẻ, hoặc mạng nơ-ron đồ thị cho quan hệ thẻ – "
        "merchant; hiệu chỉnh xác suất (calibration) để điểm số có ý nghĩa xác suất.",
        "Hoàn thiện hệ thống: xác thực người dùng, ghi nhận phản hồi của nhân viên làm nhãn mới, giám sát mô hình.",
    ])


REFERENCES = [
    "N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, “SMOTE: Synthetic Minority Over-sampling Technique,” "
    "*Journal of Artificial Intelligence Research*, vol. 16, pp. 321–357, 2002.",
    "H. He, Y. Bai, E. A. Garcia, and S. Li, “ADASYN: Adaptive synthetic sampling approach for imbalanced learning,” in "
    "*Proc. IEEE Int. Joint Conf. Neural Networks (IJCNN)*, 2008, pp. 1322–1328.",
    "L. Breiman, “Random Forests,” *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.",
    "T. Chen and C. Guestrin, “XGBoost: A Scalable Tree Boosting System,” in *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge "
    "Discovery and Data Mining*, 2016, pp. 785–794.",
    "J. H. Friedman, “Greedy function approximation: A gradient boosting machine,” *The Annals of Statistics*, vol. 29, "
    "no. 5, pp. 1189–1232, 2001.",
    "G. E. Hinton and R. R. Salakhutdinov, “Reducing the dimensionality of data with neural networks,” *Science*, vol. "
    "313, no. 5786, pp. 504–507, 2006.",
    "I. Goodfellow, Y. Bengio, and A. Courville, *Deep Learning*. Cambridge, MA, USA: MIT Press, 2016.",
    "F. T. Liu, K. M. Ting, and Z.-H. Zhou, “Isolation Forest,” in *Proc. 8th IEEE Int. Conf. Data Mining (ICDM)*, 2008, "
    "pp. 413–422.",
    "S. M. Lundberg and S.-I. Lee, “A Unified Approach to Interpreting Model Predictions,” in *Advances in Neural "
    "Information Processing Systems 30*, 2017, pp. 4765–4774.",
    "T. Saito and M. Rehmsmeier, “The precision-recall plot is more informative than the ROC plot when evaluating binary "
    "classifiers on imbalanced datasets,” *PLoS ONE*, vol. 10, no. 3, e0118432, 2015.",
    "J. Davis and M. Goadrich, “The relationship between Precision-Recall and ROC curves,” in *Proc. 23rd Int. Conf. "
    "Machine Learning (ICML)*, 2006, pp. 233–240.",
    "A. Dal Pozzolo, O. Caelen, R. A. Johnson, and G. Bontempi, “Calibrating Probability with Undersampling for "
    "Unbalanced Classification,” in *Proc. IEEE Symp. Series on Computational Intelligence (SSCI)*, 2015, pp. 159–166.",
    "A. Correa Bahnsen, D. Aouada, A. Stojanovic, and B. Ottersten, “Feature engineering strategies for credit card "
    "fraud detection,” *Expert Systems with Applications*, vol. 51, pp. 134–142, 2016.",
    "A. Pumsirirat and L. Yan, “Credit Card Fraud Detection using Deep Learning based on Auto-Encoder and Restricted "
    "Boltzmann Machine,” *Int. J. Advanced Computer Science and Applications*, vol. 9, no. 1, pp. 18–25, 2018.",
    "A. Dal Pozzolo, G. Boracchi, O. Caelen, C. Alippi, and G. Bontempi, “Credit Card Fraud Detection: A Realistic "
    "Modeling and a Novel Learning Strategy,” *IEEE Trans. Neural Networks and Learning Systems*, vol. 29, no. 8, pp. "
    "3784–3797, 2018.",
    "K. Shenoy, “Credit Card Transactions Fraud Detection Dataset,” Kaggle, 2020. [Online]. Available: "
    "https://www.kaggle.com/datasets/kartik2112/fraud-detection",
    "B. Harris, “Sparkov Data Generation,” GitHub repository. [Online]. Available: "
    "https://github.com/namebrandon/Sparkov_Data_Generation",
    "F. Pedregosa *et al.*, “Scikit-learn: Machine Learning in Python,” *Journal of Machine Learning Research*, vol. 12, "
    "pp. 2825–2830, 2011.",
    "G. Lemaître, F. Nogueira, and C. K. Aridas, “Imbalanced-learn: A Python Toolbox to Tackle the Curse of Imbalanced "
    "Datasets in Machine Learning,” *Journal of Machine Learning Research*, vol. 18, no. 17, pp. 1–5, 2017.",
    "A. Paszke *et al.*, “PyTorch: An Imperative Style, High-Performance Deep Learning Library,” in *Advances in Neural "
    "Information Processing Systems 32*, 2019, pp. 8024–8035.",
    "D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization,” in *Proc. 3rd Int. Conf. Learning "
    "Representations (ICLR)*, 2015.",
    "S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, “Leakage in data mining: Formulation, detection, and "
    "avoidance,” *ACM Trans. Knowledge Discovery from Data*, vol. 6, no. 4, Art. 15, 2012.",
    "B. W. Matthews, “Comparison of the predicted and observed secondary structure of T4 phage lysozyme,” *Biochimica et "
    "Biophysica Acta – Protein Structure*, vol. 405, no. 2, pp. 442–451, 1975.",
    "J. W. Tukey, *Exploratory Data Analysis*. Reading, MA, USA: Addison-Wesley, 1977.",
    "B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. New York, NY, USA: Chapman & Hall, 1993.",
    "T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning*, 2nd ed. New York, NY, USA: "
    "Springer, 2009.",
    "Y. Lucas and J. Jurgovsky, “Credit card fraud detection using machine learning: A survey,” arXiv:2010.06479, 2020.",
    "V. Nair and G. E. Hinton, “Rectified Linear Units Improve Restricted Boltzmann Machines,” in *Proc. 27th Int. Conf. "
    "Machine Learning (ICML)*, 2010, pp. 807–814.",
]


def references(R: Report) -> None:
    from docx.shared import Cm, Pt
    R.unnumbered_heading("Tài liệu tham khảo", toc=True)
    for i, ref in enumerate(REFERENCES, 1):
        p = R.doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(1.0)
        p.paragraph_format.first_line_indent = Cm(-1.0)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.15
        R.rich(p, f"[{i}]\t{ref}", size=12)
